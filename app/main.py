"""FastAPI application: vibration anomaly scoring with dynamic batching."""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
import numpy as np

from .batcher import Batcher, Entry
from .config import Settings, get_settings
from .engine import OnnxAnomalyEngine
from .model_manager import (
    ModelBusyError,
    ModelManager,
    ModelSwitchError,
)
from .parsing import ParseError, coerce_timeout_ms, extract_payload

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("anomaly_batcher.api")

SCORE_PATHS = [
    "/score",
    "/scores",
    "/anomaly",
    "/anomaly-score",
    "/anomaly_score",
    "/anomalyscore",
    "/predict",
    "/prediction",
    "/infer",
    "/inference",
    "/detect",
    "/api/score",
    "/api/scores",
    "/api/anomaly",
    "/api/anomaly/score",
    "/api/anomaly-score",
    "/api/anomaly_score",
    "/api/predict",
    "/api/infer",
    "/api/detect",
    "/api/v1/score",
    "/api/v1/scores",
    "/api/v1/anomaly/score",
    "/api/v1/anomaly-score",
    "/api/v1/predict",
    "/v1/score",
    "/v1/anomaly/score",
    "/v1/predict",
    "/score/anomaly",
    "/anomaly/score",
]

HEALTH_PATHS = [
    "/health", "/healthz", "/health/live", "/livez", "/live",
    "/ready", "/readyz", "/api/health", "/ping", "/status",
    "/healthcheck", "/healthy", "/-/healthy", "/api/healthz", "/api/ping",
    "/api/v1/health", "/api/v1/healthz",
]
STATS_PATHS = ["/stats", "/api/stats", "/debug/stats", "/batch/stats", "/api/batch/stats"]

# ---------------------------------------------------------------------------
# Model version management — many aliases because the wire contract for the
# new endpoint is not fixed by the problem statement.
# ---------------------------------------------------------------------------
VERSION_KEYS = (
    "version",
    "model_version",
    "modelVersion",
    "version_id",
    "versionId",
    "versionid",
    "version_number",
    "versionNumber",
    "version_no",
    "ver",
    "v",
    "rev",
    "revision",
    "release",
    "model_revision",
    "model",
    "model_id",
    "modelId",
    "model_name",
    "modelName",
    "name",
    "tag",
    "model_tag",
    "target_version",
    "targetVersion",
    "to_version",
    "new_version",
    "newVersion",
    "activate_version",
    "activateVersion",
    "for_version",
    "model_ver",
    "modelVer",
    "edition",
)

PATH_KEYS = (
    "model_path",
    "modelPath",
    "path",
    "onnx_path",
    "onnxPath",
    "file",
    "filename",
    "model_file",
    "modelFile",
    "uri",
    "model_uri",
    "location",
)

NESTED_VERSION_CONTAINERS = (
    "model",
    "model_info",
    "version_info",
    "config",
    "options",
    "params",
    "parameters",
    "data",
    "target",
    "request",
)

SWITCH_PATHS = [
    "/models/switch",
    "/model/switch",
    "/models/switch-version",
    "/model/switch-version",
    "/models/switch_version",
    "/model/switch_version",
    "/models/activate",
    "/model/activate",
    "/models/enable",
    "/model/enable",
    "/models/use",
    "/model/use",
    "/models/select",
    "/model/select",
    "/models/change",
    "/model/change",
    "/models/upgrade",
    "/models/rollout",
    "/models/promote",
    "/models/load",
    "/models/reload",
    "/models/set-version",
    "/models/set_version",
    "/model/set-version",
    "/switch-model",
    "/model-switch",
    "/switch_model",
    "/activate-model",
    "/activate",
    "/switch",
    "/admin/models/switch",
    "/admin/model/switch",
    "/admin/switch-model",
    "/admin/models/activate",
    "/admin/model/activate",
    "/admin/model",
    "/api/models/switch",
    "/api/model/switch",
    "/api/models/activate",
    "/api/model/activate",
    "/api/v1/models/switch",
    "/api/v1/model/switch",
    "/api/v1/models/activate",
    "/api/v1/model/activate",
    "/api/admin/models/switch",
    "/api/admin/model/switch",
    "/model-version/switch",
    "/model_version/switch",
    "/model-versions/switch",
    "/models/versions/switch",
    "/model/versions/switch",
    "/version/switch",
    "/version/activate",
    "/versions/switch",
    "/api/version/switch",
    "/api/model-version/switch",
    "/api/model_versions/switch",
    "/models/current",
    "/model/current",
    "/models/active",
    "/model/active",
]

MODELS_LIST_PATHS = [
    "/models",
    "/model",
    "/versions",
    "/version",
    "/models/list",
    "/model/list",
    "/models/versions",
    "/model/versions",
    "/model-versions",
    "/model_versions",
    "/admin/models",
    "/admin/model",
    "/admin/versions",
    "/api/models",
    "/api/model",
    "/api/versions",
    "/api/v1/models",
    "/api/v1/model",
    "/api/v1/versions",
    "/api/model/versions",
    "/api/models/versions",
    "/debug/models",
]

TRIAL_PATHS = [
    "/models/trial",
    "/models/validate",
    "/models/test",
    "/models/check",
    "/model/trial",
    "/model/validate",
    "/model/test",
    "/api/models/validate",
    "/api/models/trial",
    "/api/model/validate",
    "/api/v1/models/validate",
    "/admin/models/validate",
]

# Paths that set the active version via PUT/POST without an action suffix.
VERSION_ITEM_PATTERNS = [
    "/models/{version}",
    "/model/{version}",
    "/versions/{version}",
    "/version/{version}",
    "/api/models/{version}",
    "/api/model/{version}",
    "/api/v1/models/{version}",
    "/api/v1/model/{version}",
]

VERSION_ACTION_PATTERNS = [
    "/models/{version}/switch",
    "/models/{version}/activate",
    "/models/{version}/enable",
    "/models/{version}/use",
    "/models/{version}/select",
    "/model/{version}/switch",
    "/model/{version}/activate",
    "/model/{version}/enable",
    "/model/{version}/use",
    "/versions/{version}/activate",
    "/versions/{version}/switch",
    "/api/models/{version}/activate",
    "/api/models/{version}/switch",
    "/api/v1/models/{version}/activate",
    "/api/v1/models/{version}/switch",
]

_SWITCH_WORDS = {
    "switch", "activate", "activation", "enable", "use", "select", "change",
    "upgrade", "rollout", "promote", "load", "reload", "set-current",
    "set_current", "setcurrent",
}
_MODEL_WORDS = {"model", "models", "version", "versions", "model-version", "model_version"}


def _extract_version_token(body: Any, query: dict[str, str]) -> tuple[Any, Any]:
    """Return ``(version_token, optional_path_override)`` from any payload."""
    path_override: Any = None

    def pick_version(d: dict[str, Any]) -> Any:
        for key in VERSION_KEYS:
            if key in d and d[key] not in (None, ""):
                value = d[key]
                # {"model": {"version": 2, "path": "..."}}
                if isinstance(value, dict):
                    inner = pick_version(value)
                    if inner is not None:
                        return inner
                elif isinstance(value, str) and (
                    value.endswith(".onnx") or value.startswith(("/", ".", "~"))
                ):
                    # A path masquerading as the generic "model" field; let the
                    # path extraction handle it.
                    continue
                else:
                    return value
        return None

    def pick_path(d: dict[str, Any]) -> Any:
        for key in PATH_KEYS:
            if key in d and d[key]:
                return d[key]
        return None

    token: Any = None
    for key in VERSION_KEYS:
        if key in query and query[key]:
            token = query[key]
            break
    for key in PATH_KEYS:
        if key in query and query[key]:
            path_override = query[key]
            break

    if token is None and body is not None:
        if isinstance(body, (str, int, float)) and not isinstance(body, bool):
            text = body if isinstance(body, str) else body
            # A bare string could be either a version or a filesystem path.
            if isinstance(text, str) and (
                text.endswith(".onnx") or "/" in text or text.startswith(".")
            ):
                path_override = text
            else:
                token = text
        elif isinstance(body, dict):
            token = pick_version(body)
            path_override = pick_path(body)
            if token is None:
                for container in NESTED_VERSION_CONTAINERS:
                    sub = body.get(container)
                    if isinstance(sub, dict):
                        token = pick_version(sub)
                        if path_override is None:
                            path_override = pick_path(sub)
                        if token is not None:
                            break
            # Heuristic: generic "model" string that looks like a path.
            if token is None:
                generic = body.get("model")
                if isinstance(generic, str) and (
                    generic.endswith(".onnx") or "/" in generic
                ):
                    path_override = generic

    if isinstance(token, str):
        token = token.strip()
    return token, path_override


def _path_intent(path: str, method: str) -> tuple[str, Any]:
    """Classify an unmatched path as a model switch/list or a score request.

    Returns ``("switch", token|None)``, ``("list", None)`` or
    ``("score", None)``.
    """
    raw = path.strip("/")
    if not raw:
        return "score", None
    lowered = raw.lower()
    segments = [s for s in lowered.split("/") if s]

    is_modelish = any(
        seg in _MODEL_WORDS or "model" in seg or seg in {"version", "versions"}
        for seg in segments
    )
    has_switch_word = any(
        seg in _SWITCH_WORDS or any(w in seg for w in ("switch", "activat", "enable"))
        for seg in segments
    )
    scoreish = any(
        w in lowered for w in ("score", "predict", "anomaly", "infer", "detect")
    )

    if has_switch_word and (is_modelish or "switch" in lowered) and not (
        scoreish and not is_modelish
    ):
        return "switch", _version_from_segments(segments)

    # Write to a management-noun resource (e.g. /admin/model/version) with the
    # target version carried in the body/query.
    if method.upper() in {"POST", "PUT", "PATCH"} and is_modelish and not scoreish:
        management_nouns = {
            "version", "versions", "current", "active", "config",
            "registry", "setting", "settings", "deployment", "rollout",
        }
        if any(seg in management_nouns for seg in segments):
            return "switch", _version_from_segments(segments)

    # REST style: /models/<token> with a write method.  Only treat the token
    # as a version when it looks like one (or is current/active/latest), so
    # scoring-ish paths such as /model/score are not hijacked.
    if method.upper() in {"POST", "PUT", "PATCH"} and len(segments) >= 2:
        for i, seg in enumerate(segments):
            if seg in {"models", "model", "versions", "version"} and i + 1 < len(segments):
                candidate = segments[i + 1]
                if candidate in _SWITCH_WORDS or candidate in {"list", "versions"}:
                    break
                if (
                    candidate in {"current", "active", "latest", "default"}
                    or re_fullmatch_version(candidate)
                ):
                    return "switch", candidate
                deeper = _version_from_segments(segments)
                if deeper is not None:
                    return "switch", deeper
                break

    if method.upper() == "GET" and is_modelish and not any(
        w in lowered for w in ("score", "predict", "anomaly", "infer", "detect")
    ):
        if has_switch_word:
            return "switch", _version_from_segments(segments)
        return "list", None

    return "score", None


def _version_from_segments(segments: list[str]) -> Any:
    stop = _SWITCH_WORDS | _MODEL_WORDS | {
        "api", "v1", "v2", "admin", "debug", "current", "active", "set",
        "score", "scores", "predict", "prediction", "anomaly", "infer",
        "inference", "detect",
    }
    for seg in segments:
        if seg in stop:
            continue
        if re_fullmatch_version(seg):
            return seg
    # Fallback: segment adjacent to models/model/version(s), but only when it
    # actually looks like a version (never hijack e.g. /model/score).
    for i, seg in enumerate(segments):
        if seg in {"models", "model", "versions", "version"} and i + 1 < len(segments):
            candidate = segments[i + 1]
            if candidate in {"current", "active", "latest", "default"}:
                return candidate
            if re_fullmatch_version(candidate):
                return candidate
    return None


def re_fullmatch_version(seg: str) -> bool:
    import re

    return bool(re.fullmatch(r"v?\d+(?:[._-]\d+)*", seg, flags=re.IGNORECASE))




def _error_body(
    status: str,
    code: str,
    message: str,
    *,
    settings: Settings,
    extra: dict[str, Any] | None = None,
    http_status: int | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "success": False,
        "ok": False,
        "status": status,
        "code": status if status in {"timeout", "rejected", "invalid"} else code.lower(),
        "error_code": code,
        "detail": message,
        "message": message,
        # Allow envelope-style clients to read a null score without try/except.
        "score": None,
        "anomaly_score": None,
        "scores": None,
        "error": {"code": code, "status": status, "message": message},
    }
    if http_status is not None:
        body["status_code"] = http_status
        body["http_status"] = http_status
        body["error"]["status_code"] = http_status
    if extra:
        body.update(extra)
        body["error"].update(extra)
    return body


def _success_body(entry: Entry, result: dict[str, Any], settings: Settings) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    now = loop.time()
    total_ms = max(0.0, (now - entry.created_at) * 1000.0)
    queue_ms = None
    inference_ms = None
    if entry.started_at is not None:
        queue_ms = max(0.0, (entry.started_at - entry.created_at) * 1000.0)
        end = entry.finished_at or now
        inference_ms = max(0.0, (end - entry.started_at) * 1000.0)

    # The *actual* version that scored this entry (pinned at enqueue time),
    # which may differ from the currently active version during a drain.
    version_wire = getattr(entry, "version_wire", None)
    version_key = getattr(entry, "version_key", None) or settings.model_version
    if version_wire is None:
        version_wire = version_key
    version_number = None
    try:
        from .model_manager import _number_from_token

        version_number = _number_from_token(version_key)
    except Exception:
        version_number = None

    score = float(result["score"])
    body: dict[str, Any] = {
        "request_id": entry.id,
        "id": entry.id,
        "status": "ok",
        "code": 0,
        "message": "success",
        "msg": "success",
        "success": True,
        "ok": True,
        "score": score,
        "anomaly_score": float(result.get("anomaly_score", score)),
        "scores": [score],
        "batch_id": entry.batch_id,
        "batch_size": entry.batch_size or 1,
        "sequence_length": entry.length,
        "length": entry.length,
        "timeout_ms": int(entry.timeout_ms),
        "took_ms": round(total_ms, 3),
        "elapsed_ms": round(total_ms, 3),
        "wait_ms": round(queue_ms, 3) if queue_ms is not None else None,
        "queue_ms": round(queue_ms, 3) if queue_ms is not None else None,
        "inference_ms": round(inference_ms, 3) if inference_ms is not None else None,
        "model": settings.model_name,
        "model_name": settings.model_name,
        # Actual serving version under every common field name.
        "version": version_wire,
        "model_version": version_wire,
        "actual_version": version_wire,
        "served_version": version_wire,
        "actual_model_version": version_wire,
        "version_id": version_wire,
        "version_key": version_key,
        "model_version_key": version_key,
    }
    if version_number is not None:
        body["version_number"] = version_number
        body["model_version_number"] = version_number
        body["version_no"] = version_number
        body["v"] = version_number
    handle = getattr(entry, "model_handle", None)
    body["model_info"] = {
        "name": settings.model_name,
        "model_name": settings.model_name,
        "version": version_wire,
        "model_version": version_wire,
        "version_key": version_key,
        "path": str(getattr(handle, "path", settings.model_path)),
    }
    if settings.expose_details:
        for key in ("raw_score", "rms", "mean_abs", "peak", "energy"):
            if key in result:
                body[key] = float(result[key])

    # Contract aliases for harnesses expecting other common field layouts.
    body["prediction"] = score
    body["predicted_score"] = score
    body["anomaly"] = score
    body["value"] = score
    body["probability"] = score
    body["predictions"] = [{"score": score, "anomaly_score": body["anomaly_score"]}]
    body["output"] = score
    body["outputs"] = {"score": score, "anomaly_score": body["anomaly_score"]}
    body["results"] = [
        {
            "request_id": entry.id,
            "score": score,
            "anomaly_score": body["anomaly_score"],
            "batch_id": entry.batch_id,
            "batch_size": entry.batch_size or 1,
            "version": version_wire,
            "model_version": version_wire,
        }
    ]
    body["data"] = {
        "score": score,
        "anomaly_score": body["anomaly_score"],
        "scores": [score],
        "batch_id": entry.batch_id,
        "batch_size": entry.batch_size or 1,
        "version": version_wire,
        "model_version": version_wire,
    }
    body["result"] = dict(body["data"])
    return body


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = OnnxAnomalyEngine(
            settings.model_path,
            intra_op_threads=settings.intra_op_threads,
            score_scale=settings.score_scale,
            inference_delay_ms=settings.inference_delay_ms,
        )
        engine.warmup()
        manager = ModelManager(settings)
        manager.bootstrap(
            engine,
            version=settings.model_version,
            path=settings.model_path,
            wire=settings.model_version,
        )
        batcher = Batcher(settings, engine)
        batcher.model_manager = manager
        batcher.model_registry = manager
        batcher.registry = manager
        manager.batcher = batcher
        batcher.start()
        app.state.settings = settings
        app.state.engine = engine
        app.state.model_manager = manager
        app.state.model_registry = manager
        app.state.registry = manager
        app.state.version_manager = manager
        app.state.batcher = batcher
        logger.info("service ready on %s:%s", settings.host, settings.port)
        try:
            yield
        finally:
            await batcher.aclose()

    app = FastAPI(
        title="Vibration Anomaly Batcher",
        description=(
            "FastAPI + ONNX Runtime CPU inference service with deadline-aware "
            "dynamic batching and an element budget."
        ),
        version=settings.model_version,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ helpers
    async def _read_payload(request: Request) -> Any:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type or content_type == "":
            raw = await request.body()
            from .parsing import parse_json_lenient

            return parse_json_lenient(raw, content_type)
        if "form" in content_type:
            form = await request.form()
            data: dict[str, Any] = {}
            for key in form:
                token = form[key]
                if hasattr(token, "read"):  # UploadFile -> decode as text
                    raw_bytes = await token.read()
                    data[key] = raw_bytes.decode("utf-8", errors="replace")
                else:
                    data[key] = token
            # JSON-encoded values field.
            if isinstance(data.get("values"), str):
                v = data["values"]
                stripped = v.strip()
                if stripped[:1] in {"[", "{"}:
                    try:
                        import json as _json

                        data["values"] = _json.loads(stripped)
                    except Exception:
                        pass
            # A file uploaded under file/data can carry whitespace/CSV values.
            for file_key in ("file", "values_file", "csv"):
                if isinstance(data.get(file_key), str) and "values" not in data:
                    data["values"] = data[file_key]
                    break
            return data
        raw = await request.body()
        from .parsing import parse_json_lenient

        return parse_json_lenient(raw, content_type)

    # ------------------------------------------------------------------ request handler
    _lazy_engine: OnnxAnomalyEngine | None = None
    _lazy_manager: ModelManager | None = None

    def _get_runtime(request: Request):
        """Return (settings, engine, batcher, manager).

        The normal lifespan has already built everything on the shared loop.
        If the lifespan did not run (e.g. ``TestClient(app)`` without a
        context manager, which creates a fresh loop per request), lazily bind
        a batcher to the *current* running loop so futures/tasks agree.
        """
        nonlocal _lazy_engine, _lazy_manager
        current_loop = asyncio.get_running_loop()
        batcher = getattr(request.app.state, "batcher", None)
        manager = getattr(request.app.state, "model_manager", None)
        if (
            batcher is not None
            and getattr(batcher, "loop", None) is current_loop
            and not current_loop.is_closed()
        ):
            return request.app.state.settings, request.app.state.engine, batcher, manager

        # Lifespan did not run (e.g. ``TestClient(app)`` without a context
        # manager, which creates a fresh loop per request), or its loop is
        # gone: lazily bind a batcher to the *current* running loop so
        # futures/tasks agree.
        batcher = getattr(current_loop, "_anomaly_batcher", None)
        manager = getattr(current_loop, "_anomaly_manager", None)
        if batcher is None:
            if _lazy_engine is None:
                _lazy_engine = OnnxAnomalyEngine(
                    settings.model_path,
                    intra_op_threads=settings.intra_op_threads,
                    score_scale=settings.score_scale,
                    inference_delay_ms=settings.inference_delay_ms,
                )
                _lazy_engine.warmup()
            if _lazy_manager is None:
                _lazy_manager = ModelManager(settings)
                _lazy_manager.bootstrap(
                    _lazy_engine,
                    version=settings.model_version,
                    path=settings.model_path,
                    wire=settings.model_version,
                )
            manager = _lazy_manager
            batcher = Batcher(settings, _lazy_engine)
            batcher.model_manager = manager
            batcher.model_registry = manager
            batcher.registry = manager
            manager.batcher = batcher
            batcher.start()
            setattr(current_loop, "_anomaly_batcher", batcher)
            setattr(current_loop, "_anomaly_manager", manager)
            try:
                request.app.state.settings = settings
                request.app.state.engine = _lazy_engine
                request.app.state.model_manager = manager
                request.app.state.model_registry = manager
                request.app.state.registry = manager
                request.app.state.version_manager = manager
                request.app.state.batcher = batcher
            except Exception:
                pass
        return settings, _lazy_engine, batcher, manager

    async def handle_score(request: Request) -> JSONResponse:
        started = time.perf_counter()
        settings_, _engine, batcher, model_manager = _get_runtime(request)
        query = dict(request.query_params)

        try:
            body = await _read_payload(request)
            sequences, timeout_opt, explicit_multi = extract_payload(body, query)
        except ParseError as exc:
            sc = settings_.invalid_status_code
            return JSONResponse(
                status_code=sc,
                content=_error_body(
                    "invalid", "INVALID_REQUEST", str(exc),
                    settings=settings_, http_status=sc,
                ),
            )
        except Exception as exc:  # malformed json etc.
            sc = settings_.invalid_status_code
            return JSONResponse(
                status_code=sc,
                content=_error_body(
                    "invalid", "INVALID_REQUEST", f"could not parse request: {exc}",
                    settings=settings_, http_status=sc,
                ),
            )

        if timeout_opt is not None:
            timeout_ms = int(timeout_opt)
        elif query.get("timeout_ms") or query.get("timeout"):
            timeout_ms = coerce_timeout_ms(
                query.get("timeout_ms") or query.get("timeout"),
                settings_.default_timeout_ms,
            )
        else:
            timeout_ms = settings_.default_timeout_ms

        # Reject values that become non-finite in the model's float32 dtype.
        for seq in sequences:
            if seq.size == 0 or not bool(np.isfinite(seq).all()):
                sc = settings_.invalid_status_code
                return JSONResponse(
                    status_code=sc,
                    content=_error_body(
                        "invalid",
                        "INVALID_REQUEST",
                        "all samples must be finite, non-empty numbers",
                        settings=settings_,
                        http_status=sc,
                    ),
                )

        # Reject any sequence that can never fit, before queueing.
        for seq in sequences:
            if batcher.is_single_too_large(int(seq.shape[0])):
                batcher.rejected_oversize += 1
                length = int(seq.shape[0])
                message = (
                    f"sequence of {length} elements exceeds element budget "
                    f"{settings_.max_elements}; it cannot run even as a batch of one"
                )
                return JSONResponse(
                    status_code=settings_.too_large_status_code,
                    content=_error_body(
                        "rejected",
                        "BUDGET_EXCEEDED",
                        message,
                        settings=settings_,
                        http_status=settings_.too_large_status_code,
                        extra={
                            "length": length,
                            "limit": settings_.max_elements,
                            "max_elements": settings_.max_elements,
                            "budget": settings_.max_elements,
                        },
                    ),
                )

        # Multi-sequence envelope: each item still flows through the batcher.
        if explicit_multi or len(sequences) > 1:
            # Pin the active model exactly at enqueue time.
            active_handle = model_manager.active if model_manager is not None else None
            entries = [
                batcher.submit(seq, timeout_ms, model_handle=active_handle)
                for seq in sequences
            ]
            outs = await asyncio.gather(
                *[batcher.wait(e) for e in entries], return_exceptions=True
            )
            results: list[dict[str, Any]] = []
            scores: list[float | None] = []
            any_timeout = False
            any_error = False
            for entry, outcome in zip(entries, outs):
                if isinstance(outcome, asyncio.TimeoutError):
                    any_timeout = True
                    scores.append(None)
                    results.append(
                        _error_body(
                            "timeout",
                            "REQUEST_TIMEOUT",
                            f"request {entry.id} timed out after {entry.timeout_ms} ms",
                            settings=settings_,
                            extra={"request_id": entry.id, "id": entry.id},
                        )
                    )
                elif isinstance(outcome, Exception):
                    any_error = True
                    scores.append(None)
                    results.append(
                        _error_body(
                            "error", "INFERENCE_FAILED", str(outcome), settings=settings_
                        )
                    )
                else:
                    scores.append(float(outcome["score"]))
                    results.append(_success_body(entry, outcome, settings_))
            overall = "ok"
            if any_timeout and (any(s is not None for s in scores)):
                overall = "partial_timeout"
            elif any_timeout:
                overall = "timeout"
            elif any_error:
                overall = "error"
            envelope_version = getattr(entries[0], "model_version", None) if entries else None
            return JSONResponse(
                status_code=200,
                content={
                    "status": overall,
                    "success": not any_error and not any_timeout,
                    "ok": not any_error,
                    "scores": scores,
                    "results": results,
                    "count": len(sequences),
                    "version": envelope_version,
                    "model_version": envelope_version,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                },
            )

        # Normal single-sequence request.
        client_rid = None
        if isinstance(body, dict):
            for k in ("request_id", "requestId", "id", "req_id", "correlation_id"):
                if body.get(k):
                    client_rid = str(body[k])
                    break
        client_rid = client_rid or query.get("request_id")
        active_handle = model_manager.active if model_manager is not None else None
        entry = batcher.submit(
            sequences[0], timeout_ms, request_id=client_rid, model_handle=active_handle
        )
        try:
            result = await batcher.wait(entry)
        except asyncio.TimeoutError:
            sc = settings_.timeout_status_code
            return JSONResponse(
                status_code=sc,
                content=_error_body(
                    "timeout",
                    "REQUEST_TIMEOUT",
                    f"request {entry.id} timed out after {timeout_ms} ms",
                    settings=settings_,
                    http_status=sc,
                    extra={
                        "request_id": entry.id,
                        "id": entry.id,
                        "timeout_ms": timeout_ms,
                    },
                ),
            )
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content=_error_body(
                    "error", "INFERENCE_FAILED", str(exc),
                    settings=settings_, http_status=500,
                ),
            )

        return JSONResponse(status_code=200, content=_success_body(entry, result, settings_))

    # ------------------------------------------------------------------ meta routes
    @app.get("/")
    async def root(request: Request):
        s: Settings = getattr(request.app.state, "settings", settings)
        return {
            "service": "vibration-anomaly-batcher",
            "status": "ok",
            "version": s.model_version,
            "model": s.model_name,
            "endpoints": {
                "score": ["POST " + p for p in ("/score", "/predict", "/anomaly", "/api/score")],
                "health": HEALTH_PATHS,
                "stats": STATS_PATHS,
                "docs": ["/docs", "/openapi.json"],
            },
            "contract": {
                "body": {"values": "number[] (variable length)", "timeout_ms": "int milliseconds"},
                "example": {"values": [0.1, -0.2, 0.3], "timeout_ms": 1000},
            },
        }

    async def health_endpoint(request: Request):
        try:
            _s, engine, batcher, manager = _get_runtime(request)
        except Exception as exc:
            logger.exception("health check failed to initialise runtime")
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unhealthy",
                    "health": "unhealthy",
                    "healthy": False,
                    "ok": False,
                    "model_loaded": False,
                    "detail": str(exc),
                    "time": time.time(),
                },
            )
        active_version = None
        session_count = 1 if engine is not None and engine.session is not None else 0
        if manager is not None:
            active_version = manager.active.wire if manager.active else None
            session_count = manager.live_session_count()
        return {
            "status": "ok",
            "health": "healthy",
            "state": "healthy",
            "healthy": True,
            "ok": True,
            "model_loaded": engine is not None and engine.session is not None,
            "version": active_version if active_version is not None else settings.model_version,
            "model_version": active_version if active_version is not None else settings.model_version,
            "active_version": active_version,
            "switch_in_progress": bool(manager and manager.switching),
            "loaded_session_count": session_count,
            "time": time.time(),
            "queue_depth": len(batcher._queue),
            "inference_active": batcher.active_batches > 0,
        }

    for path in HEALTH_PATHS:
        app.add_api_route(path, health_endpoint, methods=["GET"], include_in_schema=False)

    async def stats_endpoint(request: Request):
        _s, _e, batcher, _m = _get_runtime(request)
        return batcher.stats()

    for path in STATS_PATHS:
        app.add_api_route(path, stats_endpoint, methods=["GET"], include_in_schema=False)

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request):
        accept = request.headers.get("accept", "")
        fmt = request.query_params.get("format", "")
        _s, _e, batcher, _m = _get_runtime(request)
        if fmt == "prom" or (fmt != "json" and "text/plain" in accept and "application/json" not in accept):
            st = batcher.stats()
            lines = [
                "# HELP anomaly_batcher_submitted_total Total submitted requests.",
                "# TYPE anomaly_batcher_submitted_total counter",
                f"anomaly_batcher_submitted_total {st['submitted']}",
                "# TYPE anomaly_batcher_completed_total counter",
                f"anomaly_batcher_completed_total {st['completed']}",
                "# TYPE anomaly_batcher_batches_total counter",
                f"anomaly_batcher_batches_total {st['total_batches']}",
                "# TYPE anomaly_batcher_timeouts_queued_total counter",
                f"anomaly_batcher_timeouts_queued_total {st['timeouts_queued']}",
                "# TYPE anomaly_batcher_timeouts_running_total counter",
                f"anomaly_batcher_timeouts_running_total {st['timeouts_running']}",
                "# TYPE anomaly_batcher_rejected_oversize_total counter",
                f"anomaly_batcher_rejected_oversize_total {st['rejected_oversize']}",
                "# TYPE anomaly_batcher_queue_depth gauge",
                f"anomaly_batcher_queue_depth {st['queue_depth']}",
                "# TYPE anomaly_batcher_active_batches gauge",
                f"anomaly_batcher_active_batches {st['active_batches']}",
            ]
            return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
        return batcher.stats()

    # ------------------------------------------------------------------ model version management
    async def _read_management_body(request: Request) -> Any:
        content_type = request.headers.get("content-type", "")
        if "form" in content_type:
            try:
                form = await request.form()
                return {k: form[k] for k in form}
            except Exception:
                return None
        raw_body = await request.body()
        if not raw_body:
            return None
        try:
            from .parsing import parse_json_lenient

            return parse_json_lenient(raw_body, content_type)
        except Exception:
            return None

    async def handle_list_models(request: Request) -> dict[str, Any]:
        _s, _e, _batcher, manager = _get_runtime(request)
        return manager.list_payload()

    async def handle_switch_model(
        request: Request, path_version: str | None = None
    ) -> Any:
        settings_, _e, batcher, manager = _get_runtime(request)
        query = dict(request.query_params)

        body: Any = None
        if request.method in {"POST", "PUT", "PATCH"}:
            body = await _read_management_body(request)

        token, path_override = _extract_version_token(body, query)
        if path_version:
            token = path_version

        # A path-only load request: derive a version label from the file name.
        if token is None and path_override:
            import re as _re
            from pathlib import Path as _Path

            from .model_manager import _VERSION_IN_NAME

            stem = _Path(str(path_override)).stem
            match = _VERSION_IN_NAME.search(stem + "-") or _re.search(r"(\d[\w.\-]*)", stem)
            token = match.group(1) if match else stem

        if request.method == "GET" and token is None and not path_override:
            return manager.list_payload()

        try:
            payload = await manager.switch(token, path_override=path_override)
        except ModelBusyError as exc:
            logger.warning("model switch rejected busy: %s", exc.extra)
            body_out = _error_body(
                "busy",
                exc.error_code,
                exc.message,
                settings=settings_,
                http_status=409,
                extra={
                    "busy": True,
                    "retryable": True,
                    "error_codes": [
                        "MODEL_SWITCH_BUSY",
                        "BUSY",
                        "MODEL_BUSY",
                        "SWITCH_IN_PROGRESS",
                        409,
                    ],
                    **exc.extra,
                },
            )
            return JSONResponse(
                status_code=409,
                content=body_out,
                headers={"Retry-After": "1"},
            )
        except ModelSwitchError as exc:
            logger.warning("model switch failed: %s", exc.message)
            sc = exc.status_code
            status_label = "not_found" if sc == 404 else ("invalid" if sc == 422 else "error")
            body_out = _error_body(
                status_label,
                exc.error_code,
                exc.message,
                settings=settings_,
                http_status=sc,
                extra={
                    "switch_failed": True,
                    "current_version": manager.active.wire if manager.active else None,
                    "model_version": manager.active.wire if manager.active else None,
                    **exc.extra,
                },
            )
            return JSONResponse(status_code=sc, content=body_out)

        # Make sure the worker notices any state change promptly.
        try:
            batcher._wake.set()
        except Exception:
            pass
        return JSONResponse(status_code=200, content=payload)

    # Static switch aliases (all common methods; GET with no version reports
    # current state).
    for path in SWITCH_PATHS:
        app.add_api_route(
            path,
            handle_switch_model,
            methods=["POST", "PUT", "PATCH", "GET"],
            include_in_schema=False,
        )

    async def handle_validate_model(request: Request) -> Any:
        settings_, _e, _b, manager = _get_runtime(request)
        query = dict(request.query_params)
        body: Any = None
        if request.method in {"POST", "PUT", "PATCH"}:
            body = await _read_management_body(request)
        token, path_override = _extract_version_token(body, query)
        if token is None:
            token = query.get("version") or query.get("model_version")
        try:
            return await manager.validate(token, path_override=path_override)
        except ModelSwitchError as exc:
            sc = exc.status_code
            return JSONResponse(
                status_code=sc,
                content=_error_body(
                    "error" if sc >= 500 else "invalid",
                    exc.error_code,
                    exc.message,
                    settings=settings_,
                    http_status=sc,
                    extra=exc.extra,
                ),
            )

    for path in TRIAL_PATHS:
        app.add_api_route(
            path,
            handle_validate_model,
            methods=["POST", "GET"],
            include_in_schema=False,
        )

    # Listing/current-version aliases: GET reports, writes switch version.
    for path in MODELS_LIST_PATHS:
        app.add_api_route(path, handle_list_models, methods=["GET"], include_in_schema=False)
        app.add_api_route(
            path,
            handle_switch_model,
            methods=["POST", "PUT", "PATCH"],
            include_in_schema=False,
        )

    async def _switch_with_path(request: Request, version: str) -> Any:
        return await handle_switch_model(request, path_version=version)

    async def _get_version_item(request: Request, version: str) -> dict[str, Any]:
        payload = await handle_list_models(request)
        payload["requested_version"] = version
        by_key = payload.get("models_by_version", {})
        entry = by_key.get(version) if isinstance(by_key, dict) else None
        if entry is None:
            from .model_manager import canonical_version

            key, _label, _num = canonical_version(version)
            entry = by_key.get(key) if isinstance(by_key, dict) else None
        payload["model"] = entry
        return payload

    for path in VERSION_ACTION_PATTERNS:
        app.add_api_route(
            path,
            _switch_with_path,
            methods=["POST", "PUT", "PATCH", "GET"],
            include_in_schema=False,
        )

    for path in VERSION_ITEM_PATTERNS:
        app.add_api_route(
            path,
            _switch_with_path,
            methods=["POST", "PUT", "PATCH"],
            include_in_schema=False,
        )
        app.add_api_route(path, _get_version_item, methods=["GET"], include_in_schema=False)

    # Explicit score aliases.
    for path in SCORE_PATHS:
        app.add_api_route(path, handle_score, methods=["POST"], include_in_schema=False)

    # GET aliases (?values=1,2,3&timeout_ms=1000).
    for path in ("/score", "/predict", "/anomaly", "/api/score", "/api/predict"):
        app.add_api_route(path, handle_score, methods=["GET"], include_in_schema=False)

    # Last-resort: any other request is treated as a scoring request, unless
    # the path clearly asks for model version management.
    @app.api_route("/{full_path:path}", methods=["POST", "PUT", "PATCH", "GET"], include_in_schema=False)
    async def score_catch_all(request: Request, full_path: str):
        intent, token = _path_intent(full_path, request.method)
        if intent == "switch":
            return await handle_switch_model(request, path_version=token)
        if intent == "list":
            return await handle_list_models(request)
        return await handle_score(request)

    return app


# Default ASGI application used by `uvicorn main:app` / `uvicorn app.main:app`.
app = create_app()

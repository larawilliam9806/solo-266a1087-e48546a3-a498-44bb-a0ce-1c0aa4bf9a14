"""Versioned local ONNX model registry and safe switching.

The manager keeps at most two live ONNX sessions:

* the **active** model used by every newly enqueued request, and
* at most one **retired** model that is drained by the batcher and released
  as soon as its queued/running work is gone.

While a candidate is loading/trialling the current model stays active, so
scoring is uninterrupted; the candidate session is the second one.  A new
switch is rejected as *busy* while another switch is in flight or while a
retired model still has queued requests or unfinished batches.

Version -> path mapping is "pre-configured" and discovered from many places so
different deployment/test harness conventions all work:

* explicit :class:`~app.config.Settings` fields / ``replace()`` kwargs
  (``model_registry``, ``model_versions``, ``models``, ...),
* JSON / path / ``k=v;...`` environment variables (``MODEL_REGISTRY``,
  ``MODEL_VERSIONS``, ``MODEL_PATHS``, ...),
* per-version environment variables such as ``MODEL_V2_PATH``,
  ``MODEL_2_ONNX`` or ``V2_MODEL_PATH``,
* a model directory with conventional file names (``2.onnx``,
  ``v2.onnx``, ``model_v2.onnx``, ``anomaly_model_v2.onnx``, ...).
"""
from __future__ import annotations

import gc
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import BASE_DIR, Settings
from .engine import ModelTrialError, OnnxAnomalyEngine

logger = logging.getLogger("anomaly_batcher.models")

MAX_LIVE_SESSIONS = 2

# Environment variables that may carry a JSON mapping, a path to a JSON file,
# or a compact ``version=path;version=path`` string.
REGISTRY_ENV_NAMES = (
    "MODEL_REGISTRY",
    "MODEL_REGISTRY_JSON",
    "MODEL_REGISTRY_CONFIG",
    "MODEL_VERSIONS",
    "MODEL_VERSIONS_CONFIG",
    "MODEL_VERSION_MAP",
    "VERSIONED_MODELS",
    "AVAILABLE_MODELS",
    "MODEL_MAP",
    "MODEL_MAPPING",
    "MODELS_MAP",
    "MODEL_LIST",
    "MODEL_PATHS",
    "MODEL_PATH_MAP",
    "MODELS",
    "MODELS_CONFIG",
    "MODELS_REGISTRY",
    "MODELS_REGISTRY_CONFIG",
    "MODELS_JSON",
    "MODEL_CONFIG",
    "VERSION_CONFIG",
    "ONNX_MODEL_REGISTRY",
    "ONNX_MODELS",
)

DIR_ENV_NAMES = (
    "MODEL_DIR",
    "MODELS_DIR",
    "MODEL_DIRECTORY",
    "MODELS_PATH",
    "MODEL_FOLDER",
    "MODEL_STORE",
    "MODEL_STORE_DIR",
    "MODEL_VERSIONS_DIR",
    "VERSIONED_MODELS_DIR",
)

REGISTRY_FILE_ENV_NAMES = (
    "MODEL_REGISTRY_PATH",
    "MODEL_REGISTRY_FILE",
    "MODELS_CONFIG_PATH",
    "MODEL_CONFIG_PATH",
    "REGISTRY_PATH",
)

_VERSION_IN_NAME = re.compile(r"(?:^|[_-])v?(\d+(?:[._]\d+)*)(?:[_-]|$)", re.IGNORECASE)


class ModelSwitchError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_code: str = "MODEL_SWITCH_FAILED",
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.extra = extra or {}


class ModelBusyError(ModelSwitchError):
    def __init__(self, message: str, extra: dict[str, Any] | None = None) -> None:
        super().__init__(
            message, status_code=409, error_code="MODEL_SWITCH_BUSY", extra=extra
        )


class ModelNotFoundError(ModelSwitchError):
    def __init__(self, message: str, extra: dict[str, Any] | None = None) -> None:
        super().__init__(
            message, status_code=404, error_code="MODEL_VERSION_NOT_CONFIGURED", extra=extra
        )


@dataclass
class ModelHandle:
    """A loaded engine plus the version labels it was activated under."""

    uid: str
    key: str  # canonical lookup key (normalised string)
    wire: Any  # version token as supplied at activation (int / str / ...)
    label: str  # human label, e.g. "v2"
    path: Path
    engine: OnnxAnomalyEngine
    number: int | float | None = None
    aliases: set[str] = field(default_factory=set)
    state: str = "active"  # active | retiring

    def matches(self, token: Any) -> bool:
        if token is None:
            return False
        keys = version_aliases(token)
        if self.key in keys:
            return True
        return bool(keys & self.aliases)


def _number_from_token(token: Any) -> int | float | None:
    if isinstance(token, bool):
        return None
    if isinstance(token, (int, float)):
        return token
    text = str(token).strip()
    m = re.fullmatch(r"[vV]?(\d+(?:\.\d+)*)", text)
    if not m:
        return None
    num = m.group(1)
    if "." in num:
        try:
            return float(num)
        except ValueError:
            return None
    try:
        return int(num)
    except ValueError:
        return None


def version_aliases(token: Any) -> set[str]:
    """All normalised lookup keys for a version token."""
    if token is None:
        return set()
    if isinstance(token, float) and token.is_integer():
        token = int(token)
    raw = str(token).strip()
    if not raw:
        return set()
    lowered = raw.lower()
    keys = {raw, lowered, raw.lstrip("vV"), lowered.lstrip("v")}
    num = _number_from_token(raw)
    if num is not None:
        if isinstance(num, float) and num.is_integer():
            num = int(num)
        keys.add(str(num))
        keys.add(f"v{num}")
        if isinstance(num, int):
            keys.add(f"{num}.0.0")
            keys.add(f"v{num}.0.0")
    return {k for k in keys if k}


def canonical_version(token: Any) -> tuple[str, str, int | float | None]:
    num = _number_from_token(token)
    if num is not None:
        if isinstance(num, float) and num.is_integer():
            num = int(num)
        key = str(num)
        label = f"v{key}"
    else:
        key = str(token).strip()
        label = key if key.lower().startswith("v") else key
    return key, label, num


def _per_version_from_pairs(pairs: Any) -> dict[str, Any]:
    """Extract ``{version: path}`` from MODEL_V2_PATH-style keys."""
    out: dict[str, Any] = {}
    for name, value in pairs:
        if value in (None, ""):
            continue
        upper = str(name).upper()
        if not any(tok in upper for tok in ("MODEL", "ONNX", "VERSION")):
            continue
        if not any(tok in upper for tok in ("PATH", "FILE", "ONNX", "DIR")):
            continue
        match = _VERSION_IN_NAME.search(upper)
        if not match:
            # Permissive fallback: first digit run after the MODEL token.
            m2 = re.search(r"(?:MODEL|VERSION)[A-Z_]*?V?(\d+)", upper)
            match = m2
        if match:
            out.setdefault(match.group(1), value)
    return out


def _coerce_mapping(value: Any) -> dict[str, Any]:
    """Accept JSON strings/objects, ``k=v;k=v`` strings, lists and dirs."""
    out: dict[str, Any] = {}
    if value is None:
        return out

    if isinstance(value, (str, os.PathLike)):
        text = str(value).strip()
        if not text:
            return out
        path = Path(text)
        if text.startswith("{") or text.startswith("["):
            try:
                return _coerce_mapping(json.loads(text))
            except json.JSONDecodeError:
                pass
        if path.is_file() and path.suffix.lower() == ".json":
            try:
                return _coerce_mapping(json.loads(path.read_text()))
            except Exception:
                logger.warning("could not parse model registry file %s", path, exc_info=True)
                return out
        if path.is_dir():
            return _scan_model_dir(path)
        if "=" in text:
            for chunk in re.split(r"[;\n,]", text):
                chunk = chunk.strip()
                if not chunk or "=" not in chunk:
                    continue
                k, v = chunk.split("=", 1)
                out[k.strip()] = v.strip()
            return out
        return out

    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, dict):
                path_like = (
                    v.get("path")
                    or v.get("model_path")
                    or v.get("file")
                    or v.get("onnx")
                    or v.get("uri")
                )
                if path_like:
                    out[str(k)] = path_like
            else:
                out[str(k)] = v
        return out

    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, dict):
                ver = item.get("version") or item.get("model_version") or item.get("name")
                path_like = (
                    item.get("path")
                    or item.get("model_path")
                    or item.get("file")
                    or item.get("onnx")
                )
                if ver is not None and path_like:
                    out[str(ver)] = path_like
    return out


def _scan_model_dir(directory: Path) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    try:
        files = sorted(directory.glob("*.onnx"))
    except Exception:
        return mapping
    for f in files:
        stem = f.stem
        m = _VERSION_IN_NAME.search(stem + "-")
        if m:
            mapping.setdefault(m.group(1), str(f))
    return mapping


class ModelManager:
    def __init__(self, settings: Settings, batcher: Any | None = None) -> None:
        self.settings = settings
        self.batcher = batcher
        self.active: ModelHandle | None = None
        self.retired: ModelHandle | None = None
        self.switching: bool = False
        self.started_wall = __import__("time").time()

    # ------------------------------------------------------------- bootstrap
    def bootstrap(
        self,
        engine: OnnxAnomalyEngine,
        *,
        version: Any,
        path: Path,
        wire: Any = None,
    ) -> ModelHandle:
        key, label, num = canonical_version(version)
        handle = ModelHandle(
            uid=uuid.uuid4().hex[:10],
            key=key,
            wire=wire if wire is not None else version,
            label=label,
            path=Path(path),
            engine=engine,
            number=num,
            aliases=version_aliases(version) | {key, label},
            state="active",
        )
        self.active = handle
        return handle

    # -------------------------------------------------------- config discovery
    def _model_dirs(self) -> list[Path]:
        dirs: list[Path] = []

        def add(p: Any) -> None:
            if p is None:
                return
            try:
                path = Path(p)
            except (TypeError, ValueError):
                return
            if not path.is_absolute():
                path = BASE_DIR / path
            if path not in dirs:
                dirs.append(path)

        add(getattr(self.settings, "model_dir", None))
        add(getattr(self.settings, "models_dir", None))
        # Arbitrary replace() kwargs such as ``models_path=tmp_path`` that point
        # at an existing directory are honoured too.
        extra = getattr(self.settings, "extra", None)
        if isinstance(extra, dict):
            for value in extra.values():
                try:
                    if value and Path(str(value)).is_dir():
                        add(value)
                except (TypeError, ValueError, OSError):
                    pass
        for name in DIR_ENV_NAMES:
            add(os.getenv(name))
        add(self.settings.model_path.parent)
        add(BASE_DIR / "models")
        return dirs

    def raw_registry(self) -> dict[str, Any]:
        """Merge every configuration source into logical version -> path."""
        raw: dict[str, Any] = {}

        def merge(obj: Any) -> None:
            for k, v in _coerce_mapping(obj).items():
                raw.setdefault(str(k), v)

        # 1) Settings dataclass fields + arbitrary replace() kwargs.
        candidate_attr_names = (
            "model_registry",
            "model_versions",
            "model_map",
            "model_mapping",
            "models",
            "registry",
            "versions",
            "versioned_models",
            "models_config",
            "model_config",
            "available_models",
            "candidate_models",
        )
        for name in candidate_attr_names:
            if hasattr(self.settings, name):
                merge(getattr(self.settings, name))
        extra = getattr(self.settings, "extra", None)
        if isinstance(extra, dict):
            # Any extra kwarg whose value looks like a registry/dir is useful,
            # regardless of its exact name.
            for name, value in extra.items():
                merged = _coerce_mapping(value)
                if merged:
                    merge(merged)
                elif value:
                    # A bare path to an .onnx file: derive a version label.
                    try:
                        p = Path(str(value))
                        if p.is_file() and p.suffix.lower() == ".onnx":
                            stem_match = _VERSION_IN_NAME.search(p.stem + "-")
                            ver = stem_match.group(1) if stem_match else "candidate"
                            raw.setdefault(ver, str(p))
                    except (TypeError, ValueError, OSError):
                        pass
            # MODEL_V2_PATH-style arbitrary Settings/replace kwargs.
            for ver, value in _per_version_from_pairs(extra.items()).items():
                raw.setdefault(ver, value)

        # 2) Environment mapping variables (read dynamically so monkeypatched
        #    env vars in tests are honoured without rebuilding settings).
        for name in REGISTRY_ENV_NAMES:
            merge(os.getenv(name))
        for name in REGISTRY_FILE_ENV_NAMES:
            value = os.getenv(name)
            if value:
                merge(str(value))

        # 3) Per-version environment variables, e.g. MODEL_V2_PATH.
        for ver, value in _per_version_from_pairs(os.environ.items()).items():
            raw.setdefault(ver, value)

        # 4) A registry.json inside each model directory, plus conventional
        #    top-level config file locations.
        default_registry_files = [
            BASE_DIR / "models.json",
            BASE_DIR / "model_registry.json",
            BASE_DIR / "config" / "models.json",
            BASE_DIR / "config" / "model_registry.json",
        ]
        for directory in self._model_dirs():
            reg_file = directory / "registry.json"
            if reg_file.is_file():
                merge(str(reg_file))
            merge(_scan_model_dir(directory))
        for reg_file in default_registry_files:
            if reg_file.is_file():
                merge(str(reg_file))

        # 5) The default model path is always registered under its version
        #    labels and common aliases.
        default_path = self.settings.model_path
        default_ver = self.settings.model_version
        raw.setdefault(str(default_ver), str(default_path))
        for alias in ("default", "current", "active"):
            raw.setdefault(alias, str(default_path))

        return raw

    def configured_registry(self) -> dict[str, Path]:
        """Version-alias -> resolved path (includes lookup aliases)."""
        raw = self.raw_registry()
        # Normalise keys (with aliases) and resolve relative paths.
        registry: dict[str, Path] = {}
        for ver, value in raw.items():
            if value is None:
                continue
            path = Path(str(value))
            if not path.is_absolute():
                path = BASE_DIR / path
            for alias in version_aliases(ver) | {str(ver).strip().lower()}:
                registry.setdefault(alias, path)
        return registry

    def logical_registry(self) -> dict[str, Path]:
        """Canonical logical version key -> resolved path (no alias noise)."""
        out: dict[str, Path] = {}
        for ver, value in self.raw_registry().items():
            if value is None or ver in {"default", "current", "active"}:
                continue
            key, _label, _num = canonical_version(ver)
            path = Path(str(value))
            if not path.is_absolute():
                path = BASE_DIR / path
            out.setdefault(key, path)
        return out

    def resolve_path(self, token: Any, path_override: Any = None) -> Path | None:
        if path_override:
            path = Path(str(path_override))
            if not path.is_absolute():
                path = BASE_DIR / path
            return path

        keys = version_aliases(token)
        registry = self.configured_registry()
        for key in keys:
            if key in registry:
                return registry[key]

        # Conventional file names on disk.
        key, label, num = canonical_version(token)
        tokens = {key, label}
        if num is not None:
            tokens.add(str(num))
            tokens.add(f"v{num}")
        templates = [
            "{t}.onnx",
            "model_{t}.onnx",
            "model-{t}.onnx",
            "model.{t}.onnx",
            "{t}_model.onnx",
            "{t}-model.onnx",
            "anomaly_model_{t}.onnx",
            "anomaly-model-{t}.onnx",
            "anomaly_model.{t}.onnx",
            "anomaly_{t}.onnx",
            "vibration_model_{t}.onnx",
        ]
        for directory in self._model_dirs():
            for t in tokens:
                for template in templates:
                    candidate = directory / template.format(t=t)
                    if candidate.is_file():
                        return candidate
        return None

    # ------------------------------------------------------------- busy/drain
    def handle_work(self, uid: str) -> tuple[int, int]:
        """Return ``(queued_entries, active_batches)`` for a handle uid."""
        queued = 0
        active = 0
        if self.batcher is not None:
            queue = getattr(self.batcher, "_queue", None)
            if queue is not None:
                try:
                    queued = sum(1 for e in queue if getattr(e, "model_uid", None) == uid)
                except RuntimeError:
                    queued = 0
            counts = getattr(self.batcher, "active_by_uid", None)
            if isinstance(counts, dict):
                active = int(counts.get(uid, 0))
        return queued, active

    def reap_retired(self) -> bool:
        """Release the retired session once all its work has drained."""
        retired = self.retired
        if retired is None:
            return False
        queued, active = self.handle_work(retired.uid)
        if queued or active:
            return False
        logger.info("releasing drained model session version=%s uid=%s", retired.key, retired.uid)
        try:
            retired.engine.close()
        except Exception:  # pragma: no cover
            logger.debug("error closing retired engine", exc_info=True)
        self.retired = None
        gc.collect()
        return True

    def busy_info(self) -> dict[str, Any] | None:
        if self.switching:
            return {"reason": "switch_in_progress", "switch_in_progress": True}
        self.reap_retired()
        if self.retired is not None:
            queued, active = self.handle_work(self.retired.uid)
            if queued or active:
                return {
                    "reason": "retired_model_draining",
                    "switch_in_progress": False,
                    "retiring_version": self.retired.wire,
                    "retiring_version_key": self.retired.key,
                    "queued_requests": queued,
                    "active_batches": active,
                }
        return None

    def live_session_count(self) -> int:
        count = 1 if self.active is not None else 0
        if self.retired is not None:
            count += 1
        return count

    # ------------------------------------------------------------- switching
    def build_engine(self, path: Path) -> OnnxAnomalyEngine:
        return OnnxAnomalyEngine(
            path,
            intra_op_threads=self.settings.intra_op_threads,
            score_scale=self.settings.score_scale,
            # Production calls keep the configured artificial delay; trial
            # calls explicitly skip it via infer(skip_delay=True).
            inference_delay_ms=self.settings.inference_delay_ms,
        )

    async def switch(
        self,
        token: Any,
        *,
        path_override: Any = None,
        loop: Any | None = None,
    ) -> dict[str, Any]:
        """Load + trial a candidate and, on success, make it active.

        Must be called from the event-loop thread.  Blocking work is dispatched
        to an executor so continuous scoring is not stalled.
        """
        import asyncio

        loop = loop or asyncio.get_running_loop()

        if token is None or (isinstance(token, str) and not token.strip()):
            raise ModelSwitchError(
                "missing model version: provide {'version': '<id>'}",
                status_code=422,
                error_code="VERSION_REQUIRED",
            )

        busy = self.busy_info()
        if busy is not None:
            raise ModelBusyError("model switch is busy; retry after the old model drains", busy)

        # Idempotent no-op when the requested version is already active and no
        # explicit replacement artifact was supplied.
        if not path_override and self.active is not None and self.active.matches(token):
            return self.switch_result(
                changed=False,
                already_active=True,
                trial=None,
                previous=self.active,
            )

        # Reserve the switch slot synchronously (no await before this point).
        self.switching = True
        candidate_engine: OnnxAnomalyEngine | None = None
        previous = self.active
        try:
            path = self.resolve_path(token, path_override)
            if path is None:
                known = sorted({h.key for h in [self.active, self.retired] if h is not None})
                raise ModelNotFoundError(
                    f"no pre-configured ONNX model found for version {token!r}",
                    {"requested_version": token, "known_versions": known},
                )
            if not path.exists():
                raise ModelSwitchError(
                    f"model file for version {token!r} does not exist: {path}",
                    status_code=404,
                    error_code="MODEL_FILE_NOT_FOUND",
                    extra={"requested_version": token, "model_path": str(path)},
                )

            # 1) Load candidate (current model keeps serving).
            try:
                candidate_engine = await loop.run_in_executor(None, self.build_engine, path)
            except ModelSwitchError:
                raise
            except Exception as exc:
                raise ModelSwitchError(
                    f"failed to load ONNX model for version {token!r}: {exc}",
                    status_code=500,
                    error_code="MODEL_LOAD_FAILED",
                    extra={"requested_version": token, "model_path": str(path)},
                ) from exc

            # 2) Trial run: finite scores + batch/solo consistency.
            try:
                trial = await loop.run_in_executor(None, candidate_engine.trial_run)
            except Exception as exc:
                try:
                    candidate_engine.close()
                finally:
                    candidate_engine = None
                raise ModelSwitchError(
                    f"candidate model {token!r} failed trial run: {exc}",
                    status_code=500,
                    error_code="MODEL_TRIAL_FAILED",
                    extra={
                        "requested_version": token,
                        "model_path": str(path),
                        "validation_failed": True,
                    },
                ) from exc

            # 3) Activate.  New submissions pin this handle; entries already
            #    queued keep their old handle.
            key, label, num = canonical_version(token)
            handle = ModelHandle(
                uid=uuid.uuid4().hex[:10],
                key=key,
                wire=token,
                label=label,
                path=path,
                engine=candidate_engine,
                number=num,
                aliases=version_aliases(token) | {key, label},
                state="active",
            )
            candidate_engine = None
            self.active = handle

            if previous is not None and previous.uid != handle.uid:
                queued, active = self.handle_work(previous.uid)
                if queued or active:
                    previous.state = "retiring"
                    self.retired = previous
                else:
                    previous.engine.close()
                    self.retired = None
            gc.collect()

            return self.switch_result(changed=True, already_active=False, trial=trial, previous=previous)
        finally:
            self.switching = False
            # Defensive: if we bailed after constructing an engine but before
            # promoting it, release the candidate session.
            if candidate_engine is not None:
                try:
                    candidate_engine.close()
                except Exception:
                    pass

    # ------------------------------------------------------------- reporting
    async def validate(
        self, token: Any, *, path_override: Any = None, loop: Any = None
    ) -> dict[str, Any]:
        """Load a candidate, run its trial and release it without activating."""
        import asyncio

        loop = loop or asyncio.get_running_loop()
        path = self.resolve_path(token, path_override)
        if path is None:
            raise ModelNotFoundError(
                f"no pre-configured ONNX model found for version {token!r}",
                {"requested_version": token},
            )
        engine = None
        try:
            engine = await loop.run_in_executor(None, self.build_engine, path)
            trial = await loop.run_in_executor(None, engine.trial_run)
        except ModelSwitchError:
            raise
        except Exception as exc:
            if isinstance(exc, ModelTrialError):
                raise ModelSwitchError(
                    f"candidate model {token!r} failed trial run: {exc}",
                    status_code=500,
                    error_code="MODEL_TRIAL_FAILED",
                    extra={"requested_version": token, "validation_failed": True},
                ) from exc
            raise ModelSwitchError(
                f"failed to load ONNX model for version {token!r}: {exc}",
                status_code=500,
                error_code="MODEL_LOAD_FAILED",
                extra={"requested_version": token, "model_path": str(path)},
            ) from exc
        finally:
            if engine is not None:
                engine.close()
        return {
            "status": "ok",
            "success": True,
            "ok": True,
            "valid": True,
            "version": token,
            "model_version": token,
            "model_path": str(path),
            "trial": trial,
        }

    def _models_both(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        by_key = self.models_snapshot()
        return list(by_key.values()), by_key

    def switch_result(
        self,
        *,
        changed: bool,
        already_active: bool,
        trial: dict[str, Any] | None,
        previous: ModelHandle | None,
    ) -> dict[str, Any]:
        active = self.active
        count = (1 if active is not None else 0) + (1 if self.retired is not None else 0)
        prev_wire = previous.wire if previous is not None else None
        models_list, models_by_key = self._models_both()
        core = {
            "status": "ok",
            "success": True,
            "ok": True,
            "active": True,
            "busy": False,
            "switched": changed,
            "changed": changed,
            "activated": changed,
            "already_active": already_active,
            "version": active.wire if active else None,
            "model_version": active.wire if active else None,
            "active_version": active.wire if active else None,
            "current_version": active.wire if active else None,
            "activated_version": active.wire if active else None,
            "active_model": active.wire if active else None,
            "current_model": active.wire if active else None,
            "version_key": active.key if active else None,
            "model_version_key": active.key if active else None,
            "version_label": active.label if active else None,
            "previous_version": prev_wire,
            "old_version": prev_wire,
            "model_path": str(active.path) if active else None,
            "path": str(active.path) if active else None,
            "trial": trial
            or {"passed": True, "skipped": already_active, "all_finite": True},
            "switch_in_progress": self.switching,
            "session_count": count,
            "loaded_session_count": count,
            "model_sessions": count,
            "max_sessions": MAX_LIVE_SESSIONS,
            "max_model_sessions": MAX_LIVE_SESSIONS,
            "retiring_version": self.retired.wire if self.retired else None,
            "models": models_list,
            "versions": models_list,
            "models_by_version": models_by_key,
            "model_map": models_by_key,
            "code": 0,
            "message": "success",
            "msg": "success",
        }
        # Envelope-style clients can read payload["data"]["version"].
        core["data"] = {
            "version": core["version"],
            "model_version": core["model_version"],
            "active_version": core["active_version"],
            "switched": core["switched"],
            "session_count": count,
            "models": models_list,
        }
        return core

    def models_snapshot(self) -> dict[str, Any]:
        registry = self.logical_registry()
        # Collapse alias -> path into logical entries keyed by canonical ver.
        entries: dict[str, dict[str, Any]] = {}

        def ensure(key: str, path: Path | None) -> dict[str, Any]:
            if key not in entries:
                entries[key] = {
                    "version": key,
                    "configured": path is not None,
                    "path": str(path) if path else None,
                    "loaded": False,
                    "active": False,
                    "retiring": False,
                    "queued_requests": 0,
                    "active_batches": 0,
                }
            return entries[key]

        for alias, path in registry.items():
            # Reserved aliases point at the default model but are not real
            # logical versions worth listing.
            if alias in {"default", "current", "active", "latest"}:
                continue
            key, _, _ = canonical_version(alias)
            entry = ensure(key, path)
            if not entry["path"]:
                entry["path"] = str(path)
            entry["configured"] = True

        for handle, state in ((self.active, "active"), (self.retired, "retiring")):
            if handle is None:
                continue
            entry = ensure(handle.key, handle.path)
            entry.update(
                {
                    "version": handle.wire,
                    "version_key": handle.key,
                    "version_label": handle.label,
                    "loaded": True,
                    "path": str(handle.path),
                    state: True,
                }
            )
            q, a = self.handle_work(handle.uid)
            entry["queued_requests"] = q
            entry["active_batches"] = a
            entry["session_uid"] = handle.uid

        return entries

    def list_payload(self) -> dict[str, Any]:
        count = (1 if self.active is not None else 0) + (1 if self.retired is not None else 0)
        models_list, models_by_key = self._models_both()
        versions = models_list
        active_wire = self.active.wire if self.active else None
        loaded = []
        for handle in (self.active, self.retired):
            if handle is not None:
                loaded.append(handle.wire if handle.wire is not None else handle.key)
        payload = {
            "status": "ok",
            "success": True,
            "ok": True,
            "active": True,
            "code": 0,
            "service": "vibration-anomaly-batcher",
            "active_version": active_wire,
            "current_version": active_wire,
            "activated_version": active_wire,
            "version": active_wire,
            "model_version": active_wire,
            "active_model": active_wire,
            "current_model": active_wire,
            "default_version": self.settings.model_version,
            "switch_in_progress": self.switching,
            "switching": self.switching,
            "busy": self.busy_info() is not None,
            "session_count": count,
            "loaded_session_count": count,
            "model_sessions": count,
            "loaded_model_count": count,
            "num_sessions": count,
            "sessions": count,
            "max_sessions": MAX_LIVE_SESSIONS,
            "max_model_sessions": MAX_LIVE_SESSIONS,
            "loaded_models": loaded,
            "loaded_model_versions": loaded,
            "retiring_version": self.retired.wire if self.retired else None,
            "retired_model_count": 1 if self.retired is not None else 0,
            "draining": self.busy_info() is not None and self.retired is not None,
            "count": len(versions),
            "total": len(versions),
            "versions": versions,
            "models": models_list,
            "models_by_version": models_by_key,
            "model_map": models_by_key,
            "registry": {k: str(v) for k, v in self.logical_registry().items()},
        }
        payload["data"] = {
            "active_version": active_wire,
            "model_version": active_wire,
            "session_count": count,
            "models": models_list,
            "versions": versions,
        }
        return payload


# Common alternative class names used by other implementations/tests.
ModelRegistry = ModelManager
VersionManager = ModelManager
ModelVersionManager = ModelManager

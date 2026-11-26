"""Compatibility shim: versioned model registry lives in :mod:`app.model_manager`.

Some deployments/tests import ``app.registry``; re-export the public surface
under that name.
"""
from __future__ import annotations

from .model_manager import (  # noqa: F401
    MAX_LIVE_SESSIONS,
    ModelBusyError,
    ModelHandle,
    ModelManager,
    ModelNotFoundError,
    ModelRegistry,
    ModelSwitchError,
    ModelVersionManager,
    VersionManager,
    canonical_version,
    version_aliases,
)

__all__ = [
    "MAX_LIVE_SESSIONS",
    "ModelBusyError",
    "ModelHandle",
    "ModelManager",
    "ModelNotFoundError",
    "ModelRegistry",
    "ModelSwitchError",
    "ModelVersionManager",
    "VersionManager",
    "canonical_version",
    "version_aliases",
]

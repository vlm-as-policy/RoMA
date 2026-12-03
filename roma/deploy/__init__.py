"""Inference client and closed-loop rollout runner for RoMA."""

from __future__ import annotations

from typing import Any

__all__ = ["encode_image_data_url", "evaluate_tasks", "normalize_model_reply", "predict", "run_episode"]

_EXPORTS = {
    "encode_image_data_url": ("roma.deploy.client", "encode_image_data_url"),
    "normalize_model_reply": ("roma.deploy.client", "normalize_model_reply"),
    "predict": ("roma.deploy.client", "predict"),
    "evaluate_tasks": ("roma.deploy.runner", "evaluate_tasks"),
    "run_episode": ("roma.deploy.runner", "run_episode"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr])
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Standalone SAPIEN 3.0 + mplib 0.2.1 HTTP simulator server for RoMA SAPIEN environments.

Implements the RoMA HTTP simulator contract (/health, /reset, /step, /keepalive, /close)
and structured policy protocol (<think>, NOTES:, COMMANDS:) for Franka and PiPER+Pika
tabletop manipulation environments.
"""

from __future__ import annotations

__all__ = [
    "AssetRepository",
    "SapienWorld",
    "SapienEpisode",
    "SapienServerPool",
]

__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "AssetRepository": ("roma.sim.sapien.assets", "AssetRepository"),
    "SapienWorld": ("roma.sim.sapien.world", "SapienWorld"),
    "SapienEpisode": ("roma.sim.sapien.world", "SapienEpisode"),
    "SapienServerPool": ("roma.sim.sapien.server", "SapienServerPool"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

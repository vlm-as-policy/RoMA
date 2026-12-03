"""veRL AgentLoop entry point for RoMA simulator rollouts."""

from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop import agent_loop
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

from roma.rl.episode import EpisodeRunner

EXPECTED_PATCH_VERSION = 2

if getattr(agent_loop, "ROMA_TURN_BATCH_VERSION", None) != EXPECTED_PATCH_VERSION:
    raise ImportError(
        "Install patched veRL v0.8.0 via `bash 3rdparty/verl/scripts/checkout_verl.sh` "
        "(see docs/getting_started/installation.md)."
    )


class SimulatorLoop(EpisodeRunner, AgentLoopBase):
    """Multi-turn simulator agent loop returning one ``AgentLoopOutput`` per turn."""

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> list[AgentLoopOutput]:
        rows = await super().run(sampling_params, **kwargs)
        return [AgentLoopOutput(**row) for row in rows]

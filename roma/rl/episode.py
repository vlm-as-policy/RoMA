"""Multi-turn closed-loop episode runner for veRL's AgentLoop interface.

Each turn starts from a fresh single-turn prompt containing the system prompt,
current observation text, and current ordered camera frames (no frame stacking).
The simulator maintains physical state and persistent NOTES across turns. Every
generated turn becomes an independent training row sharing the episode's binary
terminal outcome reward (1.0 on ``success``, 0.0 otherwise).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any
from uuid import uuid4

from roma.protocol.prompt import build_verl_messages
from roma.sim.http_client import SimulatorClient

_FALLBACK_EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")


def strip_trailing_eos(text: str, eos_token: str | None = None) -> str:
    """Remove trailing EOS markers from a decoded completion."""
    candidates = []
    if eos_token:
        candidates.append(eos_token)
    for token in _FALLBACK_EOS_TOKENS:
        if token not in candidates:
            candidates.append(token)
    result = text
    changed = True
    while changed:
        changed = False
        for marker in candidates:
            if marker and result.endswith(marker):
                result = result[: -len(marker)]
                changed = True
    return result


class EpisodeRunner:
    """Mixin implementing RoMA's single-turn-prompt multi-turn RL rollout."""

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> list[dict[str, Any]]:
        sim_url = os.environ["ROMA_SIM_URL"].rstrip("/")
        timeout = float(os.environ.get("ROMA_SIM_TIMEOUT", "300"))
        info = kwargs["extra_info"]
        limit = int(info["max_turns"])
        if limit < 1:
            raise ValueError("max_turns must be positive")

        client = SimulatorClient(sim_url, timeout=timeout)
        obs = await asyncio.to_thread(
            client.reset,
            spec=str(info["spec"]),
            seed=int(info["seed"]),
            max_turns=limit,
        )
        episode_id = obs["episode_id"]
        try:
            return await self.play(client, episode_id, obs, limit, sampling_params)
        finally:
            try:
                await asyncio.to_thread(client.close, episode_id=episode_id)
            except Exception:
                pass

    async def play(
        self,
        client: SimulatorClient,
        episode_id: str,
        obs: dict[str, Any],
        limit: int,
        sampling_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        system = obs["system"]
        budget = int(self.rollout_config.response_length)
        success = False

        for _ in range(limit):
            messages = build_verl_messages(
                obs.get("system", system),
                obs["user_text"],
                obs.get("images") or (),
            )
            media = await self.process_multi_modal_info(messages)
            frames = media.get("images") or None
            prompt_ids = await self.apply_chat_template(messages, images=frames)

            generation = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids,
                image_data=frames,
                sampling_params=dict(sampling_params, max_tokens=budget),
            )
            tokens = list(generation.token_ids)
            if not 0 < len(tokens) <= budget:
                raise ValueError(f"Invalid completion length {len(tokens)} (expected 1..{budget})")

            need_logprobs = bool(sampling_params.get("logprobs"))
            logprobs = list(generation.log_probs) if (need_logprobs and generation.log_probs is not None) else None
            if need_logprobs and (logprobs is None or len(logprobs) != len(tokens)):
                raise ValueError("Missing or mismatched rollout token log probabilities")

            rows.append(
                {
                    "prompt_ids": prompt_ids,
                    "response_ids": tokens,
                    "response_mask": [1] * len(tokens),
                    "response_logprobs": logprobs,
                    "multi_modal_data": media,
                    "num_turns": 2,
                    "metrics": {},
                }
            )

            raw_reply = self.tokenizer.decode(tokens, skip_special_tokens=False)
            reply = strip_trailing_eos(raw_reply, getattr(self.tokenizer, "eos_token", None))
            obs = await asyncio.to_thread(client.step, episode_id=episode_id, reply=reply)
            if obs["done"]:
                success = obs.get("outcome") == "success"
                break

        terminal_reward = 1.0 if success else 0.0
        for row in rows:
            row["reward_score"] = terminal_reward
        return rows

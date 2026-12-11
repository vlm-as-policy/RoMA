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
from roma.sim.http_client import SimulatorClient, SimulatorHTTPError
from roma.sim.pool import (
    DEFAULT_KEEPALIVE_S,
    SimulatorPoolClient,
    async_keepalive_lease,
    is_retryable_reset_error,
)

_FALLBACK_EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")


def _is_retryable_episode_error(exc: Exception) -> bool:
    if is_retryable_reset_error(exc):
        return True
    if isinstance(exc, SimulatorHTTPError) and exc.status == 404:
        return True
    return False


def _resolve_affinity_key(spec: str, seed: int, mode: str) -> str | None:
    normalized = mode.strip().lower()
    if normalized in ("", "spec"):
        return spec
    if normalized == "spec_seed":
        return f"{spec}|{seed}"
    if normalized in ("none", "random"):
        return None
    raise ValueError(f"Unsupported ROMA_SIM_AFFINITY={mode!r} (expected 'spec', 'spec_seed', or 'random')")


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
        pool = SimulatorPoolClient.from_env()
        keepalive_s = float(os.environ.get("ROMA_SIM_KEEPALIVE", str(DEFAULT_KEEPALIVE_S)))
        affinity_mode = os.environ.get("ROMA_SIM_AFFINITY", "spec")
        max_attempts = max(1, int(os.environ.get("ROMA_SIM_EPISODE_RETRIES", "3")))
        info = kwargs["extra_info"]
        spec = str(info["spec"])
        seed = int(info["seed"])
        limit = int(info["max_turns"])
        if limit < 1:
            raise ValueError("max_turns must be positive")

        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            client, obs = await pool.async_reset(
                spec=spec,
                seed=seed,
                max_turns=limit,
                affinity_key=_resolve_affinity_key(spec, seed, affinity_mode),
            )
            episode_id = obs["episode_id"]
            try:
                async with async_keepalive_lease(client, episode_id, interval_s=keepalive_s):
                    return await self.play(client, episode_id, obs, limit, sampling_params)
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts and _is_retryable_episode_error(exc):
                    await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
                    continue
                raise
            finally:
                try:
                    await asyncio.to_thread(client.close, episode_id=episode_id)
                except Exception:
                    pass
        assert last_exc is not None
        raise last_exc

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
        valid_turns = 0
        max_loop_iters = limit + 25

        for _ in range(max_loop_iters):
            if valid_turns >= limit:
                break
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
            step_info = obs.get("info") if isinstance(obs.get("info"), dict) else {}
            if step_info.get("valid", True):
                valid_turns += 1
            if obs["done"]:
                success = obs.get("outcome") == "success"
                break

        terminal_reward = 1.0 if success else 0.0
        for row in rows:
            row["reward_score"] = terminal_reward
        return rows

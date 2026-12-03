"""Episode-level GRPO turn-batch assembly for veRL.

Aligns independent per-turn rollout rows back to their source episodes so that:
1. Optional one-wave oversampling filters out zero-variance (all-0 / all-1) prompt
   groups and caps surviving signal groups to ``algorithm.roma_target_groups``.
2. Episode-level GRPO outcome advantages are computed once per episode using
   upstream ``compute_grpo_outcome_advantage`` and broadcast to all turns of that
   episode.
3. The expanded turn batch is padded only to the exact divisibility boundary
   required by ``dp_size * roma_num_mini_batches * micro_bsz`` (marking padded
   rows with ``roma_is_padding=True`` and zeroing their masks and advantages).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Sequence


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    getter = getattr(obj, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(obj, key, default)


def select_signal_groups(
    uids: Sequence[Any],
    ep_scores: Sequence[float],
    *,
    filter_zero_var: bool,
    target_groups: int | None,
) -> tuple[list[int], dict[str, int]]:
    """Select episode indices for GRPO, optionally dropping all-0 / all-1 groups.

    Preserves dataloader prompt order. If ``filter_zero_var`` is enabled and no
    group has non-zero variance (for example during a tiny smoke run), falls back
    to keeping up to ``target_groups`` groups so training does not crash on an
    empty batch.
    """
    scores_list = [float(s) for s in ep_scores]
    groups: OrderedDict[Any, list[int]] = OrderedDict()
    for idx, uid in enumerate(uids):
        groups.setdefault(uid, []).append(idx)

    all_keys = list(groups.keys())
    signal_keys = [
        key for key in all_keys if min(scores_list[i] for i in groups[key]) < max(scores_list[i] for i in groups[key])
    ]

    cap = int(target_groups) if target_groups is not None and int(target_groups) > 0 else None

    if filter_zero_var:
        chosen = signal_keys if signal_keys else all_keys
        if cap is not None:
            chosen = chosen[:cap]
    else:
        chosen = all_keys[:cap] if cap is not None else all_keys

    selected_indices: list[int] = []
    for key in chosen:
        selected_indices.extend(groups[key])

    stats = {
        "groups_total": len(all_keys),
        "groups_with_signal": len(signal_keys),
        "groups_selected": len(chosen),
    }
    return selected_indices, stats


def compute_turn_divisor(config: Any, dp_size: int | None = None) -> int:
    """Compute the exact batch-size divisor required for fixed mini-batch updates."""
    num_mini_batches = int(_cfg_get(config.algorithm, "roma_num_mini_batches", 1))
    if num_mini_batches < 1:
        raise ValueError(f"roma_num_mini_batches must be >= 1, got {num_mini_batches}")

    if dp_size is None:
        fsdp_cfg = _cfg_get(config.actor_rollout_ref.actor, "fsdp_config", None)
        sp_size = max(1, int(_cfg_get(fsdp_cfg, "ulysses_sequence_parallel_size", 1) or 1))
        world = int(config.trainer.nnodes) * int(config.trainer.n_gpus_per_node)
        if world < 1:
            raise ValueError(f"Invalid GPU world size: {world}")
        dp_size = max(1, world // sp_size)
    if dp_size < 1:
        raise ValueError(f"dp_size must be >= 1, got {dp_size}")

    use_dynamic = bool(_cfg_get(config.actor_rollout_ref.actor, "use_dynamic_bsz", False))
    micro_bsz = 1 if use_dynamic else max(1, int(_cfg_get(config.actor_rollout_ref.actor, "ppo_micro_batch_size_per_gpu", 1) or 1))
    return num_mini_batches * dp_size * micro_bsz


def build_turn_batch(
    episodes: Any,
    turns: Any,
    config: Any,
    metrics: dict[str, Any],
    *,
    dp_size: int | None = None,
    _compute_grpo_fn: Any = None,
    _pad_fn: Any = None,
) -> Any:
    """Assemble a GRPO training batch from independent per-turn rollout outputs."""
    import numpy as np
    import torch

    if _compute_grpo_fn is None or _pad_fn is None:
        from verl.protocol import pad_dataproto_to_divisor
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

        if _compute_grpo_fn is None:
            _compute_grpo_fn = compute_grpo_outcome_advantage
        if _pad_fn is None:
            _pad_fn = pad_dataproto_to_divisor

    parent = np.asarray(turns.non_tensor_batch.pop("roma_episode_index"), dtype=np.int64)
    ids, first = np.unique(parent, return_index=True)
    if not np.array_equal(ids, np.arange(len(episodes))):
        raise ValueError("Missing or unexpected episode index in rollout results")

    ep_scores = turns.batch["rm_scores"].sum(-1)[first, None]
    metrics["roma/episode_success_rate_all"] = float(ep_scores.mean().item())
    metrics["roma/episode_count_all"] = int(len(episodes))

    filter_zero_var = bool(_cfg_get(config.algorithm, "roma_filter_zero_var_groups", False))
    target_groups = _cfg_get(config.algorithm, "roma_target_groups", None)
    selected_ep_list, group_stats = select_signal_groups(
        list(episodes.non_tensor_batch["uid"]),
        ep_scores.detach().cpu().numpy().reshape(-1).tolist(),
        filter_zero_var=filter_zero_var,
        target_groups=target_groups,
    )
    selected_ep_idxs = np.asarray(selected_ep_list, dtype=np.int64)

    metrics["roma/groups_total"] = group_stats["groups_total"]
    metrics["roma/groups_with_signal"] = group_stats["groups_with_signal"]
    metrics["roma/groups_selected"] = group_stats["groups_selected"]

    if len(selected_ep_idxs) < len(episodes):
        remap = np.full(len(episodes), -1, dtype=np.int64)
        remap[selected_ep_idxs] = np.arange(len(selected_ep_idxs), dtype=np.int64)
        keep_turns = remap[parent] >= 0
        turns = turns.select_idxs(keep_turns)
        parent = remap[parent[keep_turns]]
        episodes = episodes.select_idxs(selected_ep_idxs)
        ep_scores = ep_scores[selected_ep_idxs]

    advantages, _ = _compute_grpo_fn(
        ep_scores,
        torch.ones_like(ep_scores),
        episodes.non_tensor_batch["uid"],
        norm_adv_by_std_in_grpo=bool(_cfg_get(config.algorithm, "norm_adv_by_std_in_grpo", True)),
    )

    batch = episodes.select_idxs(parent).union(turns)
    batch.batch["roma_episode_advantage"] = advantages[parent]
    batch.non_tensor_batch["roma_is_padding"] = np.zeros(len(turns), dtype=bool)

    metrics["roma/episode_success_rate"] = float(ep_scores.mean().item())
    metrics["roma/episode_count"] = int(len(episodes))
    metrics["roma/turn_count"] = int(len(turns))

    divisor = compute_turn_divisor(config, dp_size=dp_size)
    batch, extra = _pad_fn(batch, divisor)
    metrics["roma/padded_turn_count"] = int(extra)
    if extra:
        batch.batch["response_mask"][-extra:] = 0
        batch.batch["rm_scores"][-extra:] = 0
        batch.batch["roma_episode_advantage"][-extra:] = 0
        batch.non_tensor_batch["roma_is_padding"][-extra:] = True
    return batch

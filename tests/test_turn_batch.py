import importlib.util
import unittest
from types import SimpleNamespace

from roma.rl.turn_batch import build_turn_batch, compute_turn_divisor, select_signal_groups


class _MiniDataProto:
    """Minimal DataProto stand-in for CPU testing without requiring veRL installed."""

    def __init__(self, batch, non_tensor_batch):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch

    def __len__(self):
        if self.batch:
            return len(next(iter(self.batch.values())))
        return len(next(iter(self.non_tensor_batch.values())))

    def select_idxs(self, idxs):
        import numpy as np

        idx_arr = np.asarray(idxs)
        new_batch = {k: v[idx_arr] for k, v in self.batch.items()}
        new_nt = {k: v[idx_arr] for k, v in self.non_tensor_batch.items()}
        return _MiniDataProto(new_batch, new_nt)

    def union(self, other):
        batch = dict(self.batch)
        batch.update(other.batch)
        nt = dict(self.non_tensor_batch)
        nt.update(other.non_tensor_batch)
        return _MiniDataProto(batch, nt)


def _mini_pad(proto, divisor):
    import numpy as np
    import torch

    n = len(proto)
    extra = (divisor - (n % divisor)) % divisor
    if extra == 0:
        return proto, 0
    pad_idxs = np.arange(extra) % n
    batch = {k: torch.cat([v, v[pad_idxs].clone()], dim=0) for k, v in proto.batch.items()}
    nt = {k: np.concatenate([v, v[pad_idxs].copy()], axis=0) for k, v in proto.non_tensor_batch.items()}
    return _MiniDataProto(batch, nt), extra


def _mini_grpo(scores, mask, uids, norm_adv_by_std_in_grpo=True, epsilon=1e-6):
    import torch

    s = scores.sum(dim=-1)
    adv = torch.zeros_like(s)
    groups = {}
    for i, u in enumerate(uids):
        groups.setdefault(u, []).append(i)
    for idxs in groups.values():
        vals = s[idxs]
        mean = vals.mean()
        if norm_adv_by_std_in_grpo:
            std = vals.std()
            norm = (vals - mean) / (std + epsilon) if vals.numel() > 1 else torch.zeros_like(vals)
        else:
            norm = vals - mean
        adv[idxs] = norm
    out = adv.unsqueeze(-1) * mask
    return out, out


class TurnBatchPureTests(unittest.TestCase):
    def test_select_signal_groups_oversampling_and_cap(self):
        # 4 groups x 2 rollouts: g0 all-0, g1 mixed, g2 all-1, g3 mixed
        uids = ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"]
        scores = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]

        idxs, stats = select_signal_groups(uids, scores, filter_zero_var=True, target_groups=1)
        self.assertEqual(idxs, [2, 3])
        self.assertEqual(stats, {"groups_total": 4, "groups_with_signal": 2, "groups_selected": 1})

        idxs2, stats2 = select_signal_groups(uids, scores, filter_zero_var=True, target_groups=4)
        self.assertEqual(idxs2, [2, 3, 6, 7])
        self.assertEqual(stats2["groups_selected"], 2)

    def test_select_signal_groups_fallback_when_no_signal(self):
        uids = ["g0", "g0", "g1", "g1"]
        scores = [0.0, 0.0, 1.0, 1.0]
        idxs, stats = select_signal_groups(uids, scores, filter_zero_var=True, target_groups=1)
        self.assertEqual(idxs, [0, 1])
        self.assertEqual(stats["groups_with_signal"], 0)
        self.assertEqual(stats["groups_selected"], 1)

    def test_compute_turn_divisor_respects_minibatches_dp_and_sp(self):
        cfg = SimpleNamespace(
            algorithm={"roma_num_mini_batches": 2},
            actor_rollout_ref=SimpleNamespace(
                actor={
                    "use_dynamic_bsz": True,
                    "ppo_micro_batch_size_per_gpu": 1,
                    "fsdp_config": {"ulysses_sequence_parallel_size": 4},
                }
            ),
            trainer=SimpleNamespace(nnodes=2, n_gpus_per_node=8),
        )
        # 16 GPUs / SP=4 => dp_size=4; 2 mini-batches * 4 = 8
        self.assertEqual(compute_turn_divisor(cfg), 8)
        self.assertEqual(compute_turn_divisor(cfg, dp_size=16), 32)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "requires torch and numpy",
)
class TurnBatchTensorTests(unittest.TestCase):
    def _make_config(self, *, filter_zero_var=False, target_groups=None, num_mini_batches=2):
        return SimpleNamespace(
            algorithm={
                "norm_adv_by_std_in_grpo": True,
                "roma_num_mini_batches": num_mini_batches,
                "roma_filter_zero_var_groups": filter_zero_var,
                "roma_target_groups": target_groups,
            },
            actor_rollout_ref=SimpleNamespace(
                actor={"use_dynamic_bsz": True, "ppo_micro_batch_size_per_gpu": 1, "fsdp_config": {}},
                rollout=SimpleNamespace(n=2),
            ),
            trainer=SimpleNamespace(nnodes=1, n_gpus_per_node=2),
        )

    def test_unequal_lengths_episode_grpo_and_clean_padding(self):
        import numpy as np
        import torch

        episodes = _MiniDataProto(
            batch={"trial": torch.tensor([0, 1])},
            non_tensor_batch={"uid": np.array(["task_a", "task_a"], dtype=object)},
        )
        # Episode 0 has 1 turn (score 0), Episode 1 has 2 turns (score 1) => 3 turns total.
        turns = _MiniDataProto(
            batch={
                "responses": torch.tensor([[12], [10], [13]]),
                "response_mask": torch.ones(3, 1, dtype=torch.long),
                "rm_scores": torch.tensor([[1.0], [0.0], [1.0]]),
            },
            non_tensor_batch={"roma_episode_index": np.array([1, 0, 1], dtype=object)},
        )
        metrics = {}
        # dp_size=2, num_mini_batches=2 => divisor=4 => pads 3 -> 4 (extra=1)
        batch = build_turn_batch(
            episodes,
            turns,
            self._make_config(num_mini_batches=2),
            metrics,
            dp_size=2,
            _compute_grpo_fn=_mini_grpo,
            _pad_fn=_mini_pad,
        )
        self.assertEqual(len(batch), 4)
        self.assertEqual(metrics["roma/episode_success_rate"], 0.5)
        self.assertEqual(metrics["roma/turn_count"], 3)
        self.assertEqual(metrics["roma/padded_turn_count"], 1)
        self.assertEqual(batch.batch["response_mask"].flatten().tolist(), [1, 1, 1, 0])
        self.assertEqual(batch.non_tensor_batch["roma_is_padding"].tolist(), [False, False, False, True])
        expected_adv = torch.tensor([0.5**0.5, -(0.5**0.5), 0.5**0.5, 0.0])
        torch.testing.assert_close(batch.batch["roma_episode_advantage"].flatten(), expected_adv, rtol=1e-4, atol=1e-5)

    def test_oversampling_filters_zero_variance_group(self):
        import numpy as np
        import torch

        episodes = _MiniDataProto(
            batch={"trial": torch.tensor([0, 1, 2, 3])},
            non_tensor_batch={"uid": np.array(["g_zero", "g_zero", "g_sig", "g_sig"], dtype=object)},
        )
        # g_zero: eps 0,1 both fail (1 turn each); g_sig: ep 2 fails (1 turn), ep 3 succeeds (2 turns)
        turns = _MiniDataProto(
            batch={
                "responses": torch.tensor([[1], [2], [3], [4], [5]]),
                "response_mask": torch.ones(5, 1, dtype=torch.long),
                "rm_scores": torch.tensor([[0.0], [0.0], [0.0], [1.0], [1.0]]),
            },
            non_tensor_batch={"roma_episode_index": np.array([0, 1, 2, 3, 3], dtype=object)},
        )
        metrics = {}
        batch = build_turn_batch(
            episodes,
            turns,
            self._make_config(filter_zero_var=True, target_groups=1, num_mini_batches=2),
            metrics,
            dp_size=1,
            _compute_grpo_fn=_mini_grpo,
            _pad_fn=_mini_pad,
        )
        self.assertEqual(metrics["roma/groups_total"], 2)
        self.assertEqual(metrics["roma/groups_with_signal"], 1)
        self.assertEqual(metrics["roma/groups_selected"], 1)
        self.assertEqual(metrics["roma/episode_count_all"], 4)
        self.assertEqual(metrics["roma/episode_count"], 2)
        self.assertEqual(metrics["roma/turn_count"], 3)
        self.assertEqual(metrics["roma/padded_turn_count"], 1)
        self.assertEqual(batch.batch["trial"][:3].tolist(), [2, 3, 3])


if __name__ == "__main__":
    unittest.main()

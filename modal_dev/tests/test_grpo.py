"""Unit tests for the on-policy GRPO + LoRA trainer (`modal_dev/rl/grpo.py`)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modal_dev.rl import grpo
from modal_dev.rl.types import EpisodeTrajectory, TurnRecord, TurnSamplingMeta
from ora.rl.rollout.sglang_protocol import Qwen35ProtocolLogitProcessor, Qwen35SglangProtocolCfg


def _make_protocol() -> Qwen35SglangProtocolCfg:
    # Small deterministic vocab matching Qwen35SglangProtocolCfg invariants:
    # vocab=24, text_vocab=12, think=1, stop=2, newline=3, image_pad=4, done=23
    # action_schedule: 3 slots of 3 tokens each: (12,13,14), (15,16,17), (18,19,20)
    return Qwen35SglangProtocolCfg(
        vocabulary_size=24,
        text_vocabulary_size=12,
        think_token_id=1,
        stop_token_id=2,
        done_token_id=23,
        action_schedule=((12, 13, 14), (15, 16, 17), (18, 19, 20)),
    )


def _make_sampling(**overrides: Any) -> TurnSamplingMeta:
    defaults = dict(
        route_temperature=0.6,
        route_top_k=-1,
        action_temperature=0.6,
        action_top_k=-1,
        text_temperature=0.2,
        text_top_k=-1,
        forced_route_token_id=None,
    )
    defaults.update(overrides)
    return TurnSamplingMeta(**defaults)


def _make_episode(
    *,
    task: str = "turn_mug_right_side_up",
    seed: int = 0,
    rollout_idx: int = 0,
    success: bool = False,
    reward: float | None = None,
    progress: float | None = None,
    hidden_size: int = 16,
    protocol: Qwen35SglangProtocolCfg | None = None,
) -> EpisodeTrajectory:
    proto = protocol or _make_protocol()
    image_token_id = 4
    newline_token_id = 3

    # Turn 0: opening forced reasoning turn (evicted=False), 2 image tokens + 3 text tokens
    in0 = [0, image_token_id, image_token_id, 5, 6]
    pos0 = np.broadcast_to(np.arange(len(in0), dtype=np.int64)[None, :], (3, len(in0))).copy()
    gen0 = [1, 7, 8, 2]  # <think> (forced), tok7, tok8, <|im_end|>
    suf0 = [newline_token_id]
    vf0 = torch.randn((2, hidden_size), dtype=torch.bfloat16)
    res0_after = len(in0) + len(gen0) + len(suf0)
    t0 = TurnRecord(
        turn_idx=0,
        kind="text",
        evicted=False,
        input_ids=in0,
        position_ids=pos0,
        generated_ids=gen0,
        forced_suffix_ids=suf0,
        old_logprobs=[0.0, -1.5, -1.4, -1.2],
        policy_token_mask=[False, True, True, True],
        visual_features=vf0,
        sampling=_make_sampling(forced_route_token_id=1),
        resident_before=0,
        resident_after=res0_after,
    )

    # Turn 1: action turn (evicted=True), 2 image tokens + 2 state tokens
    in1 = [0, image_token_id, image_token_id, 9]
    pos1 = np.broadcast_to(np.arange(res0_after, res0_after + len(in1), dtype=np.int64)[None, :], (3, len(in1))).copy()
    gen1 = [12, 16, 20]  # 3 action slots (route=12, slot1=16, slot2=20)
    suf1 = [2, newline_token_id]
    vf1 = torch.randn((2, hidden_size), dtype=torch.bfloat16)
    step_metrics = {"progress": progress} if progress is not None else {}
    t1 = TurnRecord(
        turn_idx=1,
        kind="action",
        evicted=True,
        input_ids=in1,
        position_ids=pos1,
        generated_ids=gen1,
        forced_suffix_ids=suf1,
        old_logprobs=[-1.1, -1.0, -0.9],
        policy_token_mask=[True, True, True],
        visual_features=vf1,
        sampling=_make_sampling(),
        resident_before=res0_after,
        resident_after=res0_after,
        step_metrics=step_metrics,
    )

    # Turn 2: second action turn (evicted=True), reuses evicted position cursor
    in2 = [0, image_token_id, 10]
    pos2 = np.broadcast_to(np.arange(res0_after, res0_after + len(in2), dtype=np.int64)[None, :], (3, len(in2))).copy()
    gen2 = [13, 15, 19]
    suf2 = [2, newline_token_id]
    vf2 = torch.randn((1, hidden_size), dtype=torch.bfloat16)
    t2 = TurnRecord(
        turn_idx=2,
        kind="action",
        evicted=True,
        input_ids=in2,
        position_ids=pos2,
        generated_ids=gen2,
        forced_suffix_ids=suf2,
        old_logprobs=[-1.0, -1.2, -1.1],
        policy_token_mask=[True, True, True],
        visual_features=vf2,
        sampling=_make_sampling(),
        resident_before=res0_after,
        resident_after=res0_after,
        step_metrics=step_metrics,
    )

    ep = EpisodeTrajectory(
        task=task,
        seed=seed,
        rollout_idx=rollout_idx,
        policy_seed=seed * 1000 + rollout_idx + 1,
        prompt="turn the mug right side up",
        success=success,
        reward=(1.0 if success else 0.0) if reward is None else float(reward),
        num_chunks=2,
        termination_reason="success" if success else "chunk_budget",
        image_token_id=image_token_id,
        hidden_size=hidden_size,
        checkpoint="/tmp/fake-ckpt",
        protocol_json=proto.model_dump_json(),
        turns=[t0, t1, t2],
        metrics={"success": success, **step_metrics},
    )
    ep.validate()
    return ep


# ---------------------------------------------------------------------------
# 1. Group advantage normalization (including zero-variance groups)
# ---------------------------------------------------------------------------
def test_group_advantage_normalization_and_zero_variance_skip():
    # Group (taskA, seed=0): mixed rewards -> active, zero mean, unit std
    # Group (taskA, seed=1): all-0 -> zero_var_groups += 1, adv == 0
    # Group (taskA, seed=2): all-1 -> zero_var_groups += 1, adv == 0
    eps = [
        _make_episode(seed=0, rollout_idx=0, success=True),
        _make_episode(seed=0, rollout_idx=1, success=False),
        _make_episode(seed=0, rollout_idx=2, success=True),
        _make_episode(seed=0, rollout_idx=3, success=False),
        _make_episode(seed=1, rollout_idx=0, success=False),
        _make_episode(seed=1, rollout_idx=1, success=False),
        _make_episode(seed=2, rollout_idx=0, success=True),
        _make_episode(seed=2, rollout_idx=1, success=True),
    ]
    advs, stats = grpo.compute_group_advantages(eps, reward_mode="binary")
    assert stats["num_groups"] == 3
    assert stats["active_groups"] == 1
    assert stats["zero_var_groups"] == 2
    assert math.isclose(stats["success_rate"], 0.5, rel_tol=1e-6)

    # Seed 0 group: [1, 0, 1, 0] -> mean=0.5, std=0.5 -> [+1, -1, +1, -1]
    assert math.isclose(sum(advs[:4]), 0.0, abs_tol=1e-6)
    assert advs[0] > 0.99 and advs[1] < -0.99
    assert math.isclose(advs[0], advs[2], rel_tol=1e-6)
    assert math.isclose(advs[1], advs[3], rel_tol=1e-6)

    # Seed 1 (all-0) and Seed 2 (all-1) -> all 0.0
    assert advs[4:] == [0.0, 0.0, 0.0, 0.0]


def test_shaped_reward_uses_progress_bonus():
    ep_low = _make_episode(seed=0, rollout_idx=0, success=False, progress=0.2)
    ep_high = _make_episode(seed=0, rollout_idx=1, success=False, progress=0.8)
    advs, stats = grpo.compute_group_advantages([ep_low, ep_high], reward_mode="shaped", progress_weight=0.1)
    assert stats["active_groups"] == 1
    assert stats["zero_var_groups"] == 0
    assert math.isclose(stats["rewards"][0], 0.02, rel_tol=1e-6)
    assert math.isclose(stats["rewards"][1], 0.08, rel_tol=1e-6)
    assert advs[1] > 0.0 and advs[0] < 0.0


# ---------------------------------------------------------------------------
# 2. Protocol-masked logprobs parity vs Qwen35ProtocolLogitProcessor
# ---------------------------------------------------------------------------
def test_protocol_masked_logprobs_match_full_vocab_processor():
    proto = _make_protocol()
    scorer = grpo.ProtocolLogprobScorer(proto)
    processor = Qwen35ProtocolLogitProcessor()
    ep = _make_episode(protocol=proto)

    torch.manual_seed(42)
    for turn in ep.turns:
        full_len = len(turn.full_input_ids())
        logits = torch.randn((1, full_len, proto.vocabulary_size), dtype=torch.float32)
        new_lp, old_lp, fallbacks = scorer.score_turn(logits, turn)
        assert fallbacks == 0
        expected_policy_count = sum(1 for m in turn.policy_token_mask if m)
        assert new_lp.shape == (expected_policy_count,)
        assert old_lp.shape == (expected_policy_count,)

        # Independently compute reference logprobs using Qwen35ProtocolLogitProcessor on full vocab.
        gen_start, _ = turn.generated_span()
        ref_list = []
        for j, (tok_id, is_policy) in enumerate(zip(turn.generated_ids, turn.policy_token_mask, strict=True)):
            if not is_policy:
                continue
            prefix = turn.generated_ids[:j]
            decision = proto.decision(prefix)
            row = logits[0, gen_start + j - 1].clone().unsqueeze(0)
            masked = processor(
                row,
                [{"one_model_protocol": proto.model_dump_json(), "__req__": SimpleNamespace(output_ids=prefix)}],
            )[0]
            if decision.kind == "route":
                temp = turn.sampling.route_temperature
            elif decision.kind == "text":
                temp = turn.sampling.text_temperature
            else:
                temp = turn.sampling.action_temperature
            expected_lp = torch.log_softmax(masked / temp, dim=-1)[tok_id]
            ref_list.append(expected_lp)

        torch.testing.assert_close(new_lp, torch.stack(ref_list), atol=1e-6, rtol=1e-6)


def test_score_masked_logprob_topk_and_fallback():
    logits = torch.tensor([0.1, 2.0, 5.0, 1.0, 9.0, 3.0], dtype=torch.float32)
    allowed = [0, 1, 2, 3]  # excludes index 4 (9.0) and 5 (3.0)
    # Within allowed, top-2 are idx 2 (5.0) and idx 1 (2.0).
    lp, fb = grpo.score_masked_logprob(logits, allowed, target_token_id=2, temperature=0.5, top_k=2)
    assert fb is False
    expected = torch.log_softmax(torch.tensor([2.0, 5.0]) / 0.5, dim=-1)[1]
    torch.testing.assert_close(lp, expected, atol=1e-6, rtol=1e-6)

    # Target outside top-2 falls back cleanly to full allowed support (finite, no NaN).
    lp_fb, fb2 = grpo.score_masked_logprob(logits, allowed, target_token_id=0, temperature=0.5, top_k=2)
    assert fb2 is True
    assert torch.isfinite(lp_fb)


# ---------------------------------------------------------------------------
# 3. Clipped GRPO loss & Schulman k3 KL estimator
# ---------------------------------------------------------------------------
def test_clipped_grpo_loss_and_k3_kl_estimator():
    old_lp = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)
    ref_lp = torch.tensor([-1.0, -1.2, -0.8], dtype=torch.float32)
    # Ratios: exp(0)=1.0, exp(0.5)~1.6487 (>1.2 clipped for A>0), exp(-0.5)~0.6065 (<0.8 clipped for A<0)
    new_lp = torch.tensor([-1.0, -0.5, -1.5], dtype=torch.float32, requires_grad=True)

    loss_pos, diag_pos = grpo.compute_grpo_token_loss(
        new_lp, old_lp, ref_lp, advantage=2.0, clip_eps=0.2, kl_beta=0.05
    )
    assert loss_pos.shape == (3,)
    # Token 1 has ratio ~1.6487 > 1.2 with A=+2 -> clipped to 1.2 * 2 = 2.4
    assert diag_pos["clip_count"] == 1.0
    # Schulman k3 KL is strictly >= 0 for every token, and == 0 when ref == new (token 0)
    ref_diff = ref_lp - new_lp.detach()
    expected_kl = torch.exp(ref_diff) - ref_diff - 1.0
    assert math.isclose(expected_kl[0].item(), 0.0, abs_tol=1e-7)
    assert bool((expected_kl >= -1e-7).all())
    assert math.isclose(diag_pos["kl_sum"], expected_kl.sum().item(), rel_tol=1e-6)

    # Verify gradient flows only to new_lp
    loss_pos.sum().backward()
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()

    # Negative advantage clips ratio < 1 - clip_eps (token 2)
    new_lp2 = new_lp.detach().clone().requires_grad_(True)
    _, diag_neg = grpo.compute_grpo_token_loss(
        new_lp2, old_lp, ref_lp, advantage=-2.0, clip_eps=0.2, kl_beta=0.05
    )
    assert diag_neg["clip_count"] == 1.0


# ---------------------------------------------------------------------------
# 4. Hybrid Qwen3.5 Cache Eviction & Detach
# ---------------------------------------------------------------------------
class _FakeHybridCache:
    """Mimics HF `Qwen3_5DynamicCache` with full-attn KV + GDN conv/recurrent states."""

    def __init__(self, key_cache, value_cache, conv_states, recurrent_states):
        self.key_cache = key_cache
        self.value_cache = value_cache
        self.conv_states = conv_states
        self.recurrent_states = recurrent_states

    def get_seq_length(self) -> int:
        for k in self.key_cache:
            if k is not None and k.numel() > 0:
                return int(k.shape[-2])
        return 0


def test_evict_attention_kv_preserves_gdn_states_and_detach():
    k = torch.randn(1, 2, 15, 8, requires_grad=True)
    v = torch.randn(1, 2, 15, 8, requires_grad=True)
    conv = torch.randn(1, 16, 4, requires_grad=True)
    rec = torch.randn(1, 2, 8, 8, requires_grad=True)
    cache = _FakeHybridCache([None, k], [None, v], [conv, None], [rec, None])

    assert grpo.cache_seq_length(cache) == 15
    grpo.evict_attention_kv(cache, keep_tokens=10)
    assert grpo.cache_seq_length(cache) == 10
    assert cache.key_cache[1].shape == (1, 2, 10, 8)
    assert cache.value_cache[1].shape == (1, 2, 10, 8)
    # GDN recurrent/conv states must remain completely untouched by attention eviction.
    torch.testing.assert_close(cache.conv_states[0], conv)
    torch.testing.assert_close(cache.recurrent_states[0], rec)

    grpo.detach_cache(cache)
    assert cache.key_cache[1].requires_grad is False
    assert cache.value_cache[1].requires_grad is False
    assert cache.conv_states[0].requires_grad is False
    assert cache.recurrent_states[0].requires_grad is False


# ---------------------------------------------------------------------------
# 5. Tiny CPU Hybrid Model + PEFT LoRA disable_adapter() + grpo_update_batch
# ---------------------------------------------------------------------------
class _TinyHybridCausalLM(nn.Module):
    """Minimal CPU model mimicking Qwen3.5's hybrid KV + GDN cache, MRoPE, and visual subtree."""

    def __init__(self, vocab_size: int = 24, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3_5",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            use_cache=True,
            get=lambda k, d=None: getattr(self.config, k, d),
        )
        # Dummy visual tower to verify discover_lora_target_modules excludes it.
        self.visual = nn.Module()
        self.visual.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        # Hybrid language projections (attention + GDN + MLP)
        self.layer0 = nn.Module()
        self.layer0.in_proj_qkv = nn.Linear(hidden_size, hidden_size, bias=False)
        self.layer0.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.layer0.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.layer0.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.layer0.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return kwargs

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ):
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        assert position_ids is not None and position_ids.shape == (3, x.shape[0], x.shape[1])

        # Simple causal recurrence + attention cache update
        h_gdn = torch.tanh(self.layer0.in_proj_qkv(x))
        prev_rec = (
            past_key_values.recurrent_states[0]
            if past_key_values is not None and past_key_values.recurrent_states[0] is not None
            else torch.zeros((x.shape[0], 1, x.shape[-1]), dtype=x.dtype, device=x.device)
        )
        new_rec = 0.5 * prev_rec + 0.5 * h_gdn.mean(dim=1, keepdim=True)
        h = self.layer0.out_proj(h_gdn + prev_rec)

        q = self.layer0.q_proj(h)
        k_cur = q.unsqueeze(1)  # [B, 1, L, H]
        v_cur = h.unsqueeze(1)
        if past_key_values is not None and past_key_values.key_cache[0] is not None:
            k_all = torch.cat([past_key_values.key_cache[0], k_cur], dim=-2)
            v_all = torch.cat([past_key_values.value_cache[0], v_cur], dim=-2)
        else:
            k_all, v_all = k_cur, v_cur

        # Scaled dot-product attention over kept KV prefix + current turn
        scores = torch.matmul(q.unsqueeze(1), k_all.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        attn_w = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_w, v_all).squeeze(1)  # [B, L, H]
        out_h = self.layer0.o_proj(h + 0.1 * ctx) + 0.1 * torch.nn.functional.silu(self.layer0.gate_proj(h))
        logits = self.lm_head(out_h)

        next_cache = _FakeHybridCache([k_all], [v_all], [prev_rec], [new_rec]) if use_cache else None
        return SimpleNamespace(logits=logits, past_key_values=next_cache)


def test_discover_lora_targets_excludes_visual_tower():
    model = _TinyHybridCausalLM()
    pattern = grpo.discover_lora_target_modules(model)
    assert isinstance(pattern, str)
    import re

    assert re.match(pattern, "layer0.q_proj")
    assert re.match(pattern, "layer0.in_proj_qkv")
    assert re.match(pattern, "layer0.out_proj")
    assert re.match(pattern, "layer0.gate_proj")
    assert not re.match(pattern, "visual.q_proj")
    assert not re.match(pattern, "lm_head")


def test_visual_feature_injection_replaces_image_pad_tokens():
    model = _TinyHybridCausalLM(vocab_size=24, hidden_size=16)
    ep = _make_episode(hidden_size=16)
    turn = ep.turns[0]
    embeds, full_ids = grpo.build_turn_inputs_embeds(
        model, turn, image_token_id=ep.image_token_id, device=torch.device("cpu")
    )
    img_mask = full_ids[0] == ep.image_token_id
    assert int(img_mask.sum()) == 2
    torch.testing.assert_close(embeds[0, img_mask], turn.visual_features.to(embeds.dtype))


def test_disable_adapter_ref_logprobs_and_grpo_update_pure_torch():
    """End-to-end GRPO + LoRA disable_adapter() test without requiring external `peft`."""
    import contextlib

    torch.manual_seed(11)
    base = _TinyHybridCausalLM(vocab_size=24, hidden_size=16)
    for p in base.parameters():
        p.requires_grad_(False)

    class _MockLoRAWrapper(nn.Module):
        """Lightweight LoRA adapter implementing PEFT's `disable_adapter()` contract."""

        def __init__(self, inner: _TinyHybridCausalLM, rank: int = 4) -> None:
            super().__init__()
            self.base = inner
            self.config = inner.config
            self.adapter_enabled = True
            self.lora_a = nn.Parameter(torch.randn(16, rank) * 0.05)
            self.lora_b = nn.Parameter(torch.zeros(rank, 16))
            self._orig_q_forward = inner.layer0.q_proj.forward

            def _wrapped_q(x):
                out = self._orig_q_forward(x)
                if self.adapter_enabled:
                    out = out + (x @ self.lora_a) @ self.lora_b
                return out

            inner.layer0.q_proj.forward = _wrapped_q

        def get_base_model(self):
            return self.base

        def get_input_embeddings(self):
            return self.base.get_input_embeddings()

        @contextlib.contextmanager
        def disable_adapter(self):
            prev = self.adapter_enabled
            self.adapter_enabled = False
            try:
                yield
            finally:
                self.adapter_enabled = prev

        def forward(self, *args, **kwargs):
            return self.base(*args, **kwargs)

    proto = _make_protocol()
    scorer = grpo.ProtocolLogprobScorer(proto)
    wrapped = _MockLoRAWrapper(base)

    ep_win = _make_episode(seed=0, rollout_idx=0, success=True, hidden_size=16, protocol=proto)
    ep_lose = _make_episode(seed=0, rollout_idx=1, success=False, hidden_size=16, protocol=proto)

    # Capture reference logprobs before any update
    ref_before = grpo.collect_episode_ref_logprobs(wrapped, ep_win, scorer)

    for window_turns in (1, 2):
        cfg = grpo.GRPOConfig(
            learning_rate=5e-2,
            kl_beta=0.04,
            clip_eps=0.2,
            ppo_epochs=1,
            window_turns=window_turns,
            reward_mode="binary",
        )
        init_a = wrapped.lora_a.detach().clone()
        init_b = wrapped.lora_b.detach().clone()
        opt = torch.optim.AdamW([wrapped.lora_a, wrapped.lora_b], lr=cfg.learning_rate)
        metrics = grpo.grpo_update_batch(wrapped, opt, [ep_win, ep_lose], cfg)
        assert metrics["skipped_update"] is False
        assert metrics["active_episodes"] == 2
        assert metrics["active_tokens"] == ep_win.num_policy_tokens + ep_lose.num_policy_tokens
        assert metrics["grad_norm"] > 0.0
        assert metrics["kl"] >= 0.0
        assert not torch.allclose(wrapped.lora_b.detach(), init_b) or not torch.allclose(
            wrapped.lora_a.detach(), init_a
        )

    # Even after LoRA updates, disable_adapter() reproduces exact original base reference logprobs!
    ref_after = grpo.collect_episode_ref_logprobs(wrapped, ep_win, scorer)
    for before_t, after_t in zip(ref_before, ref_after, strict=True):
        torch.testing.assert_close(before_t, after_t, atol=1e-6, rtol=1e-6)

    # Zero-variance batch skips update cleanly without mutating LoRA weights.
    post_a = wrapped.lora_a.detach().clone()
    post_b = wrapped.lora_b.detach().clone()
    skip_metrics = grpo.grpo_update_batch(
        wrapped,
        torch.optim.AdamW([wrapped.lora_a, wrapped.lora_b], lr=1e-2),
        [
            _make_episode(seed=9, rollout_idx=0, success=False, hidden_size=16, protocol=proto),
            _make_episode(seed=9, rollout_idx=1, success=False, hidden_size=16, protocol=proto),
        ],
        grpo.GRPOConfig(reward_mode="binary"),
    )
    assert skip_metrics["skipped_update"] is True
    assert skip_metrics["zero_var_groups"] == 1
    torch.testing.assert_close(wrapped.lora_a.detach(), post_a)
    torch.testing.assert_close(wrapped.lora_b.detach(), post_b)


def test_train_rollout_cli_contract_alignment(tmp_path: Path, monkeypatch):
    """Verify every flag built by `train.py` (single & multi-task) parses cleanly with `rollout.py`."""
    import importlib
    from types import ModuleType

    for dep in ("msgpack", "websockets", "PIL", "PIL.Image"):
        if dep not in sys.modules:
            try:
                importlib.import_module(dep)
            except ImportError:
                monkeypatch.setitem(sys.modules, dep, ModuleType(dep))

    from modal_dev.rl import rollout, train

    # 1. Single-task alias
    cmd = train._build_rollout_cmd(
        sglang_python="/opt/ora-build/envs/sglang/.venv/bin/python",
        checkpoint=tmp_path / "ckpt",
        tasks=["turn_mug_right_side_up"],
        seeds="0,1",
        group_size=4,
        num_stations=2,
        max_chunks=120,
        out_dir=tmp_path / "out",
        action_temperature=0.6,
        action_top_k=-1,
        text_temperature=0.2,
        text_top_k=-1,
        route_temperature=0.6,
        route_top_k=-1,
        max_context_tokens=16384,
        max_text_tokens=512,
        mem_fraction=0.72,
        force_opening_reasoning=True,
        stop_on_success=True,
        seed_offset=10_000_000,
    )
    assert cmd[:3] == ["/opt/ora-build/envs/sglang/.venv/bin/python", "-m", "modal_dev.rl.rollout"]
    parsed = rollout.build_arg_parser().parse_args(cmd[3:])
    assert parsed.task == "turn_mug_right_side_up"
    assert parsed.seeds == "0,1"
    assert parsed.group_size == 4
    assert parsed.stop_on_success is True
    assert parsed.force_opening_reasoning is True
    assert parsed.seed_offset == 10_000_000

    # 2. Multi-task --tasks comma-separated list
    multi_tasks = [
        "load_plates_into_dish_rack",
        "inhand_transfer_item_to_other_side",
        "hang_mug_on_mug_rack",
    ]
    assert train.resolve_tasks(",".join(multi_tasks), "ignored_alias") == multi_tasks
    assert train.resolve_tasks("", "single_task_alias") == ["single_task_alias"]

    cmd_multi = train._build_rollout_cmd(
        sglang_python="/opt/ora-build/envs/sglang/.venv/bin/python",
        checkpoint=tmp_path / "ckpt",
        tasks=multi_tasks,
        seeds="0,1",
        group_size=4,
        num_stations=4,
        max_chunks=250,
        out_dir=tmp_path / "out_multi",
        action_temperature=0.6,
        action_top_k=-1,
        text_temperature=0.2,
        text_top_k=-1,
        route_temperature=0.6,
        route_top_k=-1,
        max_context_tokens=16384,
        max_text_tokens=512,
        mem_fraction=0.72,
        force_opening_reasoning=True,
        stop_on_success=True,
        seed_offset=20_000_000,
    )
    parsed_multi = rollout.build_arg_parser().parse_args(cmd_multi[3:])
    assert parsed_multi.tasks == ",".join(multi_tasks)
    assert parsed_multi.seed_offset == 20_000_000


def test_multitask_group_advantages_and_per_task_metrics():
    """Verify multi-task episodes sharing seed=0 normalize independently per (task, seed) & report per_task."""
    eps = [
        # Task A, seed=0: mixed (50% success -> active group)
        _make_episode(task="load_plates_into_dish_rack", seed=0, rollout_idx=0, success=True),
        _make_episode(task="load_plates_into_dish_rack", seed=0, rollout_idx=1, success=False),
        # Task B, seed=0: all-0 (0% success -> zero-variance group; MUST NOT mix with Task A seed=0!)
        _make_episode(task="hang_mug_on_mug_rack", seed=0, rollout_idx=0, success=False),
        _make_episode(task="hang_mug_on_mug_rack", seed=0, rollout_idx=1, success=False),
        # Task C, seed=0: mixed (1 win, 3 losses -> active group)
        _make_episode(task="inhand_transfer_item_to_other_side", seed=0, rollout_idx=0, success=True),
        _make_episode(task="inhand_transfer_item_to_other_side", seed=0, rollout_idx=1, success=False),
        _make_episode(task="inhand_transfer_item_to_other_side", seed=0, rollout_idx=2, success=False),
        _make_episode(task="inhand_transfer_item_to_other_side", seed=0, rollout_idx=3, success=False),
    ]
    advs, stats = grpo.compute_group_advantages(eps, reward_mode="binary")
    assert stats["num_groups"] == 3
    assert stats["active_groups"] == 2
    assert stats["zero_var_groups"] == 1
    # Task A advantages: [+1, -1]
    assert advs[0] > 0.99 and advs[1] < -0.99
    # Task B (all-0) advantages: [0, 0]
    assert advs[2] == 0.0 and advs[3] == 0.0
    # Task C advantages sum to 0 with winner positive and losers negative
    assert math.isclose(sum(advs[4:]), 0.0, abs_tol=1e-6)
    assert advs[4] > 0.0 and all(a < 0.0 for a in advs[5:])

    per_task = stats["per_task"]
    assert set(per_task.keys()) == {
        "load_plates_into_dish_rack",
        "hang_mug_on_mug_rack",
        "inhand_transfer_item_to_other_side",
    }
    assert per_task["load_plates_into_dish_rack"]["success_rate"] == 0.5
    assert per_task["load_plates_into_dish_rack"]["episodes"] == 2
    assert per_task["hang_mug_on_mug_rack"]["success_rate"] == 0.0
    assert per_task["hang_mug_on_mug_rack"]["zero_var_groups"] == 1
    assert per_task["inhand_transfer_item_to_other_side"]["success_rate"] == 0.25
    assert per_task["inhand_transfer_item_to_other_side"]["episodes"] == 4


def test_inplace_recurrent_state_copy_with_window_turns_4():
    """Regression test for HF Qwen3_5GatedDeltaNet in-place `.copy_()` on `recurrent_states`/`conv_states`."""
    torch.manual_seed(17)
    proto = _make_protocol()
    hidden_size = 16
    image_token_id = 4
    newline_token_id = 3

    class _InplaceGdnHybridLM(nn.Module):
        """Updates cache.recurrent_states[0] and conv_states[0] in-place via `.copy_()` every turn."""

        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="qwen3_5",
                vocab_size=24,
                hidden_size=hidden_size,
                use_cache=True,
                get=lambda k, d=None: getattr(self.config, k, d),
            )
            self.embed_tokens = nn.Embedding(24, hidden_size)
            self.in_proj_qkv = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.lm_head = nn.Linear(hidden_size, 24, bias=False)

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed_tokens

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            cache_position: torch.Tensor | None = None,
            use_cache: bool = True,
            **kwargs: Any,
        ):
            h_in = torch.tanh(self.in_proj_qkv(inputs_embeds))
            if past_key_values is None:
                conv = h_in.mean(dim=1, keepdim=True)
                rec = h_in.mean(dim=1, keepdim=True)
                k = h_in.unsqueeze(1)
                v = h_in.unsqueeze(1)
                cache = _FakeHybridCache([k], [v], [conv], [rec])
                h = self.out_proj(h_in + rec + conv)
            else:
                prev_conv = past_key_values.conv_states[0]
                prev_rec = past_key_values.recurrent_states[0]
                new_conv = 0.6 * prev_conv + 0.4 * h_in.mean(dim=1, keepdim=True)
                new_rec = 0.7 * prev_rec + 0.3 * h_in.mean(dim=1, keepdim=True)
                # Mirror HF Qwen3_5GatedDeltaNet: mutate cache state buffers in-place via copy_()
                # and multiply against recurrent state (saving the state tensor for backward!).
                past_key_values.conv_states[0].copy_(new_conv)
                past_key_values.recurrent_states[0].copy_(new_rec)
                k_all = torch.cat([past_key_values.key_cache[0], h_in.unsqueeze(1)], dim=-2)
                v_all = torch.cat([past_key_values.value_cache[0], h_in.unsqueeze(1)], dim=-2)
                past_key_values.key_cache[0] = k_all
                past_key_values.value_cache[0] = v_all
                cache = past_key_values
                h = self.out_proj(h_in * past_key_values.recurrent_states[0] + h_in * past_key_values.conv_states[0])
            logits = self.lm_head(h)
            return SimpleNamespace(logits=logits, past_key_values=cache if use_cache else None)

    def _make_5turn_episode(rollout_idx: int, success: bool) -> EpisodeTrajectory:
        ep = _make_episode(seed=0, rollout_idx=rollout_idx, success=success, hidden_size=hidden_size, protocol=proto)
        res = ep.turns[0].resident_after
        # Append 2 more evicted action turns so episode has 5 turns (> window_turns=4).
        for extra_idx in (3, 4):
            inp = [0, image_token_id, 10]
            pos = np.broadcast_to(np.arange(res, res + len(inp), dtype=np.int64)[None, :], (3, len(inp))).copy()
            ep.turns.append(
                TurnRecord(
                    turn_idx=extra_idx,
                    kind="action",
                    evicted=True,
                    input_ids=inp,
                    position_ids=pos,
                    generated_ids=[12, 16, 18],
                    forced_suffix_ids=[2, newline_token_id],
                    old_logprobs=[-1.0, -1.1, -1.2],
                    policy_token_mask=[True, True, True],
                    visual_features=torch.randn((1, hidden_size), dtype=torch.bfloat16),
                    sampling=_make_sampling(),
                    resident_before=res,
                    resident_after=res,
                )
            )
        ep.num_chunks = 4
        ep.validate()
        return ep

    model = _InplaceGdnHybridLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    cfg = grpo.GRPOConfig(
        learning_rate=1e-2,
        kl_beta=0.04,
        clip_eps=0.2,
        ppo_epochs=1,
        window_turns=4,
        reward_mode="binary",
    )
    ep_win = _make_5turn_episode(0, True)
    ep_lose = _make_5turn_episode(1, False)

    # Must complete window_turns=4 backward with ZERO in-place version mismatch error!
    metrics = grpo.grpo_update_batch(model, opt, [ep_win, ep_lose], cfg)
    assert metrics["skipped_update"] is False
    assert metrics["grad_norm"] > 0.0
    assert math.isfinite(metrics["policy_loss"])
    assert math.isfinite(metrics["kl"])


def test_expand_seeds_spec_ranges(monkeypatch):
    """Verify modal_dev/app.py expands range syntax ('0-4') into comma-separated ints."""
    import ast

    app_src = (Path(_REPO_ROOT) / "modal_dev" / "app.py").read_text()
    tree = ast.parse(app_src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_expand_seeds_spec"
    )
    ns: dict[str, Any] = {}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "modal_dev/app.py", "exec"), ns)
    expand = ns["_expand_seeds_spec"]

    assert expand(None) is None
    assert expand("") is None
    assert expand("0") == "0"
    assert expand("0-4") == "0,1,2,3,4"
    assert expand("0-2,7,9-10") == "0,1,2,7,9,10"
    with pytest.raises(ValueError):
        expand("5-2")


def test_hf519_dynamic_cache_layers_same_turn_inplace_copy_and_eviction():
    """Mimics HF transformers==5.19.0 `DynamicCache` (`cache.layers`) where `Qwen3_5GatedDeltaNet.forward`
    saves `initial_state = cache.layers[0].recurrent_states[0]` in autograd and 2 lines later mutates it
    in-place via `cache.update_recurrent_state(last_recurrent_state, 0)` within the SAME turn!
    """
    torch.manual_seed(23)
    proto = _make_protocol()
    hidden_size = 16

    class _FakeLinearCacheLayer:
        """Mimics HF 5.19 `LinearAttentionCacheLayerMixin` inside `cache.layers[0]` (`dict[int, Tensor | None]`)."""

        is_croppable = False

        def __init__(self) -> None:
            self.conv_states: dict[int, torch.Tensor | None] = {0: None}
            self.recurrent_states: dict[int, torch.Tensor | None] = {0: None}
            self.has_previous_state = False

        def get_seq_length(self) -> int:
            return 0

        def update_conv_state(self, new_conv: torch.Tensor, state_idx: int = 0) -> torch.Tensor:
            if self.conv_states[state_idx] is None:
                self.conv_states[state_idx] = new_conv.clone()
            else:
                self.conv_states[state_idx].copy_(new_conv)
            return self.conv_states[state_idx]

        def update_recurrent_state(self, new_state: torch.Tensor, state_idx: int = 0) -> torch.Tensor:
            if self.recurrent_states[state_idx] is None:
                self.recurrent_states[state_idx] = new_state.clone()
            else:
                self.recurrent_states[state_idx].copy_(new_state)
            self.has_previous_state = True
            return self.recurrent_states[state_idx]

    class _FakeAttentionCacheLayer:
        """Mimics HF 5.19 `DynamicLayer` inside `cache.layers[1]`."""

        is_croppable = True

        def __init__(self) -> None:
            self.keys: torch.Tensor | None = None
            self.values: torch.Tensor | None = None

        def get_seq_length(self) -> int:
            return 0 if self.keys is None else int(self.keys.shape[-2])

        def crop(self, max_length: int) -> None:
            if self.keys is not None and self.keys.shape[-2] > max_length:
                self.keys = self.keys[:, :, :max_length, :].contiguous()
                self.values = self.values[:, :, :max_length, :].contiguous()

        def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if self.keys is None:
                self.keys, self.values = k, v
            else:
                self.keys = torch.cat([self.keys, k], dim=-2)
                self.values = torch.cat([self.values, v], dim=-2)
            return self.keys, self.values

    class _FakeHF519DynamicCache:
        """Mimics HF 5.19 `DynamicCache` with layer 0 = linear GDN, layer 1 = full attention."""

        def __init__(self) -> None:
            self.layers: list[Any] = [_FakeLinearCacheLayer(), _FakeAttentionCacheLayer()]

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.layers[layer_idx].get_seq_length()

        def update_conv_state(self, new_conv: torch.Tensor, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
            return self.layers[layer_idx].update_conv_state(new_conv, state_idx=state_idx)

        def update_recurrent_state(self, new_state: torch.Tensor, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
            return self.layers[layer_idx].update_recurrent_state(new_state, state_idx=state_idx)

    class _SameTurnInplaceGDNModel(nn.Module):
        """Exact mirror of HF 5.19 Qwen3_5GatedDeltaNet: uses `initial_state` in a mul op
        (saving it in autograd `ctx.saved_tensors`), then immediately calls
        `cache.update_recurrent_state(last_recurrent_state, 0)` IN THE SAME FORWARD PASS!
        """

        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="qwen3_5",
                vocab_size=24,
                hidden_size=hidden_size,
                use_cache=True,
                get=lambda k, d=None: getattr(self.config, k, d),
            )
            self.embed_tokens = nn.Embedding(24, hidden_size)
            self.in_proj_qkv = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.lm_head = nn.Linear(hidden_size, 24, bias=False)
            self.observed_kv_lengths: list[int] = []

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed_tokens

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            cache_position: torch.Tensor | None = None,
            use_cache: bool = True,
            **kwargs: Any,
        ):
            cache = past_key_values if past_key_values is not None else _FakeHF519DynamicCache()
            # Layer 0: GDN linear attention reading initial_state, multiplying against it (saves
            # initial_state in MulBackward0!), then mutating cache in-place via update_recurrent_state!
            h_in = torch.tanh(self.in_proj_qkv(inputs_embeds))
            init_conv = cache.layers[0].conv_states[0]
            init_rec = cache.layers[0].recurrent_states[0]
            if init_conv is None:
                conv_out = h_in
                last_conv = h_in.mean(dim=1, keepdim=True)
            else:
                conv_out = h_in * init_conv  # saves init_conv in autograd!
                last_conv = 0.5 * init_conv + 0.5 * h_in.mean(dim=1, keepdim=True)
            cache.update_conv_state(last_conv, 0)  # in-place .copy_() unless patched!

            if init_rec is None:
                core_out = conv_out
                last_rec = conv_out.mean(dim=1, keepdim=True)
            else:
                core_out = conv_out * init_rec  # saves init_rec in autograd!
                last_rec = 0.7 * init_rec + 0.3 * conv_out.mean(dim=1, keepdim=True)
            cache.update_recurrent_state(last_rec, 0)  # in-place .copy_() unless patched!

            h_gdn = self.out_proj(core_out)
            # Layer 1: full attention layer updating cache.layers[1] KV
            q = self.q_proj(h_gdn)
            k_all, v_all = cache.layers[1].update(q.unsqueeze(1), h_gdn.unsqueeze(1))
            self.observed_kv_lengths.append(int(k_all.shape[-2]))
            attn_scores = torch.matmul(q.unsqueeze(1), k_all.transpose(-1, -2)) / math.sqrt(hidden_size)
            ctx = torch.matmul(torch.softmax(attn_scores, dim=-1), v_all).squeeze(1)
            logits = self.lm_head(h_gdn + 0.1 * ctx)
            return SimpleNamespace(logits=logits, past_key_values=cache if use_cache else None)

    ep_win = _make_episode(seed=0, rollout_idx=0, success=True, hidden_size=hidden_size, protocol=proto)
    ep_lose = _make_episode(seed=0, rollout_idx=1, success=False, hidden_size=hidden_size, protocol=proto)

    # 1. Verify BOTH window_turns=1 and window_turns=3 pass with patch_cache_out_of_place!
    for w_turns in (1, 3):
        model = _SameTurnInplaceGDNModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        cfg = grpo.GRPOConfig(learning_rate=1e-2, kl_beta=0.04, window_turns=w_turns, reward_mode="binary")
        metrics = grpo.grpo_update_batch(model, opt, [ep_win, ep_lose], cfg)
        assert metrics["skipped_update"] is False
        assert metrics["grad_norm"] > 0.0
        assert math.isfinite(metrics["policy_loss"])
        assert math.isfinite(metrics["kl"])

        # Verify attention KV eviction actually cropped cache.layers[1] back to resident_before
        # after Turn 1 (evicted=True) so Turn 2 saw resident_after(Turn 0) + len(Turn 2), NOT Turn 1!
        res0 = ep_win.turns[0].resident_after
        len1 = len(ep_win.turns[1].full_input_ids())
        len2 = len(ep_win.turns[2].full_input_ids())
        # Last 3 turns of the final episode in training pass:
        assert model.observed_kv_lengths[-3:] == [res0, res0 + len1, res0 + len2]

    # 2. Prove the test genuinely reproduces the HF 5.19 same-turn in-place bug if patching is disabled!
    orig_patch = grpo.patch_cache_out_of_place
    grpo.patch_cache_out_of_place = lambda c: c
    try:
        model_unpatched = _SameTurnInplaceGDNModel()
        opt_u = torch.optim.AdamW(model_unpatched.parameters(), lr=1e-2)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            grpo.grpo_update_batch(
                model_unpatched,
                opt_u,
                [ep_win, ep_lose],
                grpo.GRPOConfig(learning_rate=1e-2, window_turns=1, reward_mode="binary"),
            )
    finally:
        grpo.patch_cache_out_of_place = orig_patch


def test_lora_disable_adapter_ref_logprobs_and_grpo_update():
    pytest.importorskip("peft")
    torch.manual_seed(7)
    base = _TinyHybridCausalLM(vocab_size=24, hidden_size=16)
    proto = _make_protocol()
    scorer = grpo.ProtocolLogprobScorer(proto)

    cfg = grpo.GRPOConfig(
        learning_rate=1e-2,
        kl_beta=0.04,
        clip_eps=0.2,
        ppo_epochs=1,
        window_turns=1,
        reward_mode="binary",
        lora_r=4,
        lora_alpha=8,
    )
    peft_model = grpo.wrap_model_with_lora(base, cfg)

    # Confirm visual.q_proj was NOT wrapped with LoRA!
    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable_names
    assert all("visual" not in n for n in trainable_names)
    assert any("in_proj_qkv" in n for n in trainable_names)

    ep_win = _make_episode(seed=0, rollout_idx=0, success=True, hidden_size=16, protocol=proto)
    ep_lose = _make_episode(seed=0, rollout_idx=1, success=False, hidden_size=16, protocol=proto)

    # Capture base reference logprobs BEFORE any update
    ref_before = grpo.collect_episode_ref_logprobs(peft_model, ep_win, scorer)

    # Record initial trainable LoRA weights
    init_lora = {n: p.detach().clone() for n, p in peft_model.named_parameters() if p.requires_grad}

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=cfg.learning_rate)
    metrics = grpo.grpo_update_batch(peft_model, opt, [ep_win, ep_lose], cfg)

    assert metrics["skipped_update"] is False
    assert metrics["active_episodes"] == 2
    assert metrics["active_tokens"] == ep_win.num_policy_tokens + ep_lose.num_policy_tokens
    assert metrics["grad_norm"] > 0.0
    assert metrics["kl"] >= 0.0

    # Verify LoRA weights updated
    changed = any(
        not torch.allclose(p.detach(), init_lora[n])
        for n, p in peft_model.named_parameters()
        if p.requires_grad
    )
    assert changed is True

    # Verify disable_adapter() STILL reproduces exact base-model reference logprobs after update!
    ref_after = grpo.collect_episode_ref_logprobs(peft_model, ep_win, scorer)
    for before_t, after_t in zip(ref_before, ref_after, strict=True):
        torch.testing.assert_close(before_t, after_t, atol=1e-6, rtol=1e-6)

    # Zero-variance batch skips update cleanly without mutating weights.
    post_lora = {n: p.detach().clone() for n, p in peft_model.named_parameters() if p.requires_grad}
    skip_metrics = grpo.grpo_update_batch(
        peft_model,
        opt,
        [
            _make_episode(seed=5, rollout_idx=0, success=False, hidden_size=16, protocol=proto),
            _make_episode(seed=5, rollout_idx=1, success=False, hidden_size=16, protocol=proto),
        ],
        cfg,
    )
    assert skip_metrics["skipped_update"] is True
    assert skip_metrics["zero_var_groups"] == 1
    for n, p in peft_model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.detach(), post_lora[n])


# ---------------------------------------------------------------------------
# 6. Sidecar-preserving BF16 merge helper
# ---------------------------------------------------------------------------
def test_merge_and_export_preserves_sidecars_and_ora_config_keys(tmp_path: Path):
    base_dir = tmp_path / "base_policy"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "hidden_size": 16,
                "ora_precision": "bf16",
                "ora_native_config": {"action_horizon": 30},
                "one_model_action_config": {"schema_version": 6},
            }
        )
    )
    for fname, content in (
        ("ora_config.json", '{"arch_source": "Qwen/Qwen3.5-9B"}'),
        ("action_config.json", '{"schema_version": 6}'),
        ("action_tokenizer.pt", "FAKE_FSQ_WEIGHTS"),
        ("norm_stats.json", '{"xdof": {}}'),
        ("tokenizer.json", '{"version": "1.0"}'),
        ("chat_template.jinja", "{{ messages }}"),
    ):
        (base_dir / fname).write_text(content)
    # Base weight file that MUST NOT overwrite newly saved merged weights.
    (base_dir / "model-00001-of-00001.safetensors").write_bytes(b"OLD_BASE_WEIGHTS")

    class _FakePeftModel:
        def merge_and_unload(self):
            class _Merged:
                def save_pretrained(self, dst: Path, safe_serialization: bool = True):
                    assert safe_serialization is True
                    # Simulate HF save_pretrained dropping custom top-level Ora keys!
                    (Path(dst) / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "hidden_size": 16}))
                    (Path(dst) / "model.safetensors").write_bytes(b"NEW_MERGED_WEIGHTS")

            return _Merged()

    out_dir = tmp_path / "merged_ckpt"
    grpo.merge_and_export_bf16(_FakePeftModel(), base_dir, out_dir, use_symlinks=False)

    assert (out_dir / "model.safetensors").read_bytes() == b"NEW_MERGED_WEIGHTS"
    assert not (out_dir / "model-00001-of-00001.safetensors").exists()
    for fname in (
        "ora_config.json",
        "action_config.json",
        "action_tokenizer.pt",
        "norm_stats.json",
        "tokenizer.json",
        "chat_template.jinja",
    ):
        p = out_dir / fname
        assert p.is_file() and not p.is_symlink()

    merged_cfg = json.loads((out_dir / "config.json").read_text())
    assert merged_cfg["ora_precision"] == "bf16"
    assert merged_cfg["ora_native_config"] == {"action_horizon": 30}
    assert merged_cfg["one_model_action_config"] == {"schema_version": 6}


# ---------------------------------------------------------------------------
# 7. Progress bonus, official SIM eval decode flags, & StopOnSuccessTracker
# ---------------------------------------------------------------------------
def test_extract_progress_bonus_prefers_final_metrics_and_handles_abc_reward_and_token_limit():
    # 1. Final episode.metrics["reward"] (ABC per-plate progress) wins over higher transient step peak
    #    (prevents reward hacking by placing and dropping objects).
    ep = _make_episode(seed=0, rollout_idx=0, success=False)
    ep.metrics = {"success": False, "reward": 0.67}
    ep.turns[1].step_metrics = {"reward": 0.95}
    ep.turns[2].step_metrics = {"reward": 0.67}
    assert math.isclose(grpo.extract_progress_bonus(ep), 0.67, rel_tol=1e-6)
    assert math.isclose(
        grpo.compute_episode_reward(ep, reward_mode="shaped", progress_weight=0.1),
        0.067,
        rel_tol=1e-6,
    )

    # 2. upright_reward / placement_reward keys are recognized in priority order.
    ep_up = _make_episode(seed=0, rollout_idx=1, success=False)
    ep_up.metrics = {"upright_reward": 0.8, "reward": 0.2}
    assert math.isclose(grpo.extract_progress_bonus(ep_up), 0.8, rel_tol=1e-6)

    ep_pl = _make_episode(seed=0, rollout_idx=2, success=False)
    ep_pl.metrics = {"placement_reward": 0.75}
    assert math.isclose(grpo.extract_progress_bonus(ep_pl), 0.75, rel_tol=1e-6)

    # 3. Episodes killed by token_limit always get 0.0 progress bonus.
    ep_tok = _make_episode(seed=0, rollout_idx=3, success=False)
    ep_tok.termination_reason = "token_limit"
    ep_tok.metrics = {"success": False, "reward": 0.75}
    assert grpo.extract_progress_bonus(ep_tok) == 0.0

    # 4. Fallback to peak turn.step_metrics ONLY when episode.metrics has no progress key.
    ep_fb = _make_episode(seed=0, rollout_idx=4, success=False)
    ep_fb.metrics = {"success": False}
    ep_fb.turns[1].step_metrics = {"reward": 0.5}
    ep_fb.turns[2].step_metrics = {"reward": 0.25}
    assert math.isclose(grpo.extract_progress_bonus(ep_fb), 0.5, rel_tol=1e-6)


def test_train_eval_command_uses_official_sim_decode_and_no_stop_on_success(tmp_path: Path, monkeypatch):
    import importlib
    from types import ModuleType

    for dep in ("msgpack", "websockets", "PIL", "PIL.Image"):
        if dep not in sys.modules:
            try:
                importlib.import_module(dep)
            except ImportError:
                monkeypatch.setitem(sys.modules, dep, ModuleType(dep))

    from modal_dev.rl import rollout, train

    args = train.build_parser().parse_args(["--run-name", "plates-test", "--eval-max-chunks", "270"])
    assert args.max_context_tokens == 65536
    assert math.isclose(args.mem_fraction, 0.78, rel_tol=1e-6)
    assert args.success_hold_chunks == 5
    assert math.isclose(args.eval_action_temperature, 0.05, rel_tol=1e-6)
    assert args.eval_action_top_k == 25
    assert args.eval_text_temperature == 0.0
    assert args.eval_text_top_k == 10
    assert args.eval_route_temperature == 0.0
    assert args.eval_route_top_k == -1

    # Even when training has stop_on_success=True, periodic eval MUST pass --no-stop-on-success
    # and official ora/playground/presets.py SIM decode parameters.
    assert args.stop_on_success is True
    eval_cmd = train._build_eval_rollout_cmd(
        args,
        sglang_python="/opt/ora-build/envs/sglang/.venv/bin/python",
        checkpoint=tmp_path / "ckpt",
        tasks=["load_plates_into_dish_rack"],
        eval_seeds="10-19",
        eval_dir=tmp_path / "eval_out",
        iteration=2,
    )
    assert "--no-stop-on-success" in eval_cmd
    parsed_eval = rollout.build_arg_parser().parse_args(eval_cmd[3:])
    assert parsed_eval.max_chunks == 270 and args.max_chunks == 250
    assert parsed_eval.stop_on_success is False
    assert math.isclose(parsed_eval.action_temperature, 0.05, rel_tol=1e-6)
    assert parsed_eval.action_top_k == 25
    assert parsed_eval.text_temperature == 0.0
    assert parsed_eval.text_top_k == 10
    assert parsed_eval.route_temperature == 0.0
    assert parsed_eval.route_top_k == -1
    assert parsed_eval.max_context_tokens == 65536
    assert math.isclose(parsed_eval.mem_fraction, 0.78, rel_tol=1e-6)

    # Training rollout command forwards --success-hold-chunks and raised defaults cleanly.
    train_cmd = train._build_rollout_cmd(
        sglang_python="/opt/ora-build/envs/sglang/.venv/bin/python",
        checkpoint=tmp_path / "ckpt",
        tasks=["load_plates_into_dish_rack"],
        seeds="0,1",
        group_size=4,
        num_stations=4,
        max_chunks=250,
        out_dir=tmp_path / "train_out",
        action_temperature=args.action_temperature,
        action_top_k=args.action_top_k,
        text_temperature=args.text_temperature,
        text_top_k=args.text_top_k,
        route_temperature=args.route_temperature,
        route_top_k=args.route_top_k,
        max_context_tokens=args.max_context_tokens,
        max_text_tokens=args.max_text_tokens,
        mem_fraction=args.mem_fraction,
        force_opening_reasoning=args.force_opening_reasoning,
        stop_on_success=args.stop_on_success,
        seed_offset=0,
        success_hold_chunks=args.success_hold_chunks,
    )
    parsed_train = rollout.build_arg_parser().parse_args(train_cmd[3:])
    assert parsed_train.stop_on_success is True
    assert parsed_train.success_hold_chunks == 5
    assert parsed_train.max_context_tokens == 65536
    assert math.isclose(parsed_train.mem_fraction, 0.78, rel_tol=1e-6)


def test_stop_on_success_tracker_sustained_streak_and_drain_preservation(monkeypatch):
    import importlib
    from types import ModuleType

    for dep in ("msgpack", "websockets", "PIL", "PIL.Image"):
        if dep not in sys.modules:
            try:
                importlib.import_module(dep)
            except ImportError:
                monkeypatch.setitem(sys.modules, dep, ModuleType(dep))

    from modal_dev.rl.rollout import StopOnSuccessTracker

    tracker = StopOnSuccessTracker(enabled=True, hold_chunks=5)
    # 4 consecutive True then 1 False resets streak and does NOT trigger.
    for _ in range(4):
        assert tracker.observe({"success": True, "reward": 1.0}) is False
    assert tracker.observe({"success": False, "reward": 0.75}) is False
    assert tracker.streak == 0
    assert tracker.triggered is False

    # 5 consecutive True chunks triggers on the 5th chunk and snapshots success_metrics.
    for i in range(4):
        assert tracker.observe({"success": True, "reward": 1.0, "step": i}) is False
    assert tracker.observe({"success": True, "reward": 1.0, "step": 4}) is True
    assert tracker.triggered is True

    # Trailing already-pipelined drain chunk flips success=False: snapshot MUST NOT be overwritten!
    trailing = {"success": False, "reward": 0.5, "step": 5}
    assert tracker.observe(trailing) is False
    final = tracker.resolve_final_metrics(trailing)
    assert final["success"] is True
    assert final["reward"] == 1.0
    assert final["step"] == 4
    assert tracker.resolve_success(final, "success") is True
    assert tracker.resolve_success(final, "token_limit") is False


def test_tail_sliced_logits_bit_identical_and_forward_turn_logits_to_keep():
    """Verify `score_turn` matches full vs tail-sliced logits bit-identically and `forward_turn`
    forwards `logits_to_keep` iff supported by the model signature.
    """
    proto = _make_protocol()
    scorer = grpo.ProtocolLogprobScorer(proto)
    ep = _make_episode(hidden_size=16, protocol=proto)

    torch.manual_seed(99)
    for turn in ep.turns:
        full_len = len(turn.full_input_ids())
        keep = grpo.turn_logits_to_keep(turn)
        assert keep == len(turn.generated_ids) + len(turn.forced_suffix_ids) + 1
        assert 0 < keep <= full_len

        full_logits = torch.randn((1, full_len, proto.vocabulary_size), dtype=torch.float32)
        tail_logits = full_logits[:, -keep:, :].contiguous()

        lp_full, old_full, fb_full = scorer.score_turn(full_logits, turn)
        lp_tail, old_tail, fb_tail = scorer.score_turn(tail_logits, turn)
        torch.testing.assert_close(lp_tail, lp_full, atol=0.0, rtol=0.0)
        torch.testing.assert_close(old_tail, old_full, atol=0.0, rtol=0.0)
        assert fb_tail == fb_full == 0

        # A slice too short to cover gen_start - 1 must fail loudly.
        with pytest.raises(ValueError, match="does not cover"):
            scorer.score_turn(full_logits[:, -(keep - 1) :, :], turn)

    # All-masked turn requires only 1 tail logit.
    t_no_policy = TurnRecord(
        turn_idx=0,
        kind="text",
        evicted=False,
        input_ids=[0, 5, 6],
        position_ids=np.broadcast_to(np.arange(3, dtype=np.int64)[None, :], (3, 3)).copy(),
        generated_ids=[1],
        forced_suffix_ids=[3],
        old_logprobs=[0.0],
        policy_token_mask=[False],
        visual_features=None,
        sampling=_make_sampling(forced_route_token_id=1),
    )
    assert grpo.turn_logits_to_keep(t_no_policy) == 1

    # Model WITH `logits_to_keep` in forward signature receives it and slices lm_head output.
    class _WithLogitsToKeepLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_5", vocab_size=24, hidden_size=16)
            self.embed = nn.Embedding(24, 16)
            self.lm_head = nn.Linear(16, 24, bias=False)
            self.seen_keep: list[int | None] = []

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            use_cache: bool = True,
            logits_to_keep: int | None = None,
        ):
            self.seen_keep.append(logits_to_keep)
            h = inputs_embeds[:, -logits_to_keep:, :] if logits_to_keep is not None else inputs_embeds
            return SimpleNamespace(logits=self.lm_head(h), past_key_values=past_key_values)

    # Model WITHOUT `logits_to_keep` (strict signature, no **kwargs) must NOT receive it.
    class _WithoutLogitsToKeepLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_5", vocab_size=24, hidden_size=16)
            self.embed = nn.Embedding(24, 16)
            self.lm_head = nn.Linear(16, 24, bias=False)

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            use_cache: bool = True,
        ):
            return SimpleNamespace(logits=self.lm_head(inputs_embeds), past_key_values=past_key_values)

    turn1 = ep.turns[1]
    keep1 = grpo.turn_logits_to_keep(turn1)

    m_with = _WithLogitsToKeepLM()
    out_full, _ = grpo.forward_turn(m_with, turn1, image_token_id=ep.image_token_id, past_key_values=None)
    out_sliced, _ = grpo.forward_turn(
        m_with, turn1, image_token_id=ep.image_token_id, past_key_values=None, logits_to_keep=keep1
    )
    assert m_with.seen_keep == [None, keep1]
    assert out_full.shape[1] == len(turn1.full_input_ids())
    assert out_sliced.shape[1] == keep1
    lp_a, _, _ = scorer.score_turn(out_full, turn1)
    lp_b, _, _ = scorer.score_turn(out_sliced, turn1)
    torch.testing.assert_close(lp_b, lp_a, atol=1e-6, rtol=1e-6)

    m_without = _WithoutLogitsToKeepLM()
    out_no_kw, _ = grpo.forward_turn(
        m_without, turn1, image_token_id=ep.image_token_id, past_key_values=None, logits_to_keep=keep1
    )
    assert out_no_kw.shape[1] == len(turn1.full_input_ids())


def test_grpo_cli_merge_only_args():
    parsed = grpo._parse_args(
        [
            "--merge-only",
            "--base-checkpoint",
            "/vol/models/policy",
            "--adapter-in",
            "/vol/outputs/rl/run1/iter-0001/adapter",
            "--merge-out-dir",
            "/tmp/eval_merged_ckpt",
        ]
    )
    assert parsed.merge_only is True
    assert parsed.rollout_dir is None
    assert parsed.save_adapter_dir is None
    assert parsed.base_checkpoint == Path("/vol/models/policy")
    assert parsed.adapter_in == Path("/vol/outputs/rl/run1/iter-0001/adapter")
    assert parsed.merge_out_dir == Path("/tmp/eval_merged_ckpt")


def test_bottle_advantages_use_final_settled_count():
    episodes = []
    for n, reward in enumerate([0.0, 0.2, 0.4, 0.6, 1.0]):
        ep = _make_episode(task="throw_plastic_bottles_in_bin", rollout_idx=n,
                           reward=reward, success=n == 4)
        ep.metrics["settled_bottles"] = n
        ep.turns[0].step_metrics["progress"] = 1.0
        episodes.append(ep)
    for mode in ("raw", "shaped"):
        advantages, stats = grpo.compute_group_advantages(episodes, reward_mode=mode)
        assert stats["rewards"] == [0.0, 0.2, 0.4, 0.6, 1.0]
        assert np.all(np.diff(advantages) > 0)


def test_suffix_logits_same_scores_gradients_and_cache(monkeypatch):
    class SuffixLM(_TinyHybridCausalLM):
        def forward(self, inputs_embeds, position_ids, logits_to_keep=0, **kwargs):
            result = super().forward(inputs_embeds=inputs_embeds, position_ids=position_ids, **kwargs)
            result.logits = result.logits[:, -logits_to_keep:]
            return result

    model = SuffixLM(vocab_size=24, hidden_size=16)
    scorer = grpo.ProtocolLogprobScorer(_make_protocol())
    ep = _make_episode()
    for turn in ep.turns:
        def run(full):
            monkeypatch.setenv("ORA_FULL_LOGITS", str(full))
            logits, cache = grpo.forward_turn(model, turn, image_token_id=ep.image_token_id, past_key_values=None,
                                               logits_to_keep=grpo.turn_logits_to_keep(turn))
            expected = len(turn.full_input_ids()) if full else 1 + len(turn.generated_ids) + len(turn.forced_suffix_ids)
            assert logits.shape[1] == expected
            lp, old, _ = scorer.score_turn(logits, turn)
            grads = torch.autograd.grad(lp.sum(), (model.lm_head.weight, model.embed_tokens.weight))
            return lp, old, *grads, cache.key_cache[0], cache.recurrent_states[0]

        torch.testing.assert_close(run(0), run(1))


def test_roll_marker_advantages_use_shaped_station_reward():
    scores = [0.0, 0.12, 0.4, 0.6, 0.9, 1.0]
    group = [
        _make_episode(task="yam_roll_marker", rollout_idx=i, reward=r, success=r == 1.0)
        for i, r in enumerate(scores)
    ]
    advantages, stats = grpo.compute_group_advantages(group, reward_mode="shaped")
    assert stats["rewards"] == pytest.approx(scores)
    assert np.all(np.diff(advantages) > 0)


def test_cube_stack_advantages_use_shaped_station_reward():
    scores = [0., .1, .35, .45, .8, .85, 1.]
    group = [
        _make_episode(task="yam_cube_stack", rollout_idx=i, reward=r, success=r == 1.0)
        for i, r in enumerate(scores)
    ]
    advantages, stats = grpo.compute_group_advantages(group, reward_mode="shaped")
    assert stats["rewards"] == pytest.approx(scores)
    assert np.all(np.diff(advantages) > 0)


def test_sponge_group_uses_current_occupancy_and_completion_bonus():
    scores = [0., .2, .4, .6, 1.]
    group = [
        _make_episode(task="yam_sponge", rollout_idx=i, reward=r, success=r == 1.0)
        for i, r in enumerate(scores)
    ]
    advantages, stats = grpo.compute_group_advantages(group, reward_mode="shaped")
    assert stats["rewards"] == pytest.approx(scores)
    assert np.all(np.diff(advantages) > 0)


@pytest.mark.parametrize("temp,top_k", [(0.6, -1), (0.2, 2), (0.0, -1)])
def test_grouped_scorer_matches_scalar_values_and_gradients(temp, top_k):
    proto = _make_protocol()
    scorer = grpo.ProtocolLogprobScorer(proto)
    for turn in _make_episode().turns:
        turn.sampling = _make_sampling(**{
            f"{kind}_{key}": value for kind in ("action", "text", "route")
            for key, value in (("temperature", temp), ("top_k", top_k))
        })
        logits = torch.arange(len(turn.full_input_ids()) * 24, dtype=torch.float32).view(-1, 24)
        logits = (logits % 7).requires_grad_()
        actual, old, count = scorer.score_turn(logits, turn)
        expected, previous, fallbacks = [], [], 0
        for j, tok in enumerate(turn.generated_ids):
            if not turn.policy_token_mask[j]:
                continue
            decision = proto.decision(turn.generated_ids[:j])
            lp, fb = grpo.score_masked_logprob(
                logits[len(turn.input_ids) + j - 1], decision.allowed_token_ids, tok,
                temperature=temp, top_k=top_k,
            )
            expected.append(lp)
            previous.append(turn.old_logprobs[j])
            fallbacks += fb
        expected = torch.stack(expected)
        assert count == fallbacks
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(old, torch.tensor(previous))
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits), torch.autograd.grad(expected.sum(), logits))


@pytest.mark.parametrize("task,override,limit", [
    ("yam_sponge", [], 65536),
    ("yam_sponge", ["--max-context-tokens", "8192"], 8192),
    ("turn_mug_right_side_up", [], 65536),
])
def test_rollout_context_command(tmp_path, monkeypatch, task, override, limit):
    from modal_dev.rl import train

    (tmp_path / "config.json").write_text("{}")
    args = train.build_parser().parse_args([
        "--run-name", "check", "--task", task, "--no-wandb", "--base-checkpoint", str(tmp_path),
        "--tmp-dir", str(tmp_path), "--output-root", str(tmp_path), *override,
    ])

    def inspect_command(cmd, **kwargs):
        assert int(cmd[cmd.index("--max-context-tokens") + 1]) == limit
        raise RuntimeError("checked rollout command")

    monkeypatch.setattr(train, "_run_subprocess", inspect_command)
    with pytest.raises(RuntimeError, match="checked rollout command"):
        train.run_training_loop(args)


def test_tied_resume_preserves_checkpoint_without_model_load(tmp_path, monkeypatch):
    src, dst = tmp_path / "original", tmp_path / "next"
    src.mkdir()
    for f in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt"):
        (src / f).write_bytes(f.encode())
    episodes = [_make_episode(task="yam_sponge", rollout_idx=i, reward=0.2) for i in range(4)]
    monkeypatch.setattr(grpo, "load_rollout_batch", lambda _: episodes)
    metrics = tmp_path / "metrics.json"
    grpo.main(["--base-checkpoint", "unused", "--rollout-dir", str(tmp_path),
               "--adapter-in", str(src), "--optimizer-in", str(src / "optimizer.pt"),
               "--save-adapter-dir", str(dst), "--metrics-out", str(metrics), "--reward-mode", "raw"])
    result = json.loads(metrics.read_text())
    assert result["skipped_update"] and result["zero_var_groups"] == 1
    assert result["changed_tensors"] == result["active_tokens"] == 0
    for f in src.iterdir():
        assert (dst / f.name).read_bytes() == f.read_bytes()


def test_four_scenes_require_repeated_attempts():
    episodes = [_make_episode(task="yam_sponge", seed=i, reward=i * 0.2) for i in range(4)]
    single, stats = grpo.compute_group_advantages(episodes, reward_mode="raw")
    assert stats["zero_var_groups"] == 4 and single == [0.0] * 4
    episodes += [_make_episode(task="yam_sponge", seed=i, rollout_idx=1, reward=1.0) for i in range(4)]
    paired, stats = grpo.compute_group_advantages(episodes, reward_mode="raw")
    assert stats["active_groups"] == 4 and all(a < 0 for a in paired[:4]) and all(a > 0 for a in paired[4:])

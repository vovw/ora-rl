"""On-policy GRPO + LoRA trainer for Ora-BF16 on 1x H100 (80GB).

Key architectural properties:
  1. Exact protocol-masked logprobs via `Qwen35SglangProtocolCfg` (`ora/rl/rollout/sglang_protocol.py`)
     + per-turn sampling temperature / optional top-k so `logpi_new` matches SGLang `old_logprobs`.
  2. Loss is masked strictly to policy-generated tokens (`TurnRecord.policy_token_mask`);
     observation tokens, forced opening route tokens, and forced closure suffixes
     (`<|im_end|>`, `\\n`) are never included in the policy gradient or KL loss.
  3. Zero vision-tower compute during RL updates: SGLang's captured BF16 visual features
     (`TurnRecord.visual_features`) are scattered directly into `inputs_embeds` at
     `image_token_id` positions.
  4. Long-context streaming replay with exact attention eviction & O(window) VRAM:
     each episode streams turn-by-turn with `past_key_values` (`use_cache=True`), evicting
     only attention KV back to `turn.resident_before` on `turn.evicted=True` turns while
     keeping GDN recurrent state intact, and calling `.backward()` + detaching cache every
     `window_turns` turns.
  5. PEFT LoRA + zero-extra-VRAM reference policy: `ref_logprobs` are computed via
     `with model.disable_adapter():` (no second copy of the 9B model in VRAM).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import inspect
import json
import math
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from modal_dev.rl.types import EpisodeTrajectory, TurnRecord, load_rollout_batch
from ora.rl.rollout.sglang_protocol import ProtocolDecision, Qwen35SglangProtocolCfg

# Candidate language-backbone linear layers for Qwen3.5 (attention + GDN linear attn + MLP).
DEFAULT_LORA_CANDIDATES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_qkvz",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "in_proj_ba",
    "out_proj",
)

# File patterns skipped when copying non-weight sidecars from a base checkpoint.
_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pth")
_SKIP_SIDECAR_NAMES = frozenset({
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    ".ora_revision.json",
})

# Dense progress keys checked (in priority order) when reward_mode == "shaped".
_PROGRESS_KEYS: tuple[str, ...] = (
    "progress",
    "task_progress",
    "subtask_progress",
    "stage_progress",
    "dense_reward",
    "shaped_reward",
    "upright_reward",
    "placement_reward",
    "reward",
)


@dataclass
class GRPOConfig:
    """Hyperparameters for on-policy GRPO + LoRA updates."""

    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    ppo_epochs: int = 1
    window_turns: int = 1
    reward_mode: str = "shaped"  # "shaped" | "binary" | "raw"
    progress_weight: float = 0.1
    min_group_std: float = 1e-6
    adv_clip: float = 5.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    log_ratio_clip: float = 20.0


# ---------------------------------------------------------------------------
# 1. Exact protocol-masked logprobs
# ---------------------------------------------------------------------------
def score_masked_logprob(
    logits_row: torch.Tensor,
    allowed_token_ids: Sequence[int] | torch.Tensor,
    target_token_id: int,
    *,
    temperature: float = 1.0,
    top_k: int = -1,
    target_index_in_allowed: int | None = None,
) -> tuple[torch.Tensor, bool]:
    """Compute exact log P(target_token_id | allowed_token_ids, temperature, top_k).

    Operates directly over the allowed support slice in float32, which is
    mathematically identical to masking disallowed logits to -inf across the
    full vocabulary and applying `log_softmax(masked_logits / temperature)`,
    while avoiding full-vocab allocations on every action slot.

    Returns:
        `(logprob_scalar_tensor, fell_back_from_topk)`
    """
    if logits_row.ndim != 1:
        raise ValueError(f"logits_row must be 1D [V], got shape {tuple(logits_row.shape)}")

    if isinstance(allowed_token_ids, torch.Tensor):
        idx = allowed_token_ids.to(device=logits_row.device, dtype=torch.long)
        if target_index_in_allowed is None:
            matches = (idx == int(target_token_id)).nonzero(as_tuple=False).flatten()
            if matches.numel() != 1:
                raise ValueError(f"target_token_id={target_token_id} not in allowed support")
            pos = int(matches[0].item())
        else:
            pos = int(target_index_in_allowed)
    else:
        if target_index_in_allowed is None:
            try:
                pos = list(allowed_token_ids).index(int(target_token_id))
            except ValueError as exc:
                raise ValueError(f"target_token_id={target_token_id} not in allowed support") from exc
        else:
            pos = int(target_index_in_allowed)
        idx = torch.tensor(allowed_token_ids, device=logits_row.device, dtype=torch.long)

    sub_logits = logits_row.index_select(0, idx).float()

    # Match TurnSamplingMeta / FastProtocolProcessor convention:
    # temperature <= 0 => greedy (T=1.0, top_k=1)
    if temperature <= 0.0:
        eff_temp = 1.0
        eff_top_k = 1
    else:
        eff_temp = float(temperature)
        eff_top_k = int(top_k)

    scaled = sub_logits / eff_temp
    fell_back = False
    if eff_top_k > 0 and eff_top_k < scaled.numel():
        threshold = torch.topk(scaled, k=eff_top_k, dim=-1).values[-1]
        masked = scaled.masked_fill(scaled < threshold, float("-inf"))
        if bool(torch.isfinite(masked[pos]).item()):
            scaled = masked
        else:
            # Target slipped outside top-k (e.g. inner PPO epoch after weight shift):
            # fall back to full protocol support so gradient remains finite.
            fell_back = True

    log_probs = torch.log_softmax(scaled, dim=-1)
    return log_probs[pos], fell_back


def turn_logits_to_keep(turn: TurnRecord) -> int:
    """Minimum tail logits length needed to score all policy tokens of `turn`.

    When passed as `logits_to_keep` to `Qwen3_5ForConditionalGeneration`, this
    skips `lm_head` projection across all vision/prompt observation tokens
    (~1,200 tokens -> ~19 tokens), cutting peak VRAM and speeding up GRPO ~2x.
    """
    if any(turn.policy_token_mask):
        return len(turn.generated_ids) + len(turn.forced_suffix_ids) + 1
    return 1


class ProtocolLogprobScorer:
    """Cached per-slot support tables for fast, exact protocol-masked logprobs."""

    def __init__(self, protocol: Qwen35SglangProtocolCfg) -> None:
        self.protocol = protocol
        self._support_tensors: dict[tuple[str, torch.device], torch.Tensor] = {}
        self._pos_maps: dict[str, dict[int, int]] = {}

    def _get_support(self, decision: ProtocolDecision, device: torch.device) -> tuple[torch.Tensor, dict[int, int]]:
        key = (decision.kind, device)
        tensor = self._support_tensors.get(key)
        if tensor is None:
            tensor = torch.tensor(decision.allowed_token_ids, device=device, dtype=torch.long)
            self._support_tensors[key] = tensor
        pos_map = self._pos_maps.get(decision.kind)
        if pos_map is None:
            pos_map = {tok: i for i, tok in enumerate(decision.allowed_token_ids)}
            self._pos_maps[decision.kind] = pos_map
        return tensor, pos_map

    def score_turn(
        self,
        logits: torch.Tensor,
        turn: TurnRecord,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Extract exact protocol-masked policy logprobs for one turn.

        Args:
            logits: `[1, L, V]` or `[L, V]` logits over the full turn or its trailing prediction rows.
            turn: `TurnRecord` whose `generated_ids` and `policy_token_mask` define
                which predictions are policy decisions.

        Returns:
            `(new_logprobs [K], old_logprobs [K], topk_fallback_count)` on `logits.device` (float32).
        """
        if logits.ndim == 3:
            if logits.shape[0] != 1:
                raise ValueError(f"Expected batch size 1 logits [1, L, V], got {tuple(logits.shape)}")
            logits_2d = logits[0]
        elif logits.ndim == 2:
            logits_2d = logits
        else:
            raise ValueError(f"Expected 2D or 3D logits, got shape {tuple(logits.shape)}")

        full_len = len(turn.input_ids) + len(turn.generated_ids) + len(turn.forced_suffix_ids)
        got_len = logits_2d.shape[0]
        if got_len <= 0 or got_len > full_len:
            raise ValueError(
                f"Logits seq_len ({got_len}) must be in (0, {full_len}] for turn full_input_ids len {full_len}"
            )
        offset = full_len - got_len

        gen_start, _ = turn.generated_span()
        has_policy = any(turn.policy_token_mask)
        if has_policy and (gen_start < 1 or (gen_start - 1) < offset):
            raise ValueError(
                f"Turn {turn.turn_idx}: logits tail slice (len={got_len}, offset={offset}) "
                f"does not cover first policy logit index {gen_start - 1}"
            )

        new_lps: list[torch.Tensor] = []
        old_lps: list[float] = []
        # Group consecutive predictions so backward scatters into [L,V]
        # once per group instead of once per token.
        groups: list[list[tuple[int, torch.Tensor, int]]] = []
        rules: list[tuple[float, int, int]] = []
        sampling = turn.sampling

        for j, (tok_id, is_policy, old_lp) in enumerate(
            zip(turn.generated_ids, turn.policy_token_mask, turn.old_logprobs, strict=True)
        ):
            if not is_policy:
                continue
            prefix = turn.generated_ids[:j]
            decision = self.protocol.decision(prefix)
            if decision.forced:
                continue

            if decision.kind == "route":
                temp, top_k = sampling.route_temperature, sampling.route_top_k
            elif decision.kind == "text":
                temp, top_k = sampling.text_temperature, sampling.text_top_k
            elif decision.kind.startswith("action:"):
                temp, top_k = sampling.action_temperature, sampling.action_top_k
            else:
                raise ValueError(f"Unhandled protocol decision kind: {decision.kind!r}")

            support_t, pos_map = self._get_support(decision, logits_2d.device)
            if tok_id not in pos_map:
                raise ValueError(
                    f"Turn {turn.turn_idx} generated token {tok_id} at offset {j} "
                    f"not in protocol support {decision.kind!r}"
                )

            rule = (temp, top_k, support_t.numel())
            row = gen_start + j - 1 - offset
            if not groups or rules[-1] != rule or groups[-1][-1][0] + 1 != row:
                groups.append([])
                rules.append(rule)
            groups[-1].append((row, support_t, pos_map[tok_id]))
            old_lps.append(float(old_lp))

        if not groups:
            empty = torch.empty((0,), device=logits_2d.device, dtype=torch.float32)
            return empty, empty, 0

        fallback_counts = []
        for group, (temp, top_k, width) in zip(groups, rules, strict=True):
            start, support, _ = group[0]
            rows = logits_2d[start : start + len(group)]
            if all(ids is support for _, ids, _ in group):
                selected = rows.index_select(1, support)
            else:
                selected = rows.gather(1, torch.stack([ids for _, ids, _ in group]))
            targets = torch.tensor([pos for _, _, pos in group], device=rows.device)[:, None]
            if temp <= 0:
                temp, top_k = 1.0, 1
            scaled = selected.float() / temp
            if 0 < top_k < width:
                threshold = scaled.topk(top_k, dim=1).values[:, -1:]
                masked = scaled.masked_fill(scaled < threshold, float("-inf"))
                valid = masked.gather(1, targets).isfinite()
                scaled = torch.where(valid, masked, scaled)
                fallback_counts.append((~valid).sum())
            new_lps.append(scaled.log_softmax(dim=1).gather(1, targets).flatten())

        return (
            torch.cat(new_lps),
            torch.tensor(old_lps, device=logits_2d.device, dtype=torch.float32),
            int(sum(fallback_counts)),
        )


# ---------------------------------------------------------------------------
# 2. Reward shaping, group advantage normalization, and GRPO + k3 KL loss
# ---------------------------------------------------------------------------
def extract_progress_bonus(episode: EpisodeTrajectory) -> float:
    """Extract a bounded [0, 1] dense progress bonus, preferring final episode metrics.

    Returns 0.0 for episodes killed by `token_limit`. Otherwise checks final
    `episode.metrics` first (preventing reward hacking by placing and dropping
    objects), falling back to peak `turn.step_metrics` only when `episode.metrics`
    contains none of `_PROGRESS_KEYS`.
    """
    if episode.termination_reason == "token_limit":
        return 0.0

    def _first_valid(mapping: dict[str, Any]) -> float | None:
        if not isinstance(mapping, dict):
            return None
        for key in _PROGRESS_KEYS:
            val = mapping.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return max(0.0, min(1.0, float(val)))
        return None

    final_val = _first_valid(episode.metrics)
    if final_val is not None:
        return final_val

    best = 0.0
    for turn in episode.turns:
        step_val = _first_valid(turn.step_metrics)
        if step_val is not None and step_val > best:
            best = step_val
    return best


def compute_episode_reward(
    episode: EpisodeTrajectory,
    *,
    reward_mode: str = "shaped",
    progress_weight: float = 0.1,
) -> float:
    """Compute scalar episode reward according to `reward_mode`."""
    if reward_mode == "binary":
        return 1.0 if episode.success else 0.0
    if reward_mode == "raw":
        return float(episode.reward)
    if reward_mode == "shaped":
        if "settled_bottles" in episode.metrics or episode.task in ("yam_roll_marker", "yam_uncap_sort", "yam_cube_stack", "yam_sponge"):
            return float(episode.reward)
        progress = extract_progress_bonus(episode)
        return float(episode.success) + float(progress_weight) * progress
    raise ValueError(f"Unknown reward_mode={reward_mode!r}; expected 'shaped', 'binary', or 'raw'")


def compute_group_advantages(
    episodes: Sequence[EpisodeTrajectory],
    *,
    reward_mode: str = "shaped",
    progress_weight: float = 0.1,
    min_group_std: float = 1e-6,
    adv_clip: float = 5.0,
) -> tuple[list[float], dict[str, Any]]:
    """Group-normalize episode rewards per `(task, seed)` group (DeepSeek-R1 GRPO).

    Groups with fewer than 2 episodes or `std < min_group_std` (e.g., all-0 or
    all-1 rewards) receive 0.0 advantage and are counted in `zero_var_groups`.
    """
    rewards = [
        compute_episode_reward(ep, reward_mode=reward_mode, progress_weight=progress_weight)
        for ep in episodes
    ]
    groups: dict[tuple[str, int], list[int]] = {}
    for idx, ep in enumerate(episodes):
        groups.setdefault((ep.task, int(ep.seed)), []).append(idx)

    advantages = [0.0] * len(episodes)
    zero_var_groups = 0
    active_groups = 0
    per_task_acc: dict[str, dict[str, Any]] = {}

    for (task_name, _seed), indices in groups.items():
        t_acc = per_task_acc.setdefault(
            task_name,
            {
                "num_episodes": 0,
                "num_success": 0,
                "reward_sum": 0.0,
                "chunks_sum": 0.0,
                "active_groups": 0,
                "zero_var_groups": 0,
            },
        )
        group_rewards = [rewards[i] for i in indices]
        mean = sum(group_rewards) / len(group_rewards)
        var = sum((r - mean) ** 2 for r in group_rewards) / len(group_rewards)
        std = math.sqrt(var)
        for i in indices:
            t_acc["num_episodes"] += 1
            t_acc["num_success"] += 1 if episodes[i].success else 0
            t_acc["reward_sum"] += rewards[i]
            t_acc["chunks_sum"] += float(episodes[i].num_chunks)
        if len(indices) < 2 or std < min_group_std:
            zero_var_groups += 1
            t_acc["zero_var_groups"] += 1
            for i in indices:
                advantages[i] = 0.0
        else:
            active_groups += 1
            t_acc["active_groups"] += 1
            denom = std + 1e-6
            for i in indices:
                adv = (rewards[i] - mean) / denom
                if adv_clip > 0:
                    adv = max(-adv_clip, min(adv_clip, adv))
                advantages[i] = float(adv)

    per_task: dict[str, dict[str, Any]] = {}
    for task_name, t_acc in sorted(per_task_acc.items()):
        tn = max(1, t_acc["num_episodes"])
        per_task[task_name] = {
            "episodes": int(t_acc["num_episodes"]),
            "num_success": int(t_acc["num_success"]),
            "success_rate": round(t_acc["num_success"] / tn, 4),
            "mean_reward": round(t_acc["reward_sum"] / tn, 4),
            "mean_chunks": round(t_acc["chunks_sum"] / tn, 2),
            "active_groups": int(t_acc["active_groups"]),
            "zero_var_groups": int(t_acc["zero_var_groups"]),
        }

    n = max(1, len(episodes))
    stats = {
        "num_episodes": len(episodes),
        "num_groups": len(groups),
        "active_groups": active_groups,
        "zero_var_groups": zero_var_groups,
        "mean_reward": sum(rewards) / n if episodes else 0.0,
        "success_rate": sum(1.0 for ep in episodes if ep.success) / n if episodes else 0.0,
        "mean_chunks": sum(float(ep.num_chunks) for ep in episodes) / n if episodes else 0.0,
        "per_task": per_task,
        "rewards": rewards,
    }
    return advantages, stats


def compute_grpo_token_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantage: float,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    log_ratio_clip: float = 20.0,
    defer_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """Compute per-token clipped GRPO surrogate loss + Schulman k3 KL penalty.

    Schulman k3 estimator:
        kl = exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1   (always >= 0)

    Returns:
        `(per_token_loss [K], diagnostics_dict)`
    """
    if new_logprobs.shape != old_logprobs.shape or new_logprobs.shape != ref_logprobs.shape:
        raise ValueError(
            f"Logprob tensor shape mismatch: new={tuple(new_logprobs.shape)}, "
            f"old={tuple(old_logprobs.shape)}, ref={tuple(ref_logprobs.shape)}"
        )
    if new_logprobs.numel() == 0:
        empty = torch.empty((0,), device=new_logprobs.device, dtype=torch.float32)
        return empty, {
            "policy_loss_sum": 0.0,
            "kl_sum": 0.0,
            "approx_kl_sum": 0.0,
            "clip_count": 0.0,
            "abs_logprob_diff_sum": 0.0,
            "ratio_sum": 0.0,
            "count": 0.0,
        }

    new_lp = new_logprobs.float()
    old_lp = old_logprobs.detach().float()
    ref_lp = ref_logprobs.detach().float()

    log_ratio = (new_lp - old_lp).clamp(-log_ratio_clip, log_ratio_clip)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * float(advantage)
    surr2 = clipped_ratio * float(advantage)
    pg_loss = -torch.minimum(surr1, surr2)

    ref_diff = (ref_lp - new_lp).clamp(-log_ratio_clip, log_ratio_clip)
    kl = torch.exp(ref_diff) - ref_diff - 1.0

    total_loss = pg_loss + float(kl_beta) * kl

    with torch.no_grad():
        is_clipped = ((ratio > 1.0 + clip_eps) & (advantage > 0.0)) | (
            (ratio < 1.0 - clip_eps) & (advantage < 0.0)
        )
        approx_kl = 0.5 * (new_lp - old_lp).pow(2)
        abs_diff = (new_lp - old_lp).abs()
        diag = {
            "policy_loss_sum": pg_loss.sum(),
            "kl_sum": kl.sum(),
            "approx_kl_sum": approx_kl.sum(),
            "clip_count": is_clipped.float().sum(),
            "abs_logprob_diff_sum": abs_diff.sum(),
            "ratio_sum": ratio.sum(),
            "count": float(new_lp.numel()),
        }
        if not defer_metrics:
            diag = {key: float(value) for key, value in diag.items()}
    return total_loss, diag


# ---------------------------------------------------------------------------
# 3. Hybrid Qwen3.5 Cache Eviction, Out-of-Place Patching, Detach, & Vision Inject
# ---------------------------------------------------------------------------
_RECURRENT_STATE_ATTRS = ("conv_states", "recurrent_states", "ssm_states")


def _clone_tensor_or_list(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in value.items()}
    if isinstance(value, list):
        return [t.clone() if isinstance(t, torch.Tensor) else t for t in value]
    return value


def _detach_clone_tensor_or_list(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: v.detach().clone() if isinstance(v, torch.Tensor) else v for k, v in value.items()}
    if isinstance(value, list):
        return [t.detach().clone() if isinstance(t, torch.Tensor) else t for t in value]
    return value


def _is_linear_cache_layer(layer: Any) -> bool:
    return any(hasattr(layer, attr) for attr in _RECURRENT_STATE_ATTRS)


def _clone_layer_states_inplace(layer: Any, attrs: Sequence[str] = _RECURRENT_STATE_ATTRS) -> None:
    for attr in attrs:
        if hasattr(layer, attr):
            setattr(layer, attr, _clone_tensor_or_list(getattr(layer, attr)))


def patch_cache_out_of_place(cache: Any) -> Any:
    """Wrap HF 5.19 `DynamicCache` / linear layer state updates so in-place `.copy_()` never
    mutates a tensor saved by autograd (`chunk_gated_delta_rule` / `causal_conv1d_fn`).

    Idempotent: safe to call before Turn 0 and after every turn forward pass.
    """
    if cache is None:
        return None

    def _wrap_state_method(obj: Any, method_name: str, state_attrs: tuple[str, ...], *, is_cache_level: bool) -> None:
        flag = f"_ora_oop_{method_name}"
        if getattr(obj, flag, False):
            return
        orig = getattr(obj, method_name, None)
        if not callable(orig):
            return

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if is_cache_level:
                # Clone target layer (if layer_idx given) or all linear layers + flat cache attrs.
                layer_idx = kwargs.get("layer_idx")
                if layer_idx is None and len(args) >= 2 and isinstance(args[1], int):
                    layer_idx = args[1]
                layers = getattr(obj, "layers", None)
                if layers is not None:
                    if isinstance(layer_idx, int) and 0 <= layer_idx < len(layers):
                        _clone_layer_states_inplace(layers[layer_idx], state_attrs)
                    else:
                        for layer in layers:
                            if _is_linear_cache_layer(layer):
                                _clone_layer_states_inplace(layer, state_attrs)
                _clone_layer_states_inplace(obj, state_attrs)
            else:
                _clone_layer_states_inplace(obj, state_attrs)
            return orig(*args, **kwargs)

        setattr(obj, method_name, _wrapped)
        setattr(obj, flag, True)

    _wrap_state_method(cache, "update_recurrent_state", ("recurrent_states", "ssm_states"), is_cache_level=True)
    _wrap_state_method(cache, "update_conv_state", ("conv_states",), is_cache_level=True)

    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            _wrap_state_method(layer, "update_recurrent_state", ("recurrent_states", "ssm_states"), is_cache_level=False)
            _wrap_state_method(layer, "update_conv_state", ("conv_states",), is_cache_level=False)
            if _is_linear_cache_layer(layer):
                _wrap_state_method(layer, "update", _RECURRENT_STATE_ATTRS, is_cache_level=False)

    return cache


def init_streaming_cache(model: nn.Module) -> Any:
    """Create and out-of-place-patch an HF `DynamicCache` before Turn 0 when supported."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    text_cfg = getattr(cfg, "text_config", cfg)
    try:
        from transformers.cache_utils import DynamicCache

        if hasattr(text_cfg, "num_hidden_layers"):
            cache = DynamicCache(config=text_cfg)
            return patch_cache_out_of_place(cache)
    except Exception:
        return None
    return None


def cache_seq_length(cache: Any) -> int:
    """Return current attention-KV sequence length stored in `past_key_values`."""
    if cache is None:
        return 0
    # Inspect actual attention KV tensors first (layer 0 in Qwen3.5 is a GDN linear layer!).
    if hasattr(cache, "layers"):
        best = 0
        for layer in cache.layers:
            if _is_linear_cache_layer(layer):
                continue
            k = getattr(layer, "keys", None)
            if isinstance(k, torch.Tensor) and k.ndim >= 3 and k.numel() > 0:
                best = max(best, int(k.shape[-2]))
        if best > 0:
            return best
    if hasattr(cache, "key_cache"):
        best = 0
        for k in cache.key_cache:
            if isinstance(k, torch.Tensor) and k.ndim >= 3 and k.numel() > 0:
                best = max(best, int(k.shape[-2]))
        if best > 0:
            return best
    if isinstance(cache, (tuple, list)):
        for item in cache:
            if isinstance(item, (tuple, list)) and item and isinstance(item[0], torch.Tensor) and item[0].ndim >= 3:
                return int(item[0].shape[-2])
    if hasattr(cache, "get_seq_length"):
        try:
            length = cache.get_seq_length()
            if length is not None:
                return int(length)
        except Exception:
            pass
    return 0


def evict_attention_kv(cache: Any, keep_tokens: int) -> Any:
    """Truncate ONLY attention KV tensors back to `keep_tokens`, preserving GDN recurrent states.

    Supports:
      - HF Transformers 5.19 `DynamicCache` (`cache.layers[i]`: crops/slices `DynamicLayer`
        attention `keys`/`values` while leaving linear layers' `conv_states`/`recurrent_states` intact)
      - Legacy `Qwen3_5DynamicCache` (`key_cache`, `value_cache`, `conv_states`, `recurrent_states`)
      - Tuple-of-(k, v) caches
    """
    if cache is None:
        return None
    keep = max(0, int(keep_tokens))

    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if _is_linear_cache_layer(layer):
                continue
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if isinstance(k, torch.Tensor) and k.ndim >= 3 and k.shape[-2] > keep:
                layer.keys = k[..., :keep, :].contiguous()
            if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[-2] > keep:
                layer.values = v[..., :keep, :].contiguous()
        return cache

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i, k in enumerate(cache.key_cache):
            if isinstance(k, torch.Tensor) and k.ndim >= 3 and k.shape[-2] > keep:
                cache.key_cache[i] = k[..., :keep, :].contiguous()
        for i, v in enumerate(cache.value_cache):
            if isinstance(v, torch.Tensor) and v.ndim >= 3 and v.shape[-2] > keep:
                cache.value_cache[i] = v[..., :keep, :].contiguous()
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = keep
        return cache

    if isinstance(cache, tuple):
        trimmed = []
        for item in cache:
            if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[0], torch.Tensor):
                k, v = item[0], item[1]
                k_new = k[..., :keep, :].contiguous() if k.ndim >= 3 and k.shape[-2] > keep else k
                v_new = v[..., :keep, :].contiguous() if v.ndim >= 3 and v.shape[-2] > keep else v
                trimmed.append((k_new, v_new, *item[2:]))
            else:
                trimmed.append(item)
        return tuple(trimmed)

    return cache


def clone_recurrent_states(cache: Any) -> Any:
    """Out-of-place clone GDN/SSM recurrent & conv states before a turn forward pass.

    Preserves the autograd graph across turns inside a BPTT window (`window_turns > 1`)
    while preventing turn `t+1`'s in-place `copy_` from bumping the version counter
    of tensors saved for turn `t`'s backward pass.
    """
    if cache is None:
        return None

    _clone_layer_states_inplace(cache, _RECURRENT_STATE_ATTRS)

    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if _is_linear_cache_layer(layer):
                _clone_layer_states_inplace(layer, _RECURRENT_STATE_ATTRS)

    return cache


def detach_cache(cache: Any) -> Any:
    """Detach and clone every tensor inside `past_key_values` at BPTT boundaries."""
    if cache is None:
        return None

    for attr in ("key_cache", "value_cache", *_RECURRENT_STATE_ATTRS):
        if hasattr(cache, attr):
            setattr(cache, attr, _detach_clone_tensor_or_list(getattr(cache, attr)))

    if hasattr(cache, "layers"):
        for layer in cache.layers:
            for attr in ("keys", "values", *_RECURRENT_STATE_ATTRS):
                if hasattr(layer, attr):
                    setattr(layer, attr, _detach_clone_tensor_or_list(getattr(layer, attr)))

    if isinstance(cache, tuple):
        return tuple(
            tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in item)
            if isinstance(item, tuple)
            else (item.detach().clone() if isinstance(item, torch.Tensor) else item)
            for item in cache
        )

    return cache


def build_turn_inputs_embeds(
    model: nn.Module,
    turn: TurnRecord,
    *,
    image_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `[1, L, H]` inputs_embeds with SGLang visual features injected at `image_token_id`."""
    tokens = turn.full_input_ids()
    full_ids = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    embed_layer = model.get_input_embeddings()
    embeds = embed_layer(full_ids)

    if turn.visual_features is not None and turn.visual_features.numel() > 0:
        # Host IDs are already available. Avoid a GPU reduction and synchronization per turn.
        positions = [i for i, token in enumerate(tokens) if token == image_token_id]
        n_img = len(positions)
        if n_img != int(turn.visual_features.shape[0]):
            raise ValueError(
                f"Turn {turn.turn_idx}: image_token_id count ({n_img}) != "
                f"visual_features rows ({turn.visual_features.shape[0]})"
            )
        embeds = embeds.clone()
        image_rows = torch.tensor(positions, device=device, dtype=torch.long)
        embeds[0].index_copy_(0, image_rows, turn.visual_features.to(device=device, dtype=embeds.dtype))
    return embeds, full_ids


def _model_forward_params(model: nn.Module) -> set[str]:
    target = model
    if hasattr(model, "get_base_model"):
        try:
            target = model.get_base_model()
        except Exception:
            target = model
    try:
        sig = inspect.signature(target.forward)
        return set(sig.parameters.keys())
    except (TypeError, ValueError):
        return set()


def _expects_3d_mrope_positions(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    text_cfg = getattr(cfg, "text_config", cfg)
    model_type = str(getattr(cfg, "model_type", "") or getattr(text_cfg, "model_type", "")).lower()
    if "qwen3_5" in model_type or "qwen3_vl" in model_type or "qwen2_vl" in model_type:
        return True
    rope_scaling = getattr(text_cfg, "rope_scaling", None) or getattr(text_cfg, "rope_parameters", None)
    if isinstance(rope_scaling, dict) and "mrope_section" in rope_scaling:
        return True
    return False


def forward_turn(
    model: nn.Module,
    turn: TurnRecord,
    *,
    image_token_id: int,
    past_key_values: Any,
    use_cache: bool = True,
    logits_to_keep: int | None = None,
) -> tuple[torch.Tensor, Any]:
    """Run one causal turn forward pass with injected visual embeddings and exact MRoPE."""
    device = next(model.parameters()).device
    embeds, _ = build_turn_inputs_embeds(model, turn, image_token_id=image_token_id, device=device)
    seq_len = embeds.shape[1]
    past_len = cache_seq_length(past_key_values)

    pos_3xl = torch.from_numpy(turn.full_position_ids()).to(device=device, dtype=torch.long)
    if _expects_3d_mrope_positions(model):
        position_ids = pos_3xl.unsqueeze(1)  # [3, 1, L]
    else:
        position_ids = pos_3xl[0:1, :]  # [1, L] fallback for 1D-RoPE test models

    params = _model_forward_params(model)
    kwargs: dict[str, Any] = {
        "inputs_embeds": embeds,
        "use_cache": use_cache,
    }
    if not params or "position_ids" in params:
        kwargs["position_ids"] = position_ids
    if not params or "past_key_values" in params:
        kwargs["past_key_values"] = past_key_values
    if not params or "attention_mask" in params:
        kwargs["attention_mask"] = torch.ones((1, past_len + seq_len), device=device, dtype=torch.long)
    if "cache_position" in params:
        kwargs["cache_position"] = torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.long)
    # Preserve full attention and recurrent updates, but only project the requested suffix.
    if ("logits_to_keep" in params and logits_to_keep is not None
            and 0 < int(logits_to_keep) < seq_len and os.environ.get("ORA_FULL_LOGITS") != "1"):
        kwargs["logits_to_keep"] = int(logits_to_keep)
    outputs = model(**kwargs)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
    next_cache = getattr(outputs, "past_key_values", None)
    if next_cache is not None:
        patch_cache_out_of_place(next_cache)
    return logits, next_cache


# ---------------------------------------------------------------------------
# 4. PEFT LoRA wrapping & reference logprob pass (zero second model copy)
# ---------------------------------------------------------------------------
def discover_lora_target_modules(
    model: nn.Module,
    candidates: Sequence[str] = DEFAULT_LORA_CANDIDATES,
) -> list[str] | str:
    """Discover non-vision language linear modules for PEFT LoRA.

    Returns a regex matching only non-vision candidate linear layers when the
    model contains a `visual` subtree (e.g. `Qwen3_5ForConditionalGeneration`),
    or a sorted list of matched leaf names for pure language/test models.
    """
    cand_set = set(candidates)
    found_non_visual: set[str] = set()
    has_visual = False

    for name, module in model.named_modules():
        if not name:
            continue
        parts = name.split(".")
        if "visual" in parts:
            has_visual = True
            continue
        leaf = parts[-1]
        if leaf in cand_set and isinstance(module, nn.Linear):
            found_non_visual.add(leaf)

    if not found_non_visual:
        # Fallback for tiny synthetic models: match any non-vision, non-lm_head Linear leaf.
        for name, module in model.named_modules():
            if not name:
                continue
            parts = name.split(".")
            if "visual" in parts or parts[-1] == "lm_head":
                continue
            if isinstance(module, nn.Linear):
                found_non_visual.add(parts[-1])

    if not found_non_visual:
        raise ValueError("No eligible nn.Linear modules found for LoRA wrapping")

    sorted_leaves = sorted(found_non_visual)
    if has_visual:
        joined = "|".join(re.escape(leaf) for leaf in sorted_leaves)
        return rf"^(?!.*(^|\.)visual(\.|$)).*\.({joined})$"
    return sorted_leaves


def wrap_model_with_lora(
    model: nn.Module,
    cfg: GRPOConfig,
    *,
    adapter_path: Path | None = None,
) -> nn.Module:
    """Wrap base model with PEFT LoRA (or load an existing trainable adapter)."""
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    if adapter_path is not None and (Path(adapter_path) / "adapter_config.json").is_file():
        return PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)

    target_modules = discover_lora_target_modules(model)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg.lora_r),
        lora_alpha=int(cfg.lora_alpha),
        lora_dropout=float(cfg.lora_dropout),
        bias="none",
        target_modules=target_modules,
    )
    return get_peft_model(model, lora_cfg)


@contextlib.contextmanager
def disable_lora_adapter(model: nn.Module):
    """Disable LoRA adapters when wrapped with PEFT; no-op otherwise."""
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        yield


@torch.no_grad()
def collect_episode_ref_logprobs(
    model: nn.Module,
    episode: EpisodeTrajectory,
    scorer: ProtocolLogprobScorer,
) -> list[torch.Tensor]:
    """Stream through an episode with LoRA disabled to collect reference policy logprobs."""
    was_training = model.training
    model.eval()
    ref_per_turn: list[torch.Tensor] = []
    cache = init_streaming_cache(model)
    try:
        with disable_lora_adapter(model):
            for turn in episode.turns:
                logits, cache = forward_turn(
                    model,
                    turn,
                    image_token_id=episode.image_token_id,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=turn_logits_to_keep(turn),
                )
                ref_lp, _, _ = scorer.score_turn(logits, turn)
                ref_per_turn.append(ref_lp.detach())
                if turn.evicted:
                    cache = evict_attention_kv(cache, turn.resident_before)
                del logits
    finally:
        del cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if was_training:
            model.train()
    return ref_per_turn


# ---------------------------------------------------------------------------
# 5. Windowed GRPO + LoRA Update Step
# ---------------------------------------------------------------------------
def _plan_update(
    episodes: Sequence[EpisodeTrajectory], cfg: GRPOConfig,
) -> tuple[list[tuple[EpisodeTrajectory, float]], dict[str, Any]]:
    """Determine which groups contribute a gradient before allocating the model."""
    for ep in episodes:
        ep.validate()

    advantages, group_stats = compute_group_advantages(
        episodes,
        reward_mode=cfg.reward_mode,
        progress_weight=cfg.progress_weight,
        min_group_std=cfg.min_group_std,
        adv_clip=cfg.adv_clip,
    )

    active_items: list[tuple[EpisodeTrajectory, float]] = [
        (ep, adv)
        for ep, adv in zip(episodes, advantages, strict=True)
        if abs(adv) > 1e-8 and ep.num_policy_tokens > 0
    ]
    total_active_tokens = sum(ep.num_policy_tokens for ep, _ in active_items)
    print(
        f"[grpo] Groups: {group_stats['active_groups']}/{group_stats['num_groups']} active "
        f"(zero_var={group_stats['zero_var_groups']}) | active_episodes={len(active_items)}/{len(episodes)} "
        f"| active_tokens={total_active_tokens} | success_rate={group_stats['success_rate']:.3f} "
        f"| mean_reward={group_stats['mean_reward']:.4f}",
        flush=True,
    )

    base_metrics: dict[str, Any] = {
        **{k: v for k, v in group_stats.items() if k != "rewards"},
        "active_episodes": len(active_items),
        "active_tokens": int(total_active_tokens),
        "skipped_update": False,
        "policy_loss": 0.0,
        "kl": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
        "ratio_mean": 1.0,
        "mean_abs_logprob_diff": 0.0,
        "topk_fallbacks": 0,
        "grad_norm": 0.0,
        "wall_s": 0.0,
    }

    return active_items, base_metrics


def grpo_update_batch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    episodes: Sequence[EpisodeTrajectory],
    cfg: GRPOConfig,
) -> dict[str, Any]:
    """Run on-policy GRPO update(s) over a batch of collected `EpisodeTrajectory`s."""
    t0 = time.monotonic()
    active_items, base_metrics = _plan_update(episodes, cfg)
    total_active_tokens = base_metrics["active_tokens"]
    if not active_items or total_active_tokens == 0:
        base_metrics["skipped_update"] = True
        base_metrics["wall_s"] = round(time.monotonic() - t0, 3)
        return base_metrics

    # Cache ProtocolLogprobScorer per unique protocol_json in the batch.
    scorers: dict[str, ProtocolLogprobScorer] = {}
    for ep, _ in active_items:
        if ep.protocol_json not in scorers:
            protocol = Qwen35SglangProtocolCfg.model_validate_json(ep.protocol_json)
            scorers[ep.protocol_json] = ProtocolLogprobScorer(protocol)

    # Pre-compute reference logprobs once per episode via disable_adapter() (zero second model copy).
    ref_logprobs_by_ep: list[list[torch.Tensor]] = []
    timings = []
    phase_start = time.monotonic()

    def log_episode(phase, index, episode):
        nonlocal phase_start
        now = time.monotonic()
        seconds = round(now - phase_start, 3)
        phase_start = now
        timings.append(dict(phase=phase, index=index, turns=len(episode.turns), seconds=seconds))
        print(f"[grpo] {phase} {index + 1}/{len(active_items)} · {len(episode.turns)} turns · {seconds}s", flush=True)

    for ep, _ in active_items:
        ref_logprobs_by_ep.append(collect_episode_ref_logprobs(model, ep, scorers[ep.protocol_json]))
        log_episode("reference", len(ref_logprobs_by_ep) - 1, ep)

    # Note: keep gradient checkpointing disabled during use_cache=True streaming turn replay so
    # HF Qwen3.5 preserves past_key_values (KV + GDN recurrent state); O(window_turns) backward
    # keeps VRAM low (~25-35 GB on 1x H100 80GB).
    if getattr(model, "is_gradient_checkpointing", False) and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    device = next(model.parameters()).device
    window_turns = max(1, int(cfg.window_turns))

    agg = {
        "policy_loss_sum": 0.0,
        "kl_sum": 0.0,
        "approx_kl_sum": 0.0,
        "clip_count": 0.0,
        "abs_logprob_diff_sum": 0.0,
        "ratio_sum": 0.0,
        "count": 0.0,
    }
    topk_fallbacks = 0
    last_grad_norm = 0.0

    for epoch_idx in range(max(1, int(cfg.ppo_epochs))):
        optimizer.zero_grad(set_to_none=True)

        phase_start = time.monotonic()
        for ep_idx, ((ep, adv), ep_ref_lps) in enumerate(zip(active_items, ref_logprobs_by_ep, strict=True)):
            scorer = scorers[ep.protocol_json]
            cache = init_streaming_cache(model)
            window_loss_terms: list[torch.Tensor] = []
            turns_in_window = 0
            ep_abs_diff_sum = 0.0
            ep_tok_count = 0.0

            for turn_idx, turn in enumerate(ep.turns):
                has_policy_tokens = any(turn.policy_token_mask)
                # Optimization: when window_turns == 1 and a turn has 0 policy tokens,
                # advance KV + GDN cache under no_grad to save activation memory.
                no_grad_turn = (window_turns == 1) and (not has_policy_tokens)

                # detach_cache already cloned every state at the last boundary.
                if cache is not None and turns_in_window > 0 and not no_grad_turn:
                    cache = clone_recurrent_states(cache)

                ctx = torch.no_grad() if no_grad_turn else contextlib.nullcontext()
                with ctx:
                    logits, cache = forward_turn(
                        model,
                        turn,
                        image_token_id=ep.image_token_id,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=turn_logits_to_keep(turn),
                    )
                    if has_policy_tokens:
                        new_lp, old_lp, fb = scorer.score_turn(logits, turn)
                        topk_fallbacks += fb
                        if new_lp.numel() > 0:
                            ref_lp = ep_ref_lps[turn_idx].to(device=device, dtype=torch.float32)
                            token_loss, diag = compute_grpo_token_loss(
                                new_lp,
                                old_lp,
                                ref_lp,
                                adv,
                                clip_eps=cfg.clip_eps,
                                kl_beta=cfg.kl_beta,
                                log_ratio_clip=cfg.log_ratio_clip,
                                defer_metrics=True,
                            )
                            window_loss_terms.append(token_loss.sum())
                            ep_abs_diff_sum += diag["abs_logprob_diff_sum"]
                            ep_tok_count += diag["count"]
                            for k, v in diag.items():
                                agg[k] += v
                    del logits

                if turn.evicted:
                    cache = evict_attention_kv(cache, turn.resident_before)

                turns_in_window += 1
                is_last_turn = (turn_idx + 1) == len(ep.turns)
                if turns_in_window >= window_turns or is_last_turn:
                    if window_loss_terms:
                        scaled_loss = torch.stack(window_loss_terms).sum() / float(total_active_tokens)
                        scaled_loss.backward()
                        window_loss_terms.clear()
                    cache = detach_cache(cache)
                    turns_in_window = 0

            if epoch_idx == 0 and ep_idx == 0 and ep_tok_count > 0:
                print(
                    f"[grpo] First episode parity ({ep.task} s={ep.seed} r={ep.rollout_idx}, "
                    f"{int(ep_tok_count)} toks): mean_abs_logprob_diff={ep_abs_diff_sum / ep_tok_count:.6f}",
                    flush=True,
                )

            del cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log_episode(f"backward epoch {epoch_idx + 1}", ep_idx, ep)

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, float(cfg.max_grad_norm))
        last_grad_norm = float(grad_norm.item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
        optimizer.step()
        base_metrics["optimizer_steps"] = epoch_idx + 1
        print(f"[grpo] Optimizer step {epoch_idx + 1} complete, grad_norm={last_grad_norm:.6f}", flush=True)

    # Materialize diagnostics after the update instead of synchronizing each token group.
    agg = {key: float(value) for key, value in agg.items()}
    denom = max(1.0, agg["count"])
    base_metrics.update(
        {
            "episode_timings": timings,
            "policy_loss": round(agg["policy_loss_sum"] / denom, 6),
            "kl": round(agg["kl_sum"] / denom, 6),
            "approx_kl": round(agg["approx_kl_sum"] / denom, 6),
            "clip_frac": round(agg["clip_count"] / denom, 6),
            "ratio_mean": round(agg["ratio_sum"] / denom, 6),
            "mean_abs_logprob_diff": round(agg["abs_logprob_diff_sum"] / denom, 6),
            "topk_fallbacks": int(topk_fallbacks),
            "grad_norm": round(last_grad_norm, 6),
            "wall_s": round(time.monotonic() - t0, 3),
        }
    )
    return base_metrics


# ---------------------------------------------------------------------------
# 6. Sidecar-preserving BF16 checkpoint merge for SGLang reload
# ---------------------------------------------------------------------------
def copy_checkpoint_sidecars(
    base_checkpoint_dir: str | Path,
    dst_dir: str | Path,
    *,
    use_symlinks: bool = False,
) -> list[str]:
    """Copy/symlink all non-weight Ora sidecar files and preserve custom `config.json` metadata.

    Ensures SGLang and `ora.inference.qwen3_5_trt_chat._load_chat_cfg` can load
    a newly merged BF16 checkpoint identically to `/vol/models/policy`.
    """
    src = Path(base_checkpoint_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for entry in sorted(src.iterdir()):
        name = entry.name
        if name.startswith(".") or name in _SKIP_SIDECAR_NAMES:
            continue
        if entry.is_file() and entry.suffix in _WEIGHT_FILE_SUFFIXES:
            continue
        target = dst / name
        if name == "config.json":
            # Preserve any custom Ora metadata keys dropped by HF save_pretrained().
            src_cfg = json.loads(entry.read_text())
            if target.is_file():
                dst_cfg = json.loads(target.read_text())
                merged_cfg = {**src_cfg, **dst_cfg}
                for key, val in src_cfg.items():
                    if key not in dst_cfg:
                        merged_cfg[key] = val
                target.write_text(json.dumps(merged_cfg, indent=2, sort_keys=True) + "\n")
            else:
                shutil.copy2(entry, target)
            copied.append(name)
            continue

        if target.exists() or target.is_symlink():
            continue

        if entry.is_dir():
            if use_symlinks:
                target.symlink_to(entry.resolve())
            else:
                shutil.copytree(entry, target)
        else:
            if use_symlinks:
                target.symlink_to(entry.resolve())
            else:
                shutil.copy2(entry, target)
        copied.append(name)

    return copied


def merge_and_export_bf16(
    peft_model: nn.Module,
    base_checkpoint_dir: str | Path,
    dst_dir: str | Path,
    *,
    use_symlinks: bool = False,
) -> Path:
    """Merge LoRA weights in-place into BF16 base weights and export an SGLang-ready checkpoint.

    Note: calls `merge_and_unload()` which consumes `peft_model` in-place (zero
    second copy of the 9B model in VRAM). Save the LoRA adapter before calling this.
    """
    dst = Path(dst_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Remove previous active checkpoint first to keep /tmp disk usage bounded to ~1x model size.
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    merged = peft_model.merge_and_unload() if hasattr(peft_model, "merge_and_unload") else peft_model
    merged.save_pretrained(dst, safe_serialization=True)
    copy_checkpoint_sidecars(base_checkpoint_dir, dst, use_symlinks=use_symlinks)
    return dst


# ---------------------------------------------------------------------------
# 7. Standalone CLI (invoked per iteration by `modal_dev/rl/train.py`)
# ---------------------------------------------------------------------------
def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one on-policy GRPO + LoRA update step (or --merge-only) on Ora-BF16.")
    parser.add_argument("--base-checkpoint", type=Path, required=True, help="Base BF16 Ora checkpoint dir.")
    parser.add_argument("--rollout-dir", type=Path, default=None, help="Directory with ep_*.pt rollout batch.")
    parser.add_argument("--adapter-in", type=Path, default=None, help="Optional existing LoRA adapter dir to resume/merge.")
    parser.add_argument("--optimizer-in", type=Path, default=None, help="Optional optimizer.pt to resume AdamW state.")
    parser.add_argument("--save-adapter-dir", type=Path, default=None, help="Where to save updated LoRA adapter.")
    parser.add_argument("--merge-out-dir", type=Path, default=None, help="Optional dir to export merged BF16 ckpt.")
    parser.add_argument("--merge-only", action="store_true", help="Merge --adapter-in into --base-checkpoint and export to --merge-out-dir without running GRPO.")
    parser.add_argument("--metrics-out", type=Path, default=None, help="Optional JSON path to write step metrics.")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--window-turns", type=int, default=1)
    parser.add_argument("--reward-mode", choices=("shaped", "binary", "raw"), default="shaped")
    parser.add_argument("--progress-weight", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--symlink-sidecars", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = GRPOConfig(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        ppo_epochs=args.ppo_epochs,
        window_turns=args.window_turns,
        reward_mode=args.reward_mode,
        progress_weight=args.progress_weight,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    if args.merge_only:
        if args.adapter_in is None or args.merge_out_dir is None:
            raise ValueError("--merge-only requires both --adapter-in and --merge-out-dir")
        if not (args.adapter_in / "adapter_config.json").is_file():
            raise FileNotFoundError(f"LoRA adapter_config.json not found in {args.adapter_in}")
        t_merge = time.monotonic()
        print(
            f"[grpo] Merging LoRA adapter {args.adapter_in} into {args.base_checkpoint} -> {args.merge_out_dir} ...",
            flush=True,
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.base_checkpoint,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
        peft_model = wrap_model_with_lora(model, cfg, adapter_path=args.adapter_in)
        merge_and_export_bf16(
            peft_model,
            args.base_checkpoint,
            args.merge_out_dir,
            use_symlinks=args.symlink_sidecars,
        )
        print(
            f"[grpo] Merge-only complete -> {args.merge_out_dir} ({time.monotonic() - t_merge:.2f}s)",
            flush=True,
        )
        del peft_model, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return

    if args.rollout_dir is None or args.save_adapter_dir is None:
        raise ValueError("--rollout-dir and --save-adapter-dir are required unless --merge-only is set")

    episodes = load_rollout_batch(args.rollout_dir)
    if not episodes:
        raise RuntimeError(f"No ep_*.pt trajectories found in {args.rollout_dir}")

    # A resumed, tied batch should not reload and export 9B unchanged weights.
    # Keep the original checkpoint and optimizer byte-for-byte for the next iteration.
    if (
        args.adapter_in is not None and args.optimizer_in is not None
        and args.optimizer_in == args.adapter_in / "optimizer.pt"
        and all((args.adapter_in / f).is_file() for f in (
            "adapter_config.json", "adapter_model.safetensors", "optimizer.pt"
        ))
        and not args.save_adapter_dir.exists()
        and not args.save_adapter_dir.resolve().is_relative_to(args.adapter_in.resolve())
    ):
        start = time.monotonic()
        active, stats = _plan_update(episodes, cfg)
        if not active:
            shutil.copytree(args.adapter_in, args.save_adapter_dir)
            stats.update(skipped_update=True, changed_tensors=0, max_weight_change=0.0,
                         peak_vram_gb=0.0, wall_s=round(time.monotonic() - start, 3))
            if args.metrics_out is not None:
                args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
                args.metrics_out.write_text(json.dumps(stats, indent=2) + "\n")
            print("[grpo] No active tokens. Preserved the previous adapter and optimizer.", flush=True)
            return

    from transformers import Qwen3_5ForConditionalGeneration

    print(
        f"[grpo] Loaded {len(episodes)} episodes from {args.rollout_dir}; "
        f"loading base BF16 model from {args.base_checkpoint} ...",
        flush=True,
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_checkpoint,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    peft_model = wrap_model_with_lora(model, cfg, adapter_path=args.adapter_in)
    if hasattr(peft_model, "print_trainable_parameters"):
        peft_model.print_trainable_parameters()

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    if args.optimizer_in is not None and args.optimizer_in.is_file():
        opt_state = torch.load(args.optimizer_in, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(opt_state)
        print(f"[grpo] Resumed AdamW state from {args.optimizer_in}", flush=True)

    initial = None
    if os.environ.get("ORA_BOTTLE_TRACES"):
        initial = [p.detach().cpu().clone() for p in trainable_params]
    metrics = grpo_update_batch(peft_model, optimizer, episodes, cfg)
    if initial is not None:
        changes = [(p.detach().cpu().float() - old.float()).abs().max().item()
                   for p, old in zip(trainable_params, initial, strict=True)]
        if not all(math.isfinite(v) for v in changes):
            raise RuntimeError("Non-finite adapter update")
        metrics["changed_tensors"] = sum(v > 0 for v in changes)
        metrics["max_weight_change"] = max(changes, default=0.0)
        print("[grpo] Changed tensors:", metrics["changed_tensors"], "max change:", metrics["max_weight_change"], flush=True)
    if torch.cuda.is_available():
        metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    args.save_adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(args.save_adapter_dir)
    torch.save(optimizer.state_dict(), args.save_adapter_dir / "optimizer.pt")
    (args.save_adapter_dir / "grpo_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    print(f"[grpo] Saved LoRA adapter + optimizer state -> {args.save_adapter_dir}", flush=True)

    if args.merge_out_dir is not None and not metrics["skipped_update"]:
        t_merge = time.monotonic()
        merge_and_export_bf16(
            peft_model,
            args.base_checkpoint,
            args.merge_out_dir,
            use_symlinks=args.symlink_sidecars,
        )
        metrics["merge_wall_s"] = round(time.monotonic() - t_merge, 2)
        print(f"[grpo] Exported merged BF16 checkpoint -> {args.merge_out_dir} ({metrics['merge_wall_s']}s)", flush=True)

    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n")

    print("[grpo] Step metrics:", json.dumps(metrics), flush=True)
    del optimizer, peft_model, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

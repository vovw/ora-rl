"""Shared on-policy trajectory schema between SGLang rollout collector and GRPO trainer.

Serialized atomically as `.pt` files containing plain Python primitives, NumPy arrays,
and CPU BF16 `torch.Tensor` visual features so trajectories transfer cleanly between
`envs/sglang/.venv` (rollout) and `envs/rl/.venv` (PyTorch GRPO + LoRA updates).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

TRAJECTORY_SCHEMA_VERSION = 1
VISUAL_CAPTURE_ABI = "qwen35-actor-postcast-image-v2"

TurnKind = Literal["action", "text", "done", "truncated"]


@dataclass
class TurnSamplingMeta:
    """Exact per-slot sampling parameters used by SGLang on a single turn.

    Convention:
      - `*_top_k <= 0` disables top-k truncation (full `Qwen35SglangProtocolCfg` support).
      - `*_temperature <= 0` means greedy (`top_k = 1`, `temperature = 1.0`).
      - When `forced_route_token_id is not None`, token 0 of `generated_ids` was forced
        (e.g. opening `<think>` when `force_opening_reasoning=True`) and is masked out
        in `TurnRecord.policy_token_mask`.
    """

    route_temperature: float
    route_top_k: int
    action_temperature: float
    action_top_k: int
    text_temperature: float
    text_top_k: int
    forced_route_token_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_temperature": float(self.route_temperature),
            "route_top_k": int(self.route_top_k),
            "action_temperature": float(self.action_temperature),
            "action_top_k": int(self.action_top_k),
            "text_temperature": float(self.text_temperature),
            "text_top_k": int(self.text_top_k),
            "forced_route_token_id": (
                None if self.forced_route_token_id is None else int(self.forced_route_token_id)
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnSamplingMeta":
        return cls(
            route_temperature=float(data["route_temperature"]),
            route_top_k=int(data["route_top_k"]),
            action_temperature=float(data["action_temperature"]),
            action_top_k=int(data["action_top_k"]),
            text_temperature=float(data["text_temperature"]),
            text_top_k=int(data["text_top_k"]),
            forced_route_token_id=(
                None if data.get("forced_route_token_id") is None else int(data["forced_route_token_id"])
            ),
        )


@dataclass
class TurnRecord:
    """One model turn within a stateful Qwen3.5 streaming episode.

    Token chronology consumed by SGLang (and replayed by `modal_dev/rl/grpo.py`):
        full_tokens = input_ids + generated_ids + forced_suffix_ids

    - `input_ids`: newly fed observation/prompt tokens for this turn.
    - `position_ids`: session-absolute 3-axis MRoPE positions, shape `[3, len(input_ids)]`, int64.
    - `generated_ids`: policy-generated tokens (action slots for `action`, `<think>...<|im_end|>`
      for `text`, `<done>` or `<think>...<done>` for `done`, truncated reasoning for `truncated`).
      Does NOT include forced closure tokens (`<|im_end|>` after action, `\n` after `<|im_end|>`).
    - `forced_suffix_ids`: forced closure tokens consumed into KV/GDN state after `generated_ids`:
      * `action`: `[stop_token_id, newline_token_id]`
      * `text`: `[newline_token_id]`
      * `truncated`: `[stop_token_id, newline_token_id]`
      * `done`: `[]`
    - `old_logprobs`: exact per-token logprobs from SGLang (`return_logprob=True`), length
      `len(generated_ids)`. Any forced route token has `policy_token_mask[i] == False`.
    - `policy_token_mask`: boolean mask of length `len(generated_ids)` marking which generated
      tokens were actually sampled by the policy (`True`) vs forced (`False`).
    - `visual_features`: post-cast BF16 CPU tensor of shape `[N_img_tokens, hidden_size]` captured
      from SGLang `meta_info["one_model_visual_features"]` (`qwen35-actor-postcast-image-v2`),
      or `None` when this turn contains no `<|image_pad|>` tokens.
    - `evicted`: `True` if this turn leaves exact attention KV after `forced_suffix_ids` are
      consumed (action turns), while its GDN recurrent state persists; `False` if kept in KV
      (reasoning/text/done turns).
    - `resident_before` / `resident_after`: attention-resident token count before and after this turn.
    - `step_metrics`: simulator metrics dict captured after executing this chunk (empty on text turns).
    """

    turn_idx: int
    kind: TurnKind
    evicted: bool
    input_ids: list[int]
    position_ids: np.ndarray
    generated_ids: list[int]
    forced_suffix_ids: list[int]
    old_logprobs: list[float]
    policy_token_mask: list[bool]
    visual_features: torch.Tensor | None
    sampling: TurnSamplingMeta
    resident_before: int = 0
    resident_after: int = 0
    step_metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.position_ids = np.asarray(self.position_ids, dtype=np.int64)
        if self.position_ids.ndim != 2 or self.position_ids.shape != (3, len(self.input_ids)):
            raise ValueError(
                f"TurnRecord.position_ids must have shape (3, {len(self.input_ids)}), "
                f"got {tuple(self.position_ids.shape)}"
            )
        if len(self.old_logprobs) != len(self.generated_ids):
            raise ValueError(
                f"old_logprobs length ({len(self.old_logprobs)}) != generated_ids length ({len(self.generated_ids)})"
            )
        if len(self.policy_token_mask) != len(self.generated_ids):
            raise ValueError(
                f"policy_token_mask length ({len(self.policy_token_mask)}) != "
                f"generated_ids length ({len(self.generated_ids)})"
            )
        if self.visual_features is not None:
            if not isinstance(self.visual_features, torch.Tensor):
                raise TypeError("visual_features must be a torch.Tensor or None")
            if self.visual_features.ndim != 2 or self.visual_features.dtype != torch.bfloat16:
                raise ValueError(
                    f"visual_features must be 2D bfloat16, got shape={tuple(self.visual_features.shape)}, "
                    f"dtype={self.visual_features.dtype}"
                )
            self.visual_features = self.visual_features.detach().cpu().contiguous()

    def full_input_ids(self) -> list[int]:
        """Return all tokens consumed during this turn in chronological order."""
        return [*self.input_ids, *self.generated_ids, *self.forced_suffix_ids]

    def full_position_ids(self) -> np.ndarray:
        """Return exact [3, len(full_input_ids())] int64 MRoPE positions matching SGLang."""
        tail_len = len(self.generated_ids) + len(self.forced_suffix_ids)
        if tail_len == 0:
            return self.position_ids.copy()
        start = int(self.position_ids.max()) + 1 if self.position_ids.size else 0
        tail = np.broadcast_to(
            np.arange(start, start + tail_len, dtype=np.int64)[None, :],
            (3, tail_len),
        ).copy()
        return np.concatenate([self.position_ids, tail], axis=1)

    def generated_span(self) -> tuple[int, int]:
        """Return (start, end) indices of `generated_ids` within `full_input_ids()`."""
        start = len(self.input_ids)
        return start, start + len(self.generated_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": int(self.turn_idx),
            "kind": self.kind,
            "evicted": bool(self.evicted),
            "input_ids": [int(x) for x in self.input_ids],
            "position_ids": torch.from_numpy(np.ascontiguousarray(self.position_ids, dtype=np.int64)),
            "generated_ids": [int(x) for x in self.generated_ids],
            "forced_suffix_ids": [int(x) for x in self.forced_suffix_ids],
            "old_logprobs": [float(x) for x in self.old_logprobs],
            "policy_token_mask": [bool(x) for x in self.policy_token_mask],
            "visual_features": None if self.visual_features is None else self.visual_features.detach().cpu().contiguous(),
            "sampling": self.sampling.to_dict(),
            "resident_before": int(self.resident_before),
            "resident_after": int(self.resident_after),
            "step_metrics": dict(self.step_metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnRecord":
        pos = data["position_ids"]
        if isinstance(pos, torch.Tensor):
            pos_np = pos.detach().cpu().numpy().astype(np.int64, copy=False)
        else:
            pos_np = np.asarray(pos, dtype=np.int64)
        vf = data.get("visual_features")
        if vf is not None and not isinstance(vf, torch.Tensor):
            vf = torch.as_tensor(vf, dtype=torch.bfloat16)
        return cls(
            turn_idx=int(data["turn_idx"]),
            kind=data["kind"],
            evicted=bool(data["evicted"]),
            input_ids=[int(x) for x in data["input_ids"]],
            position_ids=pos_np,
            generated_ids=[int(x) for x in data["generated_ids"]],
            forced_suffix_ids=[int(x) for x in data["forced_suffix_ids"]],
            old_logprobs=[float(x) for x in data["old_logprobs"]],
            policy_token_mask=[bool(x) for x in data["policy_token_mask"]],
            visual_features=vf,
            sampling=TurnSamplingMeta.from_dict(data["sampling"]),
            resident_before=int(data.get("resident_before", 0)),
            resident_after=int(data.get("resident_after", 0)),
            step_metrics=dict(data.get("step_metrics") or {}),
        )


@dataclass
class EpisodeTrajectory:
    """One complete on-policy episode collected from SGLang + ABC-Sim."""

    task: str
    seed: int
    rollout_idx: int
    policy_seed: int
    prompt: str
    success: bool
    reward: float
    num_chunks: int
    termination_reason: str
    image_token_id: int
    hidden_size: int
    checkpoint: str
    protocol_json: str
    turns: list[TurnRecord]
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    schema_version: int = TRAJECTORY_SCHEMA_VERSION

    def validate(self) -> None:
        """Verify structural and visual-feature alignment invariants."""
        if self.schema_version != TRAJECTORY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported trajectory schema_version={self.schema_version} "
                f"(expected {TRAJECTORY_SCHEMA_VERSION})"
            )
        for idx, turn in enumerate(self.turns):
            if turn.turn_idx != idx:
                raise ValueError(f"Non-contiguous turn_idx {turn.turn_idx} at position {idx}")
            n_img = sum(1 for tok in turn.input_ids if tok == self.image_token_id)
            if n_img == 0:
                if turn.visual_features is not None and turn.visual_features.shape[0] != 0:
                    raise ValueError(f"Turn {idx} has 0 image tokens but non-empty visual_features")
            else:
                if turn.visual_features is None:
                    raise ValueError(f"Turn {idx} has {n_img} image tokens but visual_features is None")
                if tuple(turn.visual_features.shape) != (n_img, self.hidden_size):
                    raise ValueError(
                        f"Turn {idx} visual_features shape {tuple(turn.visual_features.shape)} "
                        f"!= expected ({n_img}, {self.hidden_size})"
                    )

    @property
    def num_policy_tokens(self) -> int:
        return sum(sum(1 for m in t.policy_token_mask if m) for t in self.turns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "task": self.task,
            "seed": int(self.seed),
            "rollout_idx": int(self.rollout_idx),
            "policy_seed": int(self.policy_seed),
            "prompt": self.prompt,
            "success": bool(self.success),
            "reward": float(self.reward),
            "num_chunks": int(self.num_chunks),
            "termination_reason": self.termination_reason,
            "image_token_id": int(self.image_token_id),
            "hidden_size": int(self.hidden_size),
            "checkpoint": self.checkpoint,
            "protocol_json": self.protocol_json,
            "turns": [t.to_dict() for t in self.turns],
            "metrics": dict(self.metrics),
            "elapsed_seconds": float(self.elapsed_seconds),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeTrajectory":
        return cls(
            schema_version=int(data.get("schema_version", TRAJECTORY_SCHEMA_VERSION)),
            task=str(data["task"]),
            seed=int(data["seed"]),
            rollout_idx=int(data["rollout_idx"]),
            policy_seed=int(data.get("policy_seed", 0)),
            prompt=str(data["prompt"]),
            success=bool(data["success"]),
            reward=float(data["reward"]),
            num_chunks=int(data["num_chunks"]),
            termination_reason=str(data["termination_reason"]),
            image_token_id=int(data["image_token_id"]),
            hidden_size=int(data["hidden_size"]),
            checkpoint=str(data.get("checkpoint", "")),
            protocol_json=str(data["protocol_json"]),
            turns=[TurnRecord.from_dict(t) for t in data["turns"]],
            metrics=dict(data.get("metrics") or {}),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
        )

    def save(self, path: str | Path) -> Path:
        """Atomically save trajectory to disk as a `.pt` file."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        torch.save(self.to_dict(), tmp)
        os.replace(tmp, dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> "EpisodeTrajectory":
        """Load a saved `.pt` trajectory onto CPU."""
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        if isinstance(data, cls):
            return data
        return cls.from_dict(data)


def load_rollout_batch(batch_dir: str | Path) -> list[EpisodeTrajectory]:
    """Load all `ep_*.pt` trajectories from a rollout batch directory in sorted order."""
    root = Path(batch_dir)
    paths = sorted(root.glob("ep_*.pt"))
    return [EpisodeTrajectory.load(p) for p in paths]


def unpack_visual_features(raw_meta: Any, *, expected_rows: int | None = None, hidden_size: int | None = None) -> torch.Tensor | None:
    """Unpack SGLang `meta_info["one_model_visual_features"]` into a BF16 CPU tensor `[N, H]`.

    Patched SGLang (`qwen35-actor-postcast-image-v2`) returns either a list of payload dicts
    (usually 1 element, or `[]` when a turn has no images) or a single payload dict with keys:
      - `capture_abi`: `"qwen35-actor-postcast-image-v2"`
      - `dtype`: `"bfloat16"`
      - `shape`: `[N_img_tokens, hidden_size]`
      - `token_indices`: chronological physical token indices
      - `data`: raw immutable `bytes` of contiguous BF16 rows
    """
    if raw_meta is None:
        if expected_rows:
            raise ValueError(f"Missing one_model_visual_features for turn with {expected_rows} image tokens")
        return None

    payloads = [raw_meta] if isinstance(raw_meta, dict) else list(raw_meta)
    if not payloads:
        if expected_rows:
            raise ValueError(f"Empty one_model_visual_features for turn with {expected_rows} image tokens")
        return None

    parts: list[torch.Tensor] = []
    for payload in payloads:
        abi = payload.get("capture_abi")
        if abi != VISUAL_CAPTURE_ABI:
            raise ValueError(f"Unexpected visual capture ABI: {abi!r} (expected {VISUAL_CAPTURE_ABI!r})")
        if payload.get("dtype") != "bfloat16":
            raise ValueError(f"Unexpected visual capture dtype: {payload.get('dtype')!r}")
        raw_bytes = payload["data"]
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(f"Visual capture data must be bytes-like, got {type(raw_bytes).__name__}")
        shape = tuple(int(d) for d in payload["shape"])
        if len(shape) != 2:
            raise ValueError(f"Visual capture shape must be 2D, got {shape}")
        tensor = torch.frombuffer(bytearray(raw_bytes), dtype=torch.bfloat16).reshape(shape).clone()
        parts.append(tensor)

    features = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    features = features.contiguous()
    if expected_rows is not None and features.shape[0] != expected_rows:
        raise ValueError(
            f"Captured visual feature rows ({features.shape[0]}) != expected image tokens ({expected_rows})"
        )
    if hidden_size is not None and features.shape[1] != hidden_size:
        raise ValueError(
            f"Captured visual feature hidden_size ({features.shape[1]}) != expected ({hidden_size})"
        )
    return features

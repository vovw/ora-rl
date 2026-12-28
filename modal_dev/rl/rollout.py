"""On-policy SGLang + headless ABC-Sim trajectory collector for Ora GRPO RL.

Runs inside `envs/sglang/.venv` on a GPU node (e.g. 1× H100):
  1. Launches `N` local headless ABC-Sim station servers (`envs/abc-sim/.venv`).
  2. Starts Ora's patched `sglang.Engine` in-process (BF16, `capture_visual_features=True`,
     `return_logprob=True`, `attention_eviction=True`, `enable_deterministic_inference=True`).
  3. Collects `G` on-policy rollouts per seed concurrently across the `N` stations,
     recording exact 3-axis MRoPE positions, protocol-masked SGLang logprobs, forced closure
     suffix tokens, and post-cast BF16 visual embeddings (`qwen35-actor-postcast-image-v2`).
  4. Atomically writes `ep_XXXX.pt` trajectories (`modal_dev/rl/types.py`) + `batch_summary.json`.
  5. Shuts down SGLang engine and all station processes cleanly, freeing 100% of GPU VRAM.

Example:
  /opt/ora-build/envs/sglang/.venv/bin/python -m modal_dev.rl.rollout \\
      --checkpoint /vol/models/policy \\
      --task put_plastic_bottles_in_bin \\
      --seeds 0,1 --group-size 4 --num-stations 2 --max-chunks 64 \\
      --out-dir /tmp/rollout_batch
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import io
import json
import logging
import os
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import torch
import websockets
from PIL import Image

from ora.sim.abc.bottle_reward import TASK as BOTTLE_TASK
from scripts.real2sim.two_bottle_reward import TASK as YAM_TASK
from scripts.real2sim.roll_reward import TASK as ROLL_TASK
from scripts.real2sim.uncap_reward import TASK as UNCAP_TASK
from scripts.real2sim.cube_reward import TASK as CUBE_TASK
from scripts.real2sim.sponge_reward import TASK as SPONGE_TASK


from modal_dev.rl.types import (
    EpisodeTrajectory,
    TurnRecord,
    TurnSamplingMeta,
    unpack_visual_features,
)
from modal_dev.runtime import (
    OPT_ABC_RIGOR_DIR,
    OPT_ABC_SIM_VENV,
    WORKSPACE_DIR,
    build_station_env,
    wait_for_log_marker,
    wait_for_tcp,
)

YAM_ADAPTERS = {YAM_TASK: "yam_bottles", ROLL_TASK: "yam_roll_marker", UNCAP_TASK: "yam_uncap_sort", CUBE_TASK: "yam_cube_stack", SPONGE_TASK: "yam_sponge"}
logger = logging.getLogger("ora-rl-rollout")

REPO_ROOT = Path(__file__).resolve().parents[2]
JPEG_QUALITY = 85


# ---------------------------------------------------------------------------
# MsgPack <-> NumPy / Image helpers matching ora/playground/station_server.py
# ---------------------------------------------------------------------------
def _to_nd(arr: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(arr)
    return {
        "__ndarray__": True,
        "data": arr.tobytes(),
        "dtype": arr.dtype.str,
        "shape": list(arr.shape),
    }


def _from_nd(obj: Any) -> np.ndarray:
    if isinstance(obj, dict) and obj.get("__ndarray__"):
        return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"]).copy()
    return np.asarray(obj, dtype=np.float32)


def _decode_station_images(raw_images: list[Any]) -> tuple[np.ndarray, ...]:
    decoded: list[np.ndarray] = []
    for item in raw_images:
        if isinstance(item, dict) and item.get("__ndarray__"):
            arr = _from_nd(item).astype(np.uint8, copy=False)
        elif isinstance(item, (bytes, bytearray, memoryview)):
            with Image.open(io.BytesIO(bytes(item))) as img:
                arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        else:
            arr = np.asarray(item, dtype=np.uint8)
        decoded.append(arr)
    return tuple(decoded)


# ---------------------------------------------------------------------------
# Self-contained SGLang custom logit processor (exact Qwen35SglangProtocolCfg)
# ---------------------------------------------------------------------------
class RlProtocolLogitProcessor:
    """Apply `Qwen35SglangProtocolCfg` hard supports + per-slot temperature/top-k.

    Must remain self-contained (stdlib + torch imports inside `__call__`) so SGLang's
    scheduler subprocess can deserialize it via `dill` without extra module imports.

    SGLang invokes this processor BEFORE `log_softmax` and sampling with
    `temperature=1.0, top_k=-1, top_p=1.0`, so `meta_info["output_token_logprobs"]`
    equals the exact log-probabilities of the masked, temperature-scaled (and optional
    top-k truncated) sampling distribution used to draw every token.
    """

    def __call__(self, logits: torch.Tensor, custom_param_list: list[dict[str, Any]]) -> torch.Tensor:
        import builtins
        import json as _json

        import torch as _torch

        cache = builtins.__dict__.setdefault("_ora_rl_protocol_cache", {})
        rows: list[int] = []
        scales: list[float] = []
        topks: list[int] = []
        forced: list[tuple[int, int]] = []

        for i, params in enumerate(custom_param_list):
            key = params["one_model_protocol"]
            entry = cache.get((key, logits.device, logits.shape[-1]))
            if entry is None:
                p = _json.loads(key)
                slots = p["action_schedule"]
                text_vocab = p["text_vocabulary_size"]
                think = p["think_token_id"]
                stop = p["stop_token_id"]
                done = p["done_token_id"]
                route = [think, *slots[0]] + ([done] if done is not None else [])
                text = list(range(text_vocab)) + ([done] if done is not None and done >= text_vocab else [])
                # Row layout:
                #   0: route
                #   1: text
                #   2 .. n: action_schedule[1 .. n-1]
                #   n + 1: forced stop (<|im_end|>) after all n action slots
                supports = [route, text, *slots[1:], [stop]]
                table = _torch.ones(len(supports), logits.shape[-1], dtype=_torch.bool, device=logits.device)
                for r, ids in enumerate(supports):
                    table[r, _torch.tensor(ids, device=logits.device, dtype=_torch.long)] = False
                entry = (table, think, len(slots))
                cache[(key, logits.device, logits.shape[-1])] = entry

            table, think, n_slots = entry
            req = params["__req__"]
            out = list(req.output_ids)
            route_t, route_k, text_t, text_k, action_t, action_k = params["sampling"]
            force = params.get("force")

            if not out:
                if force is not None:
                    row, t, k = 0, 1.0, 0
                    forced.append((i, int(force)))
                else:
                    row, t, k = 0, float(route_t), int(route_k)
            elif out[0] == think:
                row, t, k = 1, float(text_t), int(text_k)
            else:
                slot_idx = len(out)
                if slot_idx < n_slots:
                    row, t, k = 1 + slot_idx, float(action_t), int(action_k)
                else:
                    row, t, k = n_slots + 1, 1.0, 1

            if t <= 0.0:
                t, k = 1.0, 1
            rows.append(row)
            scales.append(1.0 / t)
            topks.append(k if k > 0 else 0)

        m = len(rows)
        if logits.is_cuda:
            host = _torch.tensor([*rows, *scales, *topks], dtype=_torch.float32, pin_memory=True)
            dev = host.to(logits.device, non_blocking=True)
        else:
            dev = _torch.tensor([*rows, *scales, *topks], dtype=_torch.float32, device=logits.device)
        index = dev[:m].long()
        inv_t = dev[m : 2 * m]
        ks = dev[2 * m :].long()

        logits.masked_fill_(table.index_select(0, index), -_torch.inf)
        logits.mul_(inv_t[:, None])

        kmax = max(topks)
        if kmax > 0:
            top = logits.topk(kmax, dim=-1).values
            thr = top.gather(1, (ks.clamp(min=1) - 1)[:, None])
            thr = _torch.where(ks[:, None] > 0, thr, _torch.full_like(thr, -_torch.inf))
            logits.masked_fill_(logits < thr, -_torch.inf)

        for i, token_id in forced:
            logits[i].fill_(-_torch.inf)
            logits[i, token_id] = 0.0

        return logits

    @classmethod
    def to_str(cls) -> str:
        import dill

        return json.dumps({"callable": dill.dumps(cls, recurse=True, byref=False).hex()})


# ---------------------------------------------------------------------------
# On-policy SGLang streaming session (native 2-request flush + visual capture)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RolloutSamplingCfg:
    route_temperature: float = 0.6
    route_top_k: int = -1
    action_temperature: float = 0.6
    action_top_k: int = -1
    text_temperature: float = 0.2
    text_top_k: int = -1
    force_opening_reasoning: bool = True

    def as_list(self) -> list[float | int]:
        return [
            float(self.route_temperature),
            int(self.route_top_k),
            float(self.text_temperature),
            int(self.text_top_k),
            float(self.action_temperature),
            int(self.action_top_k),
        ]

    def to_turn_meta(self, *, forced_route_token_id: int | None = None) -> TurnSamplingMeta:
        return TurnSamplingMeta(
            route_temperature=self.route_temperature,
            route_top_k=self.route_top_k,
            action_temperature=self.action_temperature,
            action_top_k=self.action_top_k,
            text_temperature=self.text_temperature,
            text_top_k=self.text_top_k,
            forced_route_token_id=forced_route_token_id,
        )


def _extract_output_logprobs(out: dict[str, Any], expected_ids: list[int]) -> list[float]:
    meta = out.get("meta_info") or {}
    entries = meta.get("output_token_logprobs")
    if entries is None:
        raise RuntimeError("SGLang response missing meta_info['output_token_logprobs'] (return_logprob=True)")
    if len(entries) != len(expected_ids):
        raise RuntimeError(
            f"output_token_logprobs length ({len(entries)}) != output_ids length ({len(expected_ids)})"
        )
    logprobs: list[float] = []
    for idx, (entry, tok_id) in enumerate(zip(entries, expected_ids, strict=True)):
        lp = float(entry[0])
        logged_tok = int(entry[1])
        if logged_tok != tok_id:
            raise RuntimeError(
                f"Token mismatch in output_token_logprobs at pos {idx}: logged {logged_tok} != output {tok_id}"
            )
        if not np.isfinite(lp):
            raise RuntimeError(f"Non-finite logprob {lp} at pos {idx} (token {tok_id})")
        logprobs.append(lp)
    return logprobs


class RlEngineSession:
    """One episode's private stateful SGLang session with visual capture and exact logprobs."""

    def __init__(
        self,
        *,
        engine: Any,
        policy: Any,
        processor_str: str,
        session_id: str,
        policy_seed: int,
        sampling_cfg: RolloutSamplingCfg,
        max_context_tokens: int,
        max_text_tokens: int,
    ) -> None:
        self.engine = engine
        self.policy = policy
        self.protocol = policy.protocol
        self.protocol_json = self.protocol.model_dump_json()
        self.processor_str = processor_str
        self.session_id = session_id
        self.policy_seed = int(policy_seed)
        self.sampling_cfg = sampling_cfg
        self.max_context_tokens = int(max_context_tokens)
        self.max_text_tokens = int(max_text_tokens)

        self.n_slots = len(self.protocol.action_schedule)
        self.action_first = set(self.protocol.action_schedule[0])
        self.stop_ids = [self.protocol.stop_token_id] + (
            [self.protocol.done_token_id] if self.protocol.done_token_id is not None else []
        )

        self.resident_tokens = 0
        self.next_position = 0
        self.turn_idx = 0
        self.opened = False

    async def open(self) -> None:
        if self.opened:
            return
        from sglang.srt.managers.io_struct import OpenSessionReqInput

        await self.engine.tokenizer_manager.open_session(
            OpenSessionReqInput(
                session_id=self.session_id,
                capacity_of_str_len=1 << 30,
                streaming=True,
                attention_eviction=True,
            ),
            None,
        )
        self.opened = True

    async def close(self) -> None:
        if not self.opened:
            return
        from sglang.srt.managers.io_struct import CloseSessionReqInput

        self.opened = False
        try:
            await self.engine.tokenizer_manager.close_session(CloseSessionReqInput(session_id=self.session_id))
        except Exception as exc:
            logger.warning("Failed to close SGLang session %s cleanly: %s", self.session_id, exc)

    def _turn_seed(self) -> int:
        digest = hashlib.sha256(f"{self.policy_seed}:{self.turn_idx}".encode()).digest()
        return int.from_bytes(digest[:8], "little") % (1 << 63)

    async def step(self, prepared: Any, *, force_route: int | None = None) -> TurnRecord:
        """Run one turn: Request 1 (sample + visual capture + logprobs) -> Request 2 (flush + eviction)."""
        await self.open()
        ids: list[int] = [int(x) for x in prepared.input_ids.tolist()]
        positions_t = prepared.position_ids.reshape(3, -1).long() + self.next_position
        positions_np = positions_t.cpu().numpy().astype(np.int64, copy=True)

        resident_before = self.resident_tokens
        available = self.max_context_tokens - resident_before - len(ids)
        # Need room for action slots + stop + newline (minimum n_slots + 2)
        if available < self.n_slots + 3:
            raise RuntimeError("context budget exhausted")

        max_new = min(self.max_text_tokens, available - 2)
        if max_new < self.n_slots + 1:
            raise RuntimeError("context budget exhausted")

        sampling_params: dict[str, Any] = {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_new_tokens": max_new,
            "stop_token_ids": self.stop_ids,
            "stop_token_ids_only": True,
            "ignore_eos": False,
            "no_stop_trim": True,
            "sampling_seed": self._turn_seed(),
            "custom_params": {
                "one_model_protocol": self.protocol_json,
                "sampling": self.sampling_cfg.as_list(),
                "force": force_route,
            },
        }

        images = None
        if prepared.pixel_values is not None:
            images = [
                {
                    "format": "processor_output",
                    "input_ids": ids,
                    "pixel_values": prepared.pixel_values,
                    "image_grid_thw": prepared.image_grid_thw,
                }
            ]

        n_img_tokens = sum(1 for tok in ids if tok == self.policy.image_token_id)
        out = await self.engine.async_generate(
            rid=f"{self.session_id}:t{self.turn_idx}:gen",
            input_ids=ids,
            sampling_params=sampling_params,
            image_data=images,
            return_logprob=True,
            session_params={
                "id": self.session_id,
                "mrope_positions": positions_np.tolist(),
                "capture_visual_features": n_img_tokens > 0,
                "evict_attention_to": None,
            },
            custom_logit_processor=self.processor_str,
        )

        meta = out.get("meta_info") or {}
        finish_type = (meta.get("finish_reason") or {}).get("type")
        raw_out = [int(x) for x in (out.get("output_ids") or ())]
        if finish_type not in ("stop", "length") or not raw_out:
            raise RuntimeError(f"SGLang generation failed on turn {self.turn_idx}: {meta.get('finish_reason')}")

        raw_logprobs = _extract_output_logprobs(out, raw_out)
        visual_features = unpack_visual_features(
            meta.get("one_model_visual_features"),
            expected_rows=n_img_tokens,
            hidden_size=self.policy.hidden_size,
        )

        stop_id = self.protocol.stop_token_id
        done_id = self.protocol.done_token_id
        newline_id = self.policy.newline_token_id
        max_input_pos = int(positions_np.max()) if positions_np.size else (self.next_position - 1)

        # Classify turn and prepare native Request 2 prefill-only flush
        flush_ids: list[int] = []
        evict_to: int | None = None

        if force_route is None and raw_out[0] in self.action_first:
            if len(raw_out) != self.n_slots + 1 or raw_out[-1] != stop_id:
                raise RuntimeError(
                    f"Action turn expected {self.n_slots} slots + stop ({stop_id}), got len={len(raw_out)}, "
                    f"last={raw_out[-1]}"
                )
            kind = "action"
            evicted = True
            generated_ids = raw_out[: self.n_slots]
            old_logprobs = raw_logprobs[: self.n_slots]
            policy_mask = [True] * self.n_slots
            forced_suffix_ids = [stop_id, newline_id]
            # raw_out[-1] == stop_id is pending unconsumed in SGLang; flush appends newline_id & evicts to R.
            flush_ids = [newline_id]
            evict_to = resident_before
            resident_after = resident_before
            next_pos_after = self.next_position
        elif done_id is not None and raw_out[-1] == done_id:
            kind = "done"
            evicted = False
            generated_ids = raw_out
            old_logprobs = raw_logprobs
            policy_mask = (
                [False] + [True] * (len(raw_out) - 1) if force_route is not None else [True] * len(raw_out)
            )
            forced_suffix_ids = []
            flush_ids = []
            resident_after = resident_before + len(ids) + len(raw_out)
            next_pos_after = max_input_pos + 1 + len(raw_out)
        elif raw_out[-1] == stop_id:
            kind = "text"
            evicted = False
            generated_ids = raw_out
            old_logprobs = raw_logprobs
            policy_mask = (
                [False] + [True] * (len(raw_out) - 1) if force_route is not None else [True] * len(raw_out)
            )
            forced_suffix_ids = [newline_id]
            flush_ids = [newline_id]
            evict_to = None
            resident_after = resident_before + len(ids) + len(raw_out) + len(flush_ids)
            next_pos_after = max_input_pos + 1 + len(raw_out) + len(flush_ids)
        else:
            kind = "truncated"
            evicted = False
            generated_ids = raw_out
            old_logprobs = raw_logprobs
            policy_mask = (
                [False] + [True] * (len(raw_out) - 1) if force_route is not None else [True] * len(raw_out)
            )
            forced_suffix_ids = [stop_id, newline_id]
            flush_ids = [stop_id, newline_id]
            evict_to = None
            resident_after = resident_before + len(ids) + len(raw_out) + len(flush_ids)
            next_pos_after = max_input_pos + 1 + len(raw_out) + len(flush_ids)

        if flush_ids:
            flush_start_pos = max_input_pos + 1 + len(raw_out)
            flush_positions = [[flush_start_pos + i for i in range(len(flush_ids))] for _ in range(3)]
            flush_out = await self.engine.async_generate(
                rid=f"{self.session_id}:t{self.turn_idx}:flush",
                input_ids=flush_ids,
                sampling_params={"max_new_tokens": 0},
                return_logprob=False,
                session_params={
                    "id": self.session_id,
                    "mrope_positions": flush_positions,
                    "capture_visual_features": False,
                    "evict_attention_to": evict_to,
                },
            )
            flush_finish = ((flush_out.get("meta_info") or {}).get("finish_reason") or {}).get("type")
            if flush_finish == "abort":
                raise RuntimeError(
                    f"SGLang flush aborted on turn {self.turn_idx}: {flush_out.get('meta_info')}"
                )

        record = TurnRecord(
            turn_idx=self.turn_idx,
            kind=kind,
            evicted=evicted,
            input_ids=ids,
            position_ids=positions_np,
            generated_ids=generated_ids,
            forced_suffix_ids=forced_suffix_ids,
            old_logprobs=old_logprobs,
            policy_token_mask=policy_mask,
            visual_features=visual_features,
            sampling=self.sampling_cfg.to_turn_meta(forced_route_token_id=force_route),
            resident_before=resident_before,
            resident_after=resident_after,
            step_metrics={},
        )

        self.resident_tokens = resident_after
        self.next_position = next_pos_after
        self.turn_idx += 1
        return record


# ---------------------------------------------------------------------------
# Headless ABC-Sim station process manager
# ---------------------------------------------------------------------------
def _find_free_ports(count: int, base_port: int = 8850) -> list[int]:
    ports: list[int] = []
    candidate = base_port
    while len(ports) < count:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", candidate))
                ports.append(candidate)
            except OSError:
                pass
        candidate += 2
    return ports


class StationPool:
    """Manages N headless `ora/playground/station_server.py` subprocesses."""

    def __init__(
        self,
        *,
        num_stations: int,
        task: str,
        log_dir: Path,
        base_port: int = 8850,
        gpu_index: int = 0,
    ) -> None:
        self.num_stations = int(num_stations)
        self.task = task
        self.log_dir = log_dir
        self.base_port = int(base_port)
        self.gpu_index = int(gpu_index)
        self.ports: list[int] = []
        self._procs: list[subprocess.Popen] = []
        self._files: list[Any] = []

    def _build_station_env(self, ws: Path, abc_rigor: str) -> dict[str, str]:
        """Build a clean environment for abc-sim station subprocesses (CPU OSMesa by default)."""
        return build_station_env(ws=ws, abc_rigor=abc_rigor, gpu_index=self.gpu_index)

    def start(self) -> list[int]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ws = Path(WORKSPACE_DIR) if (Path(WORKSPACE_DIR) / "ora/playground/station_server.py").is_file() else REPO_ROOT
        abc_py = os.environ.get("ABC_SIM_PYTHON", f"{OPT_ABC_SIM_VENV}/bin/python")
        abc_rigor = OPT_ABC_RIGOR_DIR if Path(OPT_ABC_RIGOR_DIR).is_dir() else str(ws / "ora/external/abc-rigor")
        sim_env = self._build_station_env(ws, abc_rigor)
        sim_env["ORA_SETTLED_BOTTLES"] = "1"

        if self.task not in YAM_ADAPTERS:
            # Ensure mjshare scene cache is built once before stations start.
            subprocess.run(
                [
                    abc_py,
                    "-c",
                    f"import sys; sys.path.insert(0, {str(ws / 'ora/playground/stations')!r}); "
                    "import scene_cache; scene_cache._share()",
                ],
                cwd=ws,
                env=sim_env,
                check=True,
            )

        self.ports = _find_free_ports(self.num_stations, base_port=self.base_port)
        fail_patterns = (
            ("OpenGL error 0x507", 3),
            ("GL_CONTEXT_LOST", 1),
            ("EGL_BAD_CONTEXT", 3),
        )
        station_gl = sim_env["MUJOCO_GL"]
        logger.info(
            "Starting %d ABC-Sim station(s) sequentially (MUJOCO_GL=%s) on ports %s ...",
            self.num_stations,
            station_gl,
            self.ports,
        )
        for idx, sport in enumerate(self.ports):
            slog = self.log_dir / f"station-{idx}.log"
            sf = slog.open("w")
            self._files.append(sf)
            proc = subprocess.Popen(
                [
                    abc_py,
                    str(ws / "ora/playground/station_server.py"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(sport),
                    "--no-view",
                    "--variant",
                    "abc_crank",
                    "--adapter",
                    YAM_ADAPTERS.get(self.task, "abc_da"),
                    "--task",
                    self.task,
                    "--seed",
                    "0",
                    "--preset",
                    "abc-sim",
                ],
                cwd=ws,
                env=sim_env,
                stdout=sf,
                stderr=subprocess.STDOUT,
            )
            self._procs.append(proc)
            # Wait for each station's EGL context to stabilize before spawning the next,
            # avoiding concurrent gVisor sentry EGL context-switch contention (NVRM Xid 109).
            wait_for_log_marker(
                slog,
                "STATION_READY",
                timeout_s=90.0,
                proc=proc,
                name=f"station-{idx}",
                fail_patterns=fail_patterns,
            )
            wait_for_tcp("127.0.0.1", sport, timeout_s=30.0, proc=proc, name=f"station-{idx}")
            logger.info("Station %d/%d ready on 127.0.0.1:%d", idx + 1, self.num_stations, sport)
            if idx + 1 < self.num_stations:
                time.sleep(0.25 if station_gl == "osmesa" else 1.0)
        logger.info("All %d ABC-Sim station(s) ready.", self.num_stations)
        return self.ports

    def stop(self) -> None:
        for proc in reversed(self._procs):
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic() + 10.0
        for proc in reversed(self._procs):
            rem = max(0.1, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._procs.clear()
        for f in self._files:
            try:
                f.close()
            except Exception:
                pass
        self._files.clear()


# ---------------------------------------------------------------------------
# Sustained stop-on-success tracker (prevents transient triggers & drain overwrites)
# ---------------------------------------------------------------------------
@dataclass
class StopOnSuccessTracker:
    """Require sustained `success=True` across consecutive chunks and preserve snapshot across drain."""

    enabled: bool = False
    hold_chunks: int = 5
    streak: int = 0
    triggered: bool = False
    success_metrics: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.hold_chunks = max(1, int(self.hold_chunks))

    def observe(self, clean_metrics: dict[str, Any]) -> bool:
        """Record one executed chunk's metrics. Returns True on the exact chunk that triggers drain."""
        if not self.enabled or self.triggered:
            return False
        if bool(clean_metrics.get("success")):
            self.streak += 1
            if self.streak >= self.hold_chunks:
                self.triggered = True
                self.success_metrics = dict(clean_metrics)
                return True
        else:
            self.streak = 0
        return False

    def resolve_final_metrics(self, latest_metrics: dict[str, Any]) -> dict[str, Any]:
        """Keep the snapshotted success metrics when triggered; ignore trailing drained chunks."""
        if self.triggered and self.success_metrics is not None:
            return dict(self.success_metrics)
        return dict(latest_metrics)

    def resolve_success(self, final_metrics: dict[str, Any], termination_reason: str) -> bool:
        """Compute final episode success without allowing drained chunks to clear a triggered stop."""
        return (self.triggered or bool(final_metrics.get("success"))) and termination_reason != "token_limit"


# ---------------------------------------------------------------------------
# Single-episode on-policy rollout over WebSocket station + in-process SGLang
# ---------------------------------------------------------------------------
async def run_episode(
    *,
    station_port: int,
    engine: Any,
    policy: Any,
    processor_str: str,
    task: str,
    seed: int,
    rollout_idx: int,
    policy_seed: int,
    max_chunks: int,
    sampling_cfg: RolloutSamplingCfg,
    max_context_tokens: int,
    max_text_tokens: int,
    stop_on_success: bool = False,
    success_hold_chunks: int = 5,
    max_reasoning_per_chunk: int = 4,
    request_timeout: float = 180.0,
    prepare_lock: asyncio.Lock | None = None,
) -> EpisodeTrajectory:
    from ora.inference.streaming.backend import StreamingObservation
    from ora.sim.abc.tasks.eval_defaults import resolve_prompt

    t_start = time.monotonic()
    live = None
    if task == SPONGE_TASK and os.getenv("ORA_SPONGE_LIVE") and os.getenv("ORA_BOTTLE_TRACES"):
        live = Path(os.environ["ORA_BOTTLE_TRACES"]).parent / "live"
        live.mkdir(exist_ok=True)
        live = live / f"{seed}-{rollout_idx}"

    def publish(chunks, metrics, status):
        if live is None:
            return
        data = dict(seed=seed, attempt=rollout_idx, chunks=chunks, seconds=round(time.monotonic()-t_start, 2),
                    score=metrics.get("reward", 0), balls=metrics.get("balls_inside", 0),
                    success=bool(metrics.get("success")), status=status, trace=metrics.get("trace"))
        live.with_suffix(".tmp").write_text(json.dumps(data))
        live.with_suffix(".tmp").replace(live.with_suffix(".json"))

    publish(0, {}, "running")
    sid = f"rl-{task[:18]}-s{seed}-r{rollout_idx}-{uuid.uuid4().hex[:6]}"
    session = RlEngineSession(
        engine=engine,
        policy=policy,
        processor_str=processor_str,
        session_id=sid,
        policy_seed=policy_seed,
        sampling_cfg=sampling_cfg,
        max_context_tokens=max_context_tokens,
        max_text_tokens=max_text_tokens,
    )

    turns: list[TurnRecord] = []
    action_turns_by_pilot_id: dict[str, TurnRecord] = {}
    final_metrics: dict[str, Any] = {}
    termination_reason = "chunk_budget"
    chunks_done = 0
    prompt = ""
    stop_tracker = StopOnSuccessTracker(enabled=stop_on_success, hold_chunks=success_hold_chunks)

    try:
        async with websockets.connect(
            f"ws://127.0.0.1:{station_port}/", max_size=None, ping_timeout=request_timeout
        ) as st:
            hello = msgpack.unpackb(await asyncio.wait_for(st.recv(), request_timeout))

            async def call(msg: dict[str, Any]) -> dict[str, Any]:
                await st.send(msgpack.packb(msg))
                while True:
                    reply = msgpack.unpackb(await asyncio.wait_for(st.recv(), request_timeout))
                    if reply.get("type") == "reply" and reply.get("id") == msg["id"]:
                        if reply.get("error"):
                            raise RuntimeError(f"Station error: {reply['error']}")
                        return reply

            plain_bg = ("studio", "white")
            if hello.get("backgrounds") and (hello.get("room"), hello.get("table")) != plain_bg:
                await call({"type": "background", "id": "bg", "room": plain_bg[0], "table": plain_bg[1]})

            reset_info = await call({"type": "reset", "id": "reset", "seed": seed, "task": task})
            prompt = resolve_prompt(task, reset_info.get("prompt") or "")
            cap = await call({"type": "capture", "id": "c0", "quality": JPEG_QUALITY})

            obs_seq = 0
            chunks_sent = 0

            async def plan_next_action(capture_msg: dict[str, Any]) -> tuple[np.ndarray, TurnRecord] | None:
                nonlocal obs_seq, termination_reason
                images = _decode_station_images(capture_msg["images"])
                if live is not None and chunks_done % 6 == 0:
                    preview = Image.fromarray(images[0]).resize((480, 270))
                    preview.save(live.with_suffix(".part"), "JPEG", quality=82)
                    live.with_suffix(".part").replace(live.with_suffix(".jpg"))
                state = _from_nd(capture_msg["state"]).astype(np.float32, copy=False)

                reasoning_streak = 0
                while True:
                    obs = StreamingObservation(
                        observation_seq=obs_seq,
                        capture_time_ns=time.time_ns(),
                        deadline_budget_ms=2000.0,
                        images=images,
                        state=state,
                    )
                    obs_seq += 1
                    is_opening = session.turn_idx == 0
                    turn_prompt = prompt if is_opening else None
                    if prepare_lock is not None:
                        async with prepare_lock:
                            prepared = await asyncio.to_thread(policy.prepare_gpu, obs, turn_prompt)
                    else:
                        prepared = await asyncio.to_thread(policy.prepare_gpu, obs, turn_prompt)
                    force_route = (
                        policy.protocol.think_token_id
                        if is_opening and sampling_cfg.force_opening_reasoning
                        else None
                    )
                    try:
                        record = await session.step(prepared, force_route=force_route)
                    except RuntimeError as exc:
                        if "context budget exhausted" in str(exc):
                            termination_reason = "token_limit"
                            return None
                        raise

                    turns.append(record)
                    if record.kind == "done":
                        termination_reason = "task_done"
                        return None
                    if record.kind == "action":
                        actions = await asyncio.to_thread(policy.decode, record.generated_ids)
                        return actions, record

                    # text / truncated: repeat reasoning observation on the same capture frame
                    reasoning_streak += 1
                    if reasoning_streak >= max_reasoning_per_chunk:
                        # Prevent degenerate infinite reasoning loop without acting
                        termination_reason = "reasoning_loop_limit"
                        return None

            async def send_execute(actions: np.ndarray, action_record: TurnRecord) -> None:
                nonlocal chunks_sent
                pilot_id = f"pilot-{chunks_sent}"
                action_turns_by_pilot_id[pilot_id] = action_record
                is_last = chunks_sent == max_chunks - 1
                msg: dict[str, Any] = {
                    "type": "execute",
                    "id": pilot_id,
                    "actions": _to_nd(np.asarray(actions, dtype=np.float32)),
                    "speed": 1.0,
                }
                if is_last or task in YAM_ADAPTERS:
                    msg["capture"] = JPEG_QUALITY
                else:
                    msg["pipeline"] = JPEG_QUALITY
                await st.send(msgpack.packb(msg))
                chunks_sent += 1

            planned = await plan_next_action(cap)
            if planned is not None:
                await send_execute(*planned)

            draining = False
            while chunks_done < chunks_sent:
                msg = msgpack.unpackb(await asyncio.wait_for(st.recv(), request_timeout))
                mtype = msg.get("type")
                if mtype == "capture" and not draining and chunks_sent < max_chunks and termination_reason == "chunk_budget":
                    planned = await plan_next_action(msg)
                    if planned is None:
                        draining = True
                        await st.send(msgpack.packb({"type": "drain", "id": "drain"}))
                    else:
                        await send_execute(*planned)
                elif mtype == "reply" and str(msg.get("id", "")).startswith("pilot-"):
                    if msg.get("error"):
                        raise RuntimeError(f"Station execute error: {msg['error']}")
                    chunks_done += 1
                    m = msg.get("metrics") or msg.get("exec_metrics") or {}
                    clean_m = {k: v for k, v in m.items() if not isinstance(v, (list, dict))}
                    if not stop_tracker.triggered:
                        final_metrics = clean_m
                    if chunks_done % 6 == 0:
                        publish(chunks_done, clean_m, "running")
                    if "settled_bottles" in clean_m and chunks_done % 50 == 0:
                        logger.info("%s chunk=%d settled=%d reward=%s", sid, chunks_done, clean_m["settled_bottles"], clean_m.get("reward"))
                    rec = action_turns_by_pilot_id.get(str(msg["id"]))
                    if rec is not None:
                        rec.step_metrics = dict(clean_m)
                    if task in (UNCAP_TASK, CUBE_TASK, SPONGE_TASK) and clean_m.get("arm_clearance_stop") and not draining:
                        termination_reason = "arm_clearance"
                        draining = True
                        await st.send(msgpack.packb({"type": "drain", "id": "drain"}))
                    elif not draining and stop_tracker.observe(clean_m):
                        termination_reason = "success"
                        draining = True
                        final_metrics = stop_tracker.resolve_final_metrics(clean_m)
                        await st.send(msgpack.packb({"type": "drain", "id": "drain"}))

                    # Match the 4090 evaluator: plan from the post-action state with no pipeline delay.
                    elif task in YAM_ADAPTERS and chunks_sent < max_chunks and not draining:
                        planned = await plan_next_action(msg)
                        if planned is not None:
                            await send_execute(*planned)

            if not final_metrics:
                cf = await call({"type": "capture", "id": "cf", "quality": 50})
                m = cf.get("metrics") or {}
                final_metrics = {k: v for k, v in m.items() if not isinstance(v, (list, dict))}
    finally:
        await session.close()

    final_metrics = stop_tracker.resolve_final_metrics(final_metrics)
    success = stop_tracker.resolve_success(final_metrics, termination_reason)
    if task in (BOTTLE_TASK, YAM_TASK) and "settled_bottles" not in final_metrics:
        raise RuntimeError("Missing per-bottle dwell metrics from the simulation station")
    if task in (ROLL_TASK, UNCAP_TASK, CUBE_TASK, SPONGE_TASK) or "settled_bottles" in final_metrics:
        reward = float(final_metrics["reward"])
    else:
        reward = 1.0 if success else 0.0
    elapsed = time.monotonic() - t_start

    traj = EpisodeTrajectory(
        task=task,
        seed=seed,
        rollout_idx=rollout_idx,
        policy_seed=policy_seed,
        prompt=prompt,
        success=success,
        reward=reward,
        num_chunks=chunks_done,
        termination_reason=termination_reason,
        image_token_id=policy.image_token_id,
        hidden_size=policy.hidden_size,
        checkpoint=str(policy.checkpoint),
        protocol_json=policy.protocol.model_dump_json(),
        turns=turns,
        metrics=final_metrics,
        elapsed_seconds=round(elapsed, 3),
    )
    traj.validate()
    publish(chunks_done, dict(final_metrics, success=success), termination_reason)
    return traj


# ---------------------------------------------------------------------------
# Engine setup & concurrent batch collection
# ---------------------------------------------------------------------------
def _configure_single_gpu_env() -> Path:
    init_file = Path(os.environ.get("TMPDIR", "/tmp")) / f"ora-rl-sglang-dist-{os.getpid()}"
    init_file.unlink(missing_ok=True)
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE"] = f"file://{init_file}"
    os.environ["SGLANG_HOST_IP"] = "127.0.0.1"
    os.environ["HOST_IP"] = "127.0.0.1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    os.environ["TP_SOCKET_IFNAME"] = "lo"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    return init_file


def _load_policy_cls():
    serve_dir = str(REPO_ROOT / "serving" / "sglang")
    if serve_dir not in sys.path:
        sys.path.insert(0, serve_dir)
    from serve import Policy  # type: ignore[import-not-found]

    return Policy


def build_sglang_engine(
    checkpoint: Path,
    *,
    num_stations: int,
    max_context_tokens: int,
    mem_fraction: float,
    chunked_prefill_size: int = 16384,
    random_seed: int = 970,
):
    from sglang import Engine

    from ora.rl.rollout.sglang_serving import (
        _ENGINE_CONTEXT_HEADROOM,
        SglangOutputIpcCfg,
        SglangServingCfg,
        validate_serving_runtime,
    )

    validate_serving_runtime()
    backend = os.environ.get("OMNI_ATTENTION_BACKEND") or "fa3"
    max_running = max(1, int(num_stations))
    cfg = SglangServingCfg(
        max_context_tokens=max_context_tokens,
        max_total_tokens=(max_context_tokens + _ENGINE_CONTEXT_HEADROOM) * max_running,
        max_running_requests=max_running,
        mem_fraction_static=mem_fraction,
        chunked_prefill_size=chunked_prefill_size,
        decode_cuda_graphs=True,
        prefill_cuda_graph_sizes=(),
        output_ipc=SglangOutputIpcCfg(),
        attention_backend=backend,
        random_seed=random_seed,
    )
    settings = cfg.engine_settings(checkpoint)
    settings["mm_feature_transport"] = "cuda_ipc"
    logger.info(
        "Launching patched SGLang Engine (BF16, max_running=%d, max_ctx=%d, mem_frac=%.2f, attn=%s) from %s ...",
        max_running,
        max_context_tokens,
        mem_fraction,
        backend,
        checkpoint,
    )
    return Engine(**settings)


def collect_rollout_batch(args: argparse.Namespace) -> dict[str, Any]:
    """Collect a batch of on-policy trajectories synchronously around SGLang's event loop.

    `sglang.Engine(**settings)` initializes its own `engine.loop` / `tokenizer_manager` and
    must be constructed outside any running asyncio loop; episode workers then run on
    `engine.loop` (matching `ora/inference/qwen3_5_sglang_chat.py`).
    """
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "_station_logs"

    seeds = _parse_seeds(args.seeds)
    tasks = _parse_tasks(getattr(args, "tasks", None), getattr(args, "task", None))
    if set(tasks).intersection(YAM_ADAPTERS) and len(tasks) > 1:
        raise ValueError("Run the YAM simulator separately from ABC tasks")
    sampling_cfg = RolloutSamplingCfg(
        route_temperature=args.route_temperature,
        route_top_k=args.route_top_k,
        action_temperature=args.action_temperature,
        action_top_k=args.action_top_k,
        text_temperature=args.text_temperature,
        text_top_k=args.text_top_k,
        force_opening_reasoning=args.force_opening_reasoning,
    )

    jobs: list[dict[str, Any]] = []
    ep_counter = 0
    for task_idx, task_name in enumerate(tasks):
        for seed in seeds:
            for rollout_idx in range(args.group_size):
                policy_seed = int(args.seed_offset) + task_idx * 100_000 + int(seed) * 1000 + rollout_idx + 1
                jobs.append(
                    {
                        "ep_idx": ep_counter,
                        "task": task_name,
                        "seed": int(seed),
                        "rollout_idx": rollout_idx,
                        "policy_seed": policy_seed,
                    }
                )
                ep_counter += 1

    num_stations = min(max(1, args.num_stations), len(jobs))
    init_file: Path | None = None

    station_pool = StationPool(
        num_stations=num_stations,
        task=tasks[0],
        log_dir=log_dir,
        base_port=args.station_base_port,
        gpu_index=args.gpu_index,
    )
    engine = None
    t_batch = time.monotonic()

    try:
        # Start EGL stations cleanly BEFORE configuring SGLang env or initializing any CUDA context in this process.
        ports = station_pool.start()
        init_file = _configure_single_gpu_env()
        Policy = _load_policy_cls()
        policy = Policy(checkpoint, max_input_tokens=args.max_context_tokens)
        engine = build_sglang_engine(
            checkpoint,
            num_stations=num_stations,
            max_context_tokens=args.max_context_tokens,
            mem_fraction=args.mem_fraction,
            chunked_prefill_size=args.chunked_prefill,
        )
        processor_str = RlProtocolLogitProcessor.to_str()
        episodes_meta: list[dict[str, Any]] = []

        async def _run_workers() -> None:
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            # Spread the first wave across scenes, keeping group and policy seeds intact.
            order = sorted(jobs, key=lambda job: job["rollout_idx"]) if tasks == [SPONGE_TASK] else jobs
            for job in order:
                queue.put_nowait(job)
            prepare_lock = asyncio.Lock()

            async def worker(sport: int) -> None:
                while True:
                    try:
                        job = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        traj = await run_episode(
                            station_port=sport,
                            engine=engine,
                            policy=policy,
                            processor_str=processor_str,
                            task=job["task"],
                            seed=job["seed"],
                            rollout_idx=job["rollout_idx"],
                            policy_seed=job["policy_seed"],
                            max_chunks=args.max_chunks,
                            sampling_cfg=sampling_cfg,
                            max_context_tokens=args.max_context_tokens,
                            max_text_tokens=args.max_text_tokens,
                            stop_on_success=args.stop_on_success,
                            success_hold_chunks=getattr(args, "success_hold_chunks", 5),
                            prepare_lock=prepare_lock,
                        )
                        ep_path = out_dir / f"ep_{job['ep_idx']:04d}.pt"
                        traj.save(ep_path)
                        episodes_meta.append(
                            {
                                "ep_idx": job["ep_idx"],
                                "file": ep_path.name,
                                "task": traj.task,
                                "seed": traj.seed,
                                "rollout_idx": traj.rollout_idx,
                                "policy_seed": traj.policy_seed,
                                "success": traj.success,
                                "reward": traj.reward,
                                "num_chunks": traj.num_chunks,
                                "num_turns": len(traj.turns),
                                "peak_context_tokens": max(
                                    (t.resident_before + len(t.full_input_ids()) for t in traj.turns), default=0
                                ),
                                "num_policy_tokens": traj.num_policy_tokens,
                                "termination_reason": traj.termination_reason,
                                "elapsed_seconds": traj.elapsed_seconds,
                                "metrics": traj.metrics,
                            }
                        )
                        logger.info(
                            "[ep %04d] task=%s seed=%d r=%d success=%s reward=%.2f chunks=%d turns=%d "
                            "policy_toks=%d reason=%s (%.1fs)",
                            job["ep_idx"],
                            traj.task,
                            traj.seed,
                            traj.rollout_idx,
                            traj.success,
                            traj.reward,
                            traj.num_chunks,
                            len(traj.turns),
                            traj.num_policy_tokens,
                            traj.termination_reason,
                            traj.elapsed_seconds,
                        )
                    finally:
                        queue.task_done()

            await asyncio.gather(*(worker(p) for p in ports))

        engine_loop = getattr(engine, "loop", None)
        if engine_loop is not None:
            engine_loop.run_until_complete(_run_workers())
        else:
            local_loop = asyncio.new_event_loop()
            try:
                local_loop.run_until_complete(_run_workers())
            finally:
                local_loop.close()

        episodes_meta.sort(key=lambda e: e["ep_idx"])
        n_eps = len(episodes_meta)
        n_success = sum(1 for e in episodes_meta if e["success"])
        mean_reward = float(np.mean([e["reward"] for e in episodes_meta])) if n_eps else 0.0
        mean_chunks = float(np.mean([e["num_chunks"] for e in episodes_meta])) if n_eps else 0.0
        per_task: dict[str, dict[str, Any]] = {}
        for task_name in tasks:
            t_eps = [e for e in episodes_meta if e["task"] == task_name]
            t_succ = sum(1 for e in t_eps if e["success"])
            per_task[task_name] = {
                "episodes": len(t_eps),
                "num_success": t_succ,
                "success_rate": round(t_succ / max(1, len(t_eps)), 4),
                "mean_reward": round(float(np.mean([e["reward"] for e in t_eps])), 4) if t_eps else 0.0,
                "mean_chunks": round(float(np.mean([e["num_chunks"] for e in t_eps])), 2) if t_eps else 0.0,
            }
        summary = {
            "checkpoint": str(checkpoint),
            "task": tasks[0],
            "tasks": tasks,
            "seeds": seeds,
            "group_size": int(args.group_size),
            "max_context_tokens": args.max_context_tokens,
            "peak_context_tokens": max((e["peak_context_tokens"] for e in episodes_meta), default=0),
            "num_episodes": n_eps,
            "num_success": n_success,
            "success_rate": round(n_success / max(1, n_eps), 4),
            "mean_reward": round(mean_reward, 4),
            "mean_chunks": round(mean_chunks, 2),
            "per_task": per_task,
            "wall_seconds": round(time.monotonic() - t_batch, 2),
            "sampling": sampling_cfg.to_turn_meta().to_dict(),
            "episodes": episodes_meta,
        }
        summary_path = out_dir / "batch_summary.json"
        tmp_summary = summary_path.with_suffix(".json.tmp")
        tmp_summary.write_text(json.dumps(summary, indent=2) + "\n")
        os.replace(tmp_summary, summary_path)
        per_task_str = ", ".join(
            f"{t}={m['num_success']}/{m['episodes']} ({100.0 * m['success_rate']:.0f}%)"
            for t, m in per_task.items()
        )
        logger.info(
            "Batch complete: %d/%d success (%.1f%%) [%s], mean_chunks=%.1f, wall=%.1fs -> %s",
            n_success,
            n_eps,
            100.0 * summary["success_rate"],
            per_task_str,
            mean_chunks,
            summary["wall_seconds"],
            out_dir,
        )
        return summary
    finally:
        if engine is not None:
            try:
                engine.shutdown()
            except Exception as exc:
                logger.warning("SGLang engine.shutdown() raised: %s", exc)
        station_pool.stop()
        if init_file is not None:
            init_file.unlink(missing_ok=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _parse_tasks(tasks_spec: str | None, single_task: str | None = None) -> list[str]:
    raw = tasks_spec if tasks_spec and tasks_spec.strip() else single_task
    if not raw or not raw.strip():
        raise ValueError("Specify at least one task via --tasks or --task")
    tasks = list(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))
    if not tasks:
        raise ValueError(f"No valid tasks parsed from {raw!r}")
    return tasks


def _parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f"No valid seeds parsed from {spec!r}")
    return seeds


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="BF16 Ora checkpoint directory.")
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated ABC-Sim task names (e.g. 'load_plates_into_dish_rack,hang_mug_on_mug_rack').",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Single-task alias for --tasks (e.g. put_plastic_bottles_in_bin).",
    )
    parser.add_argument("--seeds", type=str, default="0", help="Comma list or ranges of env seeds (e.g. '0,1' or '0-3').")
    parser.add_argument("--group-size", type=int, default=8, help="Rollouts (G) collected per seed.")
    parser.add_argument("--num-stations", type=int, default=4, help="Concurrent headless ABC-Sim stations.")
    parser.add_argument("--max-chunks", type=int, default=250, help="Max action chunks per episode.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for ep_XXXX.pt + batch_summary.json.")
    parser.add_argument("--action-temperature", type=float, default=0.6, help="Sampling temperature for action slots.")
    parser.add_argument("--action-top-k", type=int, default=-1, help="Optional top-k for action slots (<=0 disables).")
    parser.add_argument("--text-temperature", type=float, default=0.2, help="Sampling temperature for reasoning text.")
    parser.add_argument("--text-top-k", type=int, default=-1, help="Optional top-k for reasoning text (<=0 disables).")
    parser.add_argument("--route-temperature", type=float, default=0.6, help="Sampling temperature for unforced route token.")
    parser.add_argument("--route-top-k", type=int, default=-1, help="Optional top-k for route token (<=0 disables).")
    parser.add_argument(
        "--force-opening-reasoning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force opening turn route token to <think> (matches TRT/SGLang eval contract).",
    )
    parser.add_argument(
        "--stop-on-success",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drain and end episode early once simulator sustains success=True for --success-hold-chunks chunks.",
    )
    parser.add_argument(
        "--success-hold-chunks",
        type=int,
        default=5,
        help="Consecutive chunks with success=True required before --stop-on-success triggers drain.",
    )
    parser.add_argument("--max-context-tokens", type=int, default=65536, help="Per-session resident attention context.")
    parser.add_argument("--max-text-tokens", type=int, default=512, help="Max generated tokens per reasoning turn.")
    parser.add_argument("--mem-fraction", type=float, default=0.78, help="SGLang mem_fraction_static.")
    parser.add_argument("--chunked-prefill", type=int, default=16384, help="SGLang chunked_prefill_size.")
    parser.add_argument("--station-base-port", type=int, default=8850, help="Starting loopback port for station servers.")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index for SGLang & EGL stations.")
    parser.add_argument("--seed-offset", type=int, default=0, help="Base offset added to policy seeds (vary per RL iter).")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not (args.tasks and args.tasks.strip()) and not (args.task and args.task.strip()):
        parser.error("Provide --tasks (comma-separated) or --task")
    collect_rollout_batch(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

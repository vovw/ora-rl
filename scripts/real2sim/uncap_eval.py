"""Resumable Ora evaluation on 50 guarded MuJoCo layouts."""

import asyncio
import csv
import fcntl
import io
import json
import os
import subprocess
import time
from pathlib import Path
from scripts.real2sim.rig_config import ssh_host
from types import SimpleNamespace

import numpy as np

from ora.playground.presets import PRESETS
from ora.playground.stations.yam_uncap_sort import TASK
from ora.robot.client import StreamingPolicyClient
from scripts.real2sim.bottle_sweep import atomic, montage, preview
from scripts.real2sim.uncap_sequence import SequencedStation

GRPO_SOCKET = os.getenv("ORA_UNCAP_GRPO_SOCKET")
ROOT = Path("outputs/tropicana50/uncap") / ("grpo23" if GRPO_SOCKET else "eval50")
MERGED = "/home/sra/ora-bottles/sim-g64xrYm5/merged-batch23"
ADAPTER_SHA = "7eb36bc8681a79119d42e78277e1e223f1b5d87eb19e26bf341c57a34cab4ed1"


def verify_grpo():
    # SGLang's websocket hello only reports "sglang" as its checkpoint ID.
    # Verify the actual process listening on the forwarded OMEN port.
    command = r"""import pathlib, subprocess, re
line = subprocess.check_output(['ss','-lntHp','sport = :18067'], text=True)
pid = re.search(r'pid=(\d+)',line).group(1)
argv = pathlib.Path('/proc/'+pid+'/cmdline').read_bytes().decode().split(chr(0))
assert any(arg.endswith('/sglang/serve.py') for arg in argv)
assert argv[argv.index('--port')+1]=='18067'
print(argv[argv.index('--checkpoint')+1])
"""
    actual = subprocess.check_output(
        ["ssh", "-S", GRPO_SOCKET, "-o", "BatchMode=yes", ssh_host(), "python3 -"],
        input=command,
        text=True,
        timeout=12,
    ).strip()
    if actual != MERGED:
        raise RuntimeError(f"Expected GRPO Batch 23, got {actual}")


URL = "ws://127.0.0.1:18227"
SEEDS = range(4000, 4050)
CHUNKS = 540


def save(path, obj):
    atomic(path, json.dumps(obj, indent=2, allow_nan=False).encode())


def publish(rows, status, **extra):
    save(
        ROOT / "progress.json",
        dict(
            status=status,
            total=len(SEEDS),
            completed=len(rows),
            wins=sum(r["success"] for r in rows),
            rows=rows,
            updated=time.time(),
            **extra,
        ),
    )


async def episode(st, rows, folder):
    start = time.monotonic()
    obs = st.capture()
    frame = montage(obs["images"])
    preview(ROOT, frame)
    publish(rows, "Connecting", seed=st.seed)
    stop = "time_limit"
    metrics = st.metrics
    attempted = []
    if GRPO_SOCKET:
        verify_grpo()
    async with StreamingPolicyClient(URL, robot_id="sim-uncap-grpo23" if GRPO_SOCKET else "sim-uncap") as client:
        assert client.hello["max_context_tokens"] >= 65536
        await client.start(
            st.prompt,
            sampling=PRESETS["real"]["decode"],
            seed=42,
            camera_shapes=[list(im.shape) for im in obs["images"]],
        )
        with subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "960x810",
                "-r",
                "6",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(folder / "partial.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as video:
            video.stdin.write(frame.tobytes())
            for k in range(CHUNKS):
                async with asyncio.timeout(120):
                    turn = await client.act(obs["images"], obs["state"])
                if turn.actions is None:
                    stop = turn.close_reason or "episode_closed"
                    if k == 0:
                        raise RuntimeError(stop)
                    break
                attempted.append(turn.actions)
                metrics = st.execute(turn.actions, None, None)
                if metrics.get("arm_clearance_stop"):
                    stop = "arm_clearance"
                    break
                obs = st.capture()
                frame = montage(obs["images"])
                video.stdin.write(frame.tobytes())
                if k % 3 == 0 or metrics["success"]:
                    preview(ROOT, frame)
                    publish(rows, "Running", seed=st.seed, current=metrics)
                if k % 30 == 0:
                    print(st.seed, metrics["sim_seconds"], metrics["reward"], metrics["sorted_markers"], "sorted")
                if metrics["success"]:
                    stop = "success"
                    break
        if video.returncode:
            raise RuntimeError("Video encoding failed")
    (folder / "partial.mp4").replace(folder / "rollout.mp4")
    np.savez_compressed(
        folder / "trace.npz",
        qpos=st.poses,
        actions=np.asarray(st.actions).reshape(-1, 5, 20),
        proposed_actions=attempted,
        motion=np.asarray(st.interventions),
        commands=np.asarray(st.commands).reshape(-1, 14),
        inside=np.asarray(st.inside).reshape(-1, 6),
        rewards=st.rewards,
    )
    row = dict(
        seed=st.seed,
        controller="sequenced",
        assisted_chunks=metrics.get("assisted_chunks", 0),
        clearance_recoveries=metrics.get("clearance_recoveries", 0),
        session=client.session_id,
        stop=stop,
        blocked_pair=metrics.get("blocked_pair", ""),
        wall=round(time.monotonic() - start, 2),
        **{
            key: metrics.get(key, 0)
            for key in (
                "sim_seconds",
                "reward",
                "success",
                "uncapped_count",
                "sorted_markers",
                "caps_in_red",
                "pens_in_black",
            )
        },
    )
    save(folder / "metrics.json", metrics)
    save(folder / "result.json", row)
    return row


async def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = []
        st = SequencedStation(SimpleNamespace(task=TASK, seed=0))
        try:
            config = dict(
                task=TASK,
                prompt=st.prompt,
                seeds=list(SEEDS),
                checkpoint="yam-two-bottle-grpo-batch23" if GRPO_SOCKET else "ora-fp8-main",
                context=65536,
                policy_seed=42,
                seconds=CHUNKS / 6,
                clearance=st.guard.margin,
                controller="sequenced",
                baseline_seeds=[
                    int(f.parent.name)
                    for f in sorted(ROOT.glob("40*/result.json"))
                    if "controller" not in json.loads(f.read_text())
                ],
            )
            if GRPO_SOCKET:
                config.update(adapter_sha256=ADAPTER_SHA, quantization="fp8", merged_checkpoint=MERGED)
            path = ROOT / "config.json"
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError("Run config mismatch")
            save(path, config)
            for seed in SEEDS:
                folder = ROOT / str(seed)
                folder.mkdir(exist_ok=True)
                if all((folder / f).is_file() for f in ("result.json", "trace.npz", "rollout.mp4")):
                    row = json.loads((folder / "result.json").read_text())
                else:
                    for attempt in range(3):
                        st.reset(seed, TASK)
                        try:
                            row = await episode(st, rows, folder)
                            break
                        except Exception as exc:
                            print("Error", seed, repr(exc))
                            if attempt == 2:
                                raise
                            publish(rows, "Retrying", seed=seed)
                            await asyncio.sleep(5)
                row.setdefault("controller", "original")
                row.setdefault("assisted_chunks", 0)
                row.setdefault("clearance_recoveries", 0)
                rows.append(row)
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
                atomic(ROOT / "scores.csv", buf.getvalue().encode())
                publish(rows, "Saved", seed=seed)
                print("Saved", len(rows), row)
            publish(rows, "Complete")
        except BaseException as exc:
            publish(rows, "Stopped", error=type(exc).__name__, seed=st.seed)
            raise
        finally:
            st.close()


if __name__ == "__main__":
    asyncio.run(main())

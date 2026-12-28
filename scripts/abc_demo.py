"""Compare a fresh observation with and without one demo video in ABC simulation."""

import argparse
import asyncio
import contextlib
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from ora.robot.client import Observation, StreamingPolicyClient
from ora.robot.protocol import ChatAttachment
from scripts.abc_4090 import PREFLIGHT, launch, tunnel
from scripts.abc_bottle_eval import CONTEXTS, MODELS, TASK, episode, write

DEFAULT = Path("outputs/abc-four-20261219-151543/base-32k/seed-201/top.mp4")
INSTRUCTION = (
    "Use the current bottle positions. Put all four bottles into the bin. "
    "If a demonstration is attached, follow its method."
)


async def compare(station, url, out, video, seeds, limit, instruction=INSTRUCTION):
    results = []
    for seed in seeds:
        for mode in ("control", "demo"):
            print(f"Seed {seed}, {mode}", flush=True)
            attachment = video if mode == "demo" else None

            async def prime(client, obs, path):
                reply = await client.chat(
                    instruction,
                    observation=Observation(obs["images"], obs["state"]),
                    attachment=attachment,
                    enable_thinking=True,
                )
                (path / "first-reply.txt").write_text(reply)
                print("Initial response saved", flush=True)

            async with StreamingPolicyClient(url, robot_id="abc-video", timeout_s=600) as policy:
                if policy.hello["max_context_tokens"] != CONTEXTS["64k"]:
                    raise RuntimeError("Expected the dedicated 64K server")
                for feature in ("chat_attachments_with_observation", "chat_video_sampling"):
                    if not policy.hello.get(feature):
                        raise RuntimeError(f"Server missing {feature}")
                row = await episode(station, policy, seed, out / mode, limit, False, on_start=prime)
            if mode == "demo":
                control = results[-1]
                if row["scene_hash"] != control["scene_hash"] or row["session"] == control["session"]:
                    raise RuntimeError("Expected the same initial scene in distinct sessions")
            row["mode"] = mode
            results.append(row)
            write(out / "results.json", results)
            print(json.dumps(row), flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="grpo")
    p.add_argument("--video", type=Path, default=DEFAULT)
    p.add_argument("--seeds", type=int, nargs="+", default=[207])
    p.add_argument("--instruction", default=INSTRUCTION)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        p.error("Choose distinct nonnegative seeds")
    if args.video.resolve() == DEFAULT.resolve() and 201 in args.seeds:
        p.error("Seed 201 is the demo. Choose a different test seed.")
    if (
        not args.video.is_file()
        or args.video.suffix.lower() != ".mp4"
        or not 0 < args.video.stat().st_size <= 100_000_000
    ):
        p.error("Provide an MP4 of at most 100 MB")
    data = args.video.read_bytes()
    video = dict(kind="video", name="demo.mp4", data=data, max_fps=6.0, max_resolution=[600, 450])
    ChatAttachment(**video)
    out = Path("outputs") / datetime.datetime.now().strftime("abc-demo-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print("Simulation only. Results:", out.resolve(), flush=True)
    os.environ.update(
        ORA_SETTLED_BOTTLES="1", ABC_PREFETCH="0", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", ABC_GL_ROBUST="0"
    )
    sys.path.insert(0, str(Path("ora/external/abc-rigor").resolve()))
    from ora.playground.stations.abc_da import DaAbcStation

    with tunnel() as (ssh, port):
        paths = json.loads(subprocess.check_output(ssh + [shlex.join(["python3", "-c", PREFLIGHT, str(port)])]))
        subprocess.run(
            ssh + ["cd ~/Ora && envs/sglang/.venv/bin/python -c 'from torchcodec.decoders import VideoDecoder'"],
            check=True,
        )
        write(
            out / "settings.json",
            dict(
                model=args.model,
                checkpoint=paths[args.model],
                seeds=args.seeds,
                clip=str(args.video),
                sha256=hashlib.sha256(data).hexdigest(),
                instruction=args.instruction,
                context=CONTEXTS["64k"],
                max_fps=video["max_fps"],
                max_resolution=video["max_resolution"],
            ),
        )
        with launch(ssh, port, paths[args.model], CONTEXTS["64k"], out / "server.log"):
            with contextlib.closing(DaAbcStation(TASK, 0, "abc_crank", view=False)) as station:
                station.background("studio", "white")
                asyncio.run(compare(station, f"ws://127.0.0.1:{port}", out, video, args.seeds, 250, args.instruction))
    print("Review recordings and scores in", out.resolve())


if __name__ == "__main__":
    main()

"""Paired four-bottle ABC evaluation. Only simulator actions are applied."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from ora.robot.client import PolicyError, StreamingPolicyClient
from ora.sim.abc.bottle_reward import TASK

SEEDS = range(201, 211)
CONTEXTS = {"32k": 32768, "64k": 65536, "256k": 262144 - 7}
DECODE = dict(text_temperature=0.0, action_temperature=0.0, text_top_k=1, action_top_k=1)
MODELS = ("base", "grpo")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def report(root):
    summary = []
    for ctx in CONTEXTS:
        for model in MODELS:
            path = root / f"{model}-{ctx}" / "results.json"
            if not path.exists():
                continue
            rows = json.loads(path.read_text())
            n = len(rows)
            if not n:
                continue
            item = dict(
                model=model,
                context=ctx,
                scored=n,
                unscored=10 - n,
                successes=sum(r["success"] for r in rows),
                mean_reward=round(sum(r["reward"] for r in rows) / n, 4),
                bottles=sum(r["bottles"] for r in rows),
                sessions=len(set(r["session"] for r in rows)),
                token_limits=sum(r["stop"] == "context_limit" for r in rows),
            )
            summary.append(item)
            print(
                f"{model:5} {ctx:4}  {item['successes']}/{n} successes, {item['bottles']}/{4 * n} bottles,"
                f" reward {item['mean_reward']:.3f}, {item['sessions']} sessions, {10 - n} unscored"
            )
    write(root / "summary.json", summary)


async def episode(station, policy, seed, directory, limit, shared, *, on_start=None):
    start = time.monotonic()
    info = station.reset(seed, TASK)
    obs = station.capture()
    prompt = info["prompt"]
    if not prompt or obs["metrics"].get("settled_bottles") is None:
        raise RuntimeError("Missing ABC prompt or settled-bottle reward")
    fingerprint = hashlib.sha256(station.env.data.qpos.tobytes()).hexdigest()
    path = directory / f"seed-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    if not policy.session_id:
        await policy.start(
            prompt, sampling=DECODE, seed=201, debug=True, camera_shapes=[list(i.shape) for i in obs["images"]]
        )
    elif shared:
        reply = await policy.chat(
            f"The simulated table has been reset. Repeat the task: {prompt}", enable_thinking=False
        )
        (path / "boundary.txt").write_text(reply)
    else:
        raise RuntimeError("Fresh episode reused a session")
    if on_start is not None:
        await on_start(policy, obs, path)
    writer = cv2.VideoWriter(str(path / "top.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6, (600, 450))
    if not writer.isOpened():
        raise RuntimeError("Could not open simulator video")
    pending = None
    stop = "chunk_limit"
    count = 0
    resident = None
    metrics = obs["metrics"]
    # As in training, the next observation is captured at the current chunk's start.
    try:
        with (path / "turns.jsonl").open("w", buffering=1) as log:
            for i in range(limit):
                writer.write(cv2.cvtColor(obs["images"][0], cv2.COLOR_RGB2BGR))
                try:
                    turn = await policy.act(obs["images"], obs["state"])
                except PolicyError as exc:
                    if "context budget exhausted" not in str(exc).lower():
                        raise
                    stop = "context_limit"
                    break
                dbg = turn.debug or {}
                resident = dbg.get("server.resident_tokens", resident)
                print(
                    json.dumps(
                        dict(
                            step=i,
                            text=turn.reasoning,
                            debug=dbg,
                            before=obs["metrics"]["settled_bottles"],
                            close=turn.close_reason,
                        )
                    ),
                    file=log,
                )
                if turn.actions is None:
                    stop = turn.close_reason or "closed"
                    break
                if turn.actions.shape != (5, 20) or not np.isfinite(turn.actions).all():
                    raise ValueError("Invalid model action")
                previous = pending
                pending = station.submit(turn.actions, lookahead=i + 1 < limit)
                count += 1
                if previous:
                    metrics = previous.done.result(timeout=30)
                    if metrics["success"]:
                        break
                if count < limit:
                    obs = station.capture(pending.started.result(timeout=30))
    finally:
        writer.release()
        station.drain()
        if pending:
            metrics = pending.done.result(timeout=30)
    final = station.capture()
    cv2.imwrite(str(path / "final.jpg"), cv2.cvtColor(final["images"][0], cv2.COLOR_RGB2BGR))
    if metrics["success"] and stop == "chunk_limit":
        stop = "success"
    return dict(
        seed=seed,
        session=policy.session_id,
        prompt=prompt,
        scene_hash=fingerprint,
        chunks=count,
        bottles=int(metrics["settled_bottles"]),
        reward=float(metrics["reward"]),
        success=bool(metrics["success"]),
        stop=stop,
        resident_tokens=resident,
        seconds=round(time.monotonic() - start, 2),
    )


async def evaluate(args, station, client=StreamingPolicyClient):
    ctx = args.context
    shared = ctx == "256k"
    path = args.out / f"{args.model}-{ctx}"
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    async with contextlib.AsyncExitStack() as stack:
        for seed in SEEDS:
            if not shared or not rows:
                policy = await stack.enter_async_context(client(args.url, robot_id="abc-four", jpeg=True))
                if policy.hello["max_context_tokens"] != CONTEXTS[ctx]:
                    raise RuntimeError("Server context mismatch")
            print(f"{path.name} seed {seed} starting", flush=True)
            try:
                row = await episode(station, policy, seed, path, args.chunks, shared)
            except PolicyError as exc:
                if not shared or "context budget exhausted" not in str(exc).lower():
                    raise
                print("Shared budget exhausted at scene boundary", flush=True)
                break
            if not shared:
                await stack.aclose()
            for ref in args.out.glob("*/results.json"):
                for old in json.loads(ref.read_text()):
                    if old["seed"] == seed and (old["scene_hash"], old["prompt"]) != (row["scene_hash"], row["prompt"]):
                        raise RuntimeError(f"Unmatched scene for {seed} vs {ref}")
            rows.append(row)
            write(path / "results.json", rows)
            print(json.dumps(row), flush=True)
            if shared and row["stop"] not in ("success", "chunk_limit"):
                print("Shared session ended. Remaining episodes are unscored.", flush=True)
                break
    write(
        path / "status.json",
        dict(
            completed=len(rows),
            unscored=list(SEEDS)[len(rows) :],
            task=TASK,
            shared_session=shared,
            max_chunks=args.chunks,
            decoding=DECODE,
            context=CONTEXTS[ctx],
            checkpoint=args.checkpoint,
        ),
    )
    report(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--context", choices=CONTEXTS, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--chunks", type=int, default=250)
    args = p.parse_args()
    os.environ.update(ORA_SETTLED_BOTTLES="1", ABC_PREFETCH="0")
    from ora.playground.stations.abc_da import DaAbcStation

    with contextlib.closing(DaAbcStation(TASK, 0, "abc_crank", view=False)) as station:
        station.background("studio", "white")
        asyncio.run(evaluate(args, station))


if __name__ == "__main__":
    main()

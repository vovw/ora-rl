"""Closed-loop base Ora evaluation on the offline YAM bottle scene."""

import argparse
import asyncio
import json
import secrets
import time
from contextlib import AsyncExitStack, ExitStack
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from ora.playground.presets import PRESETS
from ora.playground.stations.yam_real import RIGS, make_kinematics
from ora.robot.client import StreamingPolicyClient
from scripts.real2sim.bottle_sim import BottleSim

PROMPT = (
    "Use the right arm to pick up the orange bottle and place it upright inside the brown cardboard box. "
    "Then use the left arm to pick up the maroon bottle and place it upright inside the same box."
)


TRIAL_PROMPTS = (
    "Stand both bottles upright in the cardboard box, one at a time.",
    "Put the orange bottle upright in the right half of the box with your right hand. "
    "Then put the maroon bottle upright in the left half with your left hand.",
    "Grasp the orange bottle around its middle with the right gripper. Lift it straight up, "
    "move it over the box, and lower it upright until its base rests on the bottom. "
    "Release it. Repeat with the left gripper and the maroon bottle.",
    "First use the left arm to place the maroon bottle upright in the brown box. "
    "Then use the right arm to stand the orange bottle beside it.",
    "Pack both bottles upright in the open box. Keep each bottle vertical as you lift its base "
    "above the rim. Lower it gently to the bottom before opening the gripper.",
)


TROPICANA_PROMPTS = (
    TRIAL_PROMPTS[0],
    "Place both bottles upright in the box. Use whichever arm can reach each bottle.",
    "Pick up one bottle by its narrow waist. Carry it over the rim, lower it into the box and release. Repeat for the other bottle.",
    "Place Guava Delight and Mixed Fruit upright beside each other inside the cardboard box.",
    TRIAL_PROMPTS[4],
)


def optics(path):
    lenses = json.loads(path.read_text())
    maps = []
    for name in ["left", "right"]:
        intr = lenses[name]["ora_rgb"]
        k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.0]])
        uv = np.indices((360, 640), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
        maps.append(
            cv2.undistortPoints(uv.reshape(-1, 1, 2), k, np.array(lenses[name]["coefficients"]), P=k).reshape(
                360, 640, 2
            )
        )
    return maps


def episode_score(inside):
    if len(inside) < 30:
        return 0.0
    return (0.0, 0.4, 1.0)[int(np.all(inside[-30:], axis=0).sum())]


async def run(args, url):
    async with AsyncExitStack() as clients:
        policy = None
        if url and not args.prompt_suite:
            policy = await clients.enter_async_context(StreamingPolicyClient(url, robot_id="sim-bottles"))
        scores = []
        sessions = []
        stops = []
        for index in range(1, args.episodes + 1):
            print(f"Episode {index}/{args.episodes}", flush=True)
            out = args.out if args.episodes == 1 else args.out / f"ep-{index:02d}"
            prompt = TRIAL_PROMPTS[index - 1] if args.prompt_suite else args.prompt
            if args.prompt_suite and args.scene.name == "ora_tropicana_scene":
                prompt = TROPICANA_PROMPTS[index - 1]
            print(prompt, flush=True)
            if args.resume and (out / "result.json").exists() and (out / "trace.npz").exists():
                result = json.loads((out / "result.json").read_text())
                if result["prompt"] != prompt or result["episode"] != index or result["policy"] != "remote":
                    raise ValueError(f"Previous episode does not match: {out}")
                if args.scene.name == "ora_tropicana_scene" and result.get("layout_seed") != args.layout_seed + index - 1:
                    raise ValueError(f"Previous layout seed does not match: {out}")
                print("Using completed recording", out)
            else:
                async with AsyncExitStack() as trial:
                    if url and args.prompt_suite:
                        policy = await trial.enter_async_context(StreamingPolicyClient(url, robot_id="sim-bottles"))
                    result = await episode(args, policy, index, out, prompt)
            sessions.append(result["session_id"])
            stops.append(result.get("stop_reason", "success" if result["success"] else "time_limit"))
            scores.append(result["score"])
            if args.episodes > 1:
                summary = dict(
                    session_id=sessions[0] if not args.prompt_suite else None,
                    session_ids=sessions,
                    fresh_context=args.prompt_suite,
                    episodes=args.episodes,
                    scores=scores,
                    stop_reasons=stops,
                    mean_score=sum(scores) / len(scores),
                    total=sum(scores),
                )
                (args.out / "suite.json").write_text(json.dumps(summary, indent=2))
                print(summary, flush=True)


async def episode(args, policy, index, out, prompt):
    roll_task = getattr(args, "roll_marker", False)
    if roll_task:
        from scripts.real2sim.roll_marker import RollMarkerSim
        sim = RollMarkerSim(args.scene)
    else:
        start_seed = getattr(args, "layout_seed", None)
        sim = BottleSim(args.scene, seed=None if start_seed is None else start_seed + index - 1)
        if sim.tropicana:
            initial_layout = sim.layout()
            print("Layout seed", sim.layout_seed, initial_layout, flush=True)
    names = ["roll","marker"] if roll_task else ["bottle_1", "bottle_2", "bin_container"]
    m, d = sim.model, sim.data
    kin = make_kinematics(RIGS["yam_box"])
    maps = optics(args.scene / "lenses.json")
    out.mkdir(parents=True, exist_ok=True)
    poses = [d.qpos.copy()]
    commands = []
    chunks = []
    inside = []
    tail = sim.observe()
    previous = None
    with ExitStack() as stack:
        top = stack.enter_context(mj.Renderer(m, height=720, width=1280))
        wrist = stack.enter_context(mj.Renderer(m, height=360, width=640))

        def capture():
            top.update_scene(d, camera="top")
            frame = top.render()
            # Preserve the wider workspace at the policy's expected resolution.
            images = [cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA) if sim.tropicana else frame[180:,160:1120].copy()]
            for name, uv in zip(["left", "right"], maps, strict=True):
                wrist.update_scene(d, camera=name)
                images.append(cv2.remap(wrist.render(), uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            return images, np.asarray(kin.encode(sim.observe()), np.float32)

        images, state = capture()
        shapes = [list(im.shape) for im in images]
        print("YAM inputs", shapes, state.shape, flush=True)
        if policy:
            if index == 1 or args.prompt_suite:
                await policy.start(prompt, sampling=PRESETS["real"]["decode"], seed=args.seed, camera_shapes=shapes)
            else:
                await policy.chat(
                    f"Sim reset for attempt {index} of {args.episodes}. Repeat the task from home. {args.prompt}",
                    enable_thinking=False,
                )
        stop_reason = "time_limit"
        started = time.monotonic()
        for step in range(args.chunks):
            if step:
                images, state = capture()
            if policy:
                turn = await policy.act(images, state)
                if turn.actions is None:
                    stop_reason = turn.close_reason or "episode_closed"
                    print(f"Policy stopped at {d.time:.2f}s ({stop_reason})", flush=True)
                    break
                action = turn.actions
            else:
                action = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], (5, 2)).astype(float)
            if action.shape != (5, 20) or not np.isfinite(action).all():
                raise ValueError(f"Unexpected actions: {action.shape}")
            knots, _ = kin.plan(action, state.astype(float), tail, previous)
            chunks.append(action)
            for goal in knots:
                start = d.time
                stop = (len(commands) + 1) / 30
                while d.time + 0.0005 < stop:
                    frac = min(1.0, (d.time + 0.001 - start) / (stop - start))
                    sim.command(tail + (goal - tail) * frac)
                    mj.mj_step(m, d)
                    if d.warning.number.any():
                        raise RuntimeError("MuJoCo solver warning")
                previous, tail = tail, goal.copy()
                mj.mj_forward(m, d)
                poses.append(d.qpos.copy())
                commands.append(goal)
                inside.append(sim.inside())
            if step % 10 == 0 or step + 1 == args.chunks:
                print(
                    f"chunk {step + 1}, sim {d.time:.2f}s, wall {time.monotonic() - started:.1f}s, inside {inside[-1]}",
                    flush=True,
                )
                np.savez_compressed(out / "trace.npz", qpos=poses, commands=commands, actions=chunks, inside=inside)
            if len(inside) >= 30 and np.all(inside[-30:]):
                stop_reason = "success"
                break
    if not commands and stop_reason == "time_limit":
        raise RuntimeError("No policy actions")
    np.savez_compressed(out / "trace.npz", qpos=poses, commands=commands, actions=chunks, inside=inside)
    result = dict(
        policy="Amazon-FAR/Ora-BF16" if args.modal else ("remote" if policy else "identity test"),
        prompt=prompt,
        session_id=policy.session_id if policy else None,
        seed=args.seed,
        chunks=len(chunks),
        sim_seconds=d.time,
        inside=inside[-1] if inside else sim.inside(),
        stop_reason=stop_reason,
        episode=index,
        score=episode_score(inside),
        success=episode_score(inside) == 1.0,
        max_base_z=np.max(np.array(poses)[:, [-12, -5]], axis=0).tolist(),
        final_positions={name: d.body(name).xpos.tolist() for name in names},
    )
    if sim.tropicana:
        result.update(layout_seed=sim.layout_seed, initial_bottles=initial_layout)
    if roll_task:
        result["max_center_z"] = result.pop("max_base_z")
        result["stages"] = ["roll_upright_released", "marker_inserted_released"]
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--url")
    mode.add_argument("--modal", action="store_true")
    mode.add_argument("--test", action="store_true")
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--roll-marker", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layout-seed", type=int, help="First Tropicana layout seed. Incremented per episode, separate from policy sampling.")
    parser.add_argument("--chunks", type=int, default=180)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--prompt-suite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.roll_marker:
        from scripts.real2sim.roll_marker import SCENE, PROMPT as ROLL_PROMPT
        if args.prompt_suite:
            parser.error("The bottle prompt suite does not apply to roll-marker")
        args.scene = args.scene or SCENE
        args.prompt = args.prompt or ROLL_PROMPT
    else:
        args.scene = args.scene or Path("ora_sim/ora_eval_scene")
        if args.scene.name == "ora_tropicana_scene":
            args.prompt = args.prompt or "Place both Tropicana bottles upright inside the cardboard box, one at a time. Use whichever arm can reach each bottle."
            if args.layout_seed is None:
                if args.resume:
                    parser.error("Specify the original --layout-seed when resuming Tropicana episodes")
                args.layout_seed = secrets.randbelow(2**31-1)+1
            if args.layout_seed < 0:
                parser.error("--layout-seed must be nonnegative")
        else:
            args.prompt = args.prompt or PROMPT
    if args.resume and not (args.prompt_suite and args.url):
        parser.error("Resume requires a remote prompt suite")
    if args.prompt_suite and args.episodes != len(TRIAL_PROMPTS):
        parser.error("--prompt-suite requires --episodes 5")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.modal:
        from modal_dev.runtime import managed_sglang_and_stations

        with managed_sglang_and_stations(
            precision="bf16", num_stations=0, max_clients=1, max_context_tokens=131072, log_dir=args.out
        ) as svc:
            asyncio.run(run(args, f"ws://127.0.0.1:{svc['model_port']}"))
    else:
        asyncio.run(run(args, args.url))

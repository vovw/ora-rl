"""One closed-loop, unassisted cube-stack trial on the simulation station."""

import argparse
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.real2sim.cube_prompts import POSITION_PROMPTS, PROMPTS
from ora.playground.presets import PRESETS
from ora.playground.stations.yam_cube_stack import TASK, make
from ora.robot.client import StreamingPolicyClient


async def run(out, deadline, prompt=None):
    out.mkdir(exist_ok=True, parents=True)
    st = make(SimpleNamespace(seed=0, task=TASK))
    if prompt:
        st.prompt = prompt
    try:
        if prompt in POSITION_PROMPTS:
            # Fixed seed 0: cube_0 is left, cube_1 middle, cube_2 right.
            st.sim.names = ["cube_1", "cube_0", "cube_2"]
            st.sim.letters = [st.sim.config["blocks"][i]["letter"] for i in (1, 0, 2)]
        obs = st.capture()
        proposed = []
        reason = "time_limit"
        started = time.monotonic()
        async with StreamingPolicyClient("ws://127.0.0.1:18371", robot_id="sim-cubes") as client:
            await client.start(
                st.prompt,
                sampling=PRESETS["real"]["decode"],
                seed=42,
                camera_shapes=[list(i.shape) for i in obs["images"]],
            )
            print("Connected", client.session_id, client.hello["max_context_tokens"], st.prompt, flush=True)
            for i in range(270):
                if time.time() > deadline:
                    reason = "wall_limit"
                    break
                async with asyncio.timeout(90):
                    turn = await client.act(obs["images"], obs["state"])
                if turn.actions is None:
                    reason = turn.close_reason or "closed"
                    break
                proposed.append(turn.actions)
                met = st.execute(turn.actions, None, None)
                if met.get("arm_clearance_stop"):
                    reason = "arm_clearance"
                    break
                if i % 15 == 0:
                    print(
                        f"Chunk {i + 1} sim {met['sim_seconds']}s reward {met['reward']} "
                        f"pair {met['bottom_pair']} stack {met['full_stack']}",
                        flush=True,
                    )
                if met["success"]:
                    reason = "success"
                    break
                obs = st.capture()
        if not proposed:
            raise RuntimeError("No actions returned")
        result = dict(
            task=TASK,
            seed=0,
            policy_seed=42,
            goal="position" if prompt in POSITION_PROMPTS else "alphabet",
            prompt=st.prompt,
            stop=reason,
            session=client.session_id,
            wall_seconds=round(time.monotonic() - started, 2),
            chunks=len(st.actions),
            **st.metrics,
        )
        np.savez_compressed(
            out / "trace.npz",
            qpos=st.poses,
            commands=st.commands,
            actions=st.actions,
            proposed=proposed,
            inside=st.inside,
            rewards=st.rewards,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
    finally:
        st.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("deadline", type=float)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prompt")
    group.add_argument("--episode", type=int, choices=range(1, len(PROMPTS) + 1))
    a = p.parse_args()
    if a.episode:
        a.prompt = PROMPTS[a.episode - 1]
    asyncio.run(run(a.out, a.deadline, a.prompt))

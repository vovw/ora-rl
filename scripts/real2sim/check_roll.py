"""Exercise the GRPO station protocol and reward transitions without a policy or hardware."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
import socket
import time
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import msgpack
import mujoco as mj
import numpy as np
from websockets.sync.client import connect

from ora.playground.stations.yam_roll_marker import make
from ora.playground.station_server import _nd
from scripts.real2sim.roll_reward import TASK
from scripts.real2sim.roll_marker import H, L, TABLE


def check_reward():
    st = make(SimpleNamespace(task=TASK, seed=0))
    try:
        sim = st.sim

        def run(n):
            for _ in range(n):
                mj.mj_step(sim.model, sim.data, nstep=33)
                mj.mj_forward(sim.model, sim.data)
                metric = st.reward.step()
                assert 0 <= metric["reward"] <= 1 and not sim.data.warning.number.any()
            return metric

        poses = []
        for seed in (0, 1, 2, 1, 0):
            st.reset(seed, TASK)
            poses.append(sim.data.qpos.copy())
            assert not run(32)["success"]
        assert np.array_equal(poses[1], poses[3]) and not np.array_equal(poses[1], poses[2])
        assert np.array_equal(poses[0], poses[-1])
        sim.data.qpos[-14:-7] = [0.55, -0.09, TABLE + H / 2 + 0.0001, 1, 0, 0, 0]
        assert run(20)["reward"] == 0.4
        sim.data.qpos[-7:] = [0.55, -0.09, TABLE + H + 0.012 + L / 2, 1, 0, 0, 0]
        assert not run(24)["success"]
        done = run(24)
        assert done["success"] and done["reward"] == 1
        sim.data.qpos[-7] += 0.15
        assert not run(1)["success"]
        st.reset(0, TASK)
        assert not st.reward.stood and st.metrics["reward"] == 0
        print("PASS seeded resets, standing, insertion, dwell, removal and reset")
    finally:
        st.close()


def check_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root))
    p = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "ora/playground/station_server.py",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-view",
            "--adapter",
            TASK,
            "--task",
            TASK,
            "--preset",
            "abc-sim",
        ],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        for line in p.stdout:
            if "STATION_READY" in line:
                break
        else:
            raise RuntimeError("server failed")
        with connect(f"ws://127.0.0.1:{port}", max_size=None) as ws:
            assert msgpack.unpackb(ws.recv(timeout=10))["task"] == TASK

            def call(kind, **kw):
                ws.send(msgpack.packb(dict(type=kind, id=kind, **kw)))
                while True:
                    msg = msgpack.unpackb(ws.recv(timeout=10))
                    if msg.get("id") == kind and msg["type"] == "reply":
                        assert not msg.get("error"), msg["error"]
                        return msg

            assert call("reset", seed=12, task=TASK)["prompt"]
            obs = call("capture", quality=85)
            assert obs["state"]["shape"] == [20] and len(obs["images"]) == 3
            actions = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], (5, 2)).astype("f")
            for i in range(3):
                obs = call("execute", actions=_nd(actions), capture=85, speed=1.0)
                assert len(obs["images"]) == 3 and "reward" in obs["metrics"]
            print("PASS three post-action observations", obs["metrics"])
    finally:
        time.sleep(0.2)
        p.terminate()
        p.wait(timeout=10)


if __name__ == "__main__":
    check_reward()
    check_server()

"""Standalone MuJoCo bottle task. No robot or camera connection."""

import argparse
import secrets
import time
from pathlib import Path

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE if (HERE / "scene.xml").exists() else HERE.parents[1] / "outputs/home-fit/episode1/sim"


class BottleSim:
    @staticmethod
    def load_model(root):
        return mj.MjModel.from_xml_path(str(root / "scene.xml"))

    def __init__(self, root=DEFAULT, *, seed=None):
        self.model = self.load_model(root)
        self.data = mj.MjData(self.model)
        self.tropicana = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_TEXTURE, "guava") >= 0
        self.radii = (0.033, 0.033) if self.tropicana else (0.040, 0.038)
        self.addr = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        if self.tropicana:
            self.reset(seed)
        else:
            self.reset()

    def reset(self, seed=None):
        mj.mj_resetDataKeyframe(self.model, self.data, 0)
        self.layout_seed = 0
        if self.tropicana:
            self.layout_seed = secrets.randbelow(2**31 - 1) + 1 if seed is None else seed
            if self.layout_seed:
                rng = np.random.default_rng(self.layout_seed)
                self._spawn(rng)
        mj.mj_forward(self.model, self.data)

    def _spawn(self, rng, *, forward_range=None):
        """Sample a pair over the whole visible, reachable table with no side quotas."""
        m, d = self.model, self.data
        mj.mj_forward(m, d)
        table = d.geom("table_plane").xpos[:2]
        extent = m.geom("table_plane").size[:2] - 0.04
        box = d.body("bin_container")
        rot = box.xmat.reshape(3, 3)[:2, :2]
        bases = np.array([d.body(s + "_base").xpos[:2] for s in ("left", "right")])
        cam = d.cam("top")
        focal = 360 / np.tan(np.deg2rad(float(m.cam("top").fovy[0]) / 2))
        ids = {m.body("bottle_1").id, m.body("bottle_2").id}
        low, high = table - extent, table + extent
        if forward_range is not None:
            # World X runs front-to-back in the overhead view. Keep lateral sampling intact.
            low[0] = max(low[0], bases[:, 0].max() + forward_range[0])
            high[0] = min(high[0], bases[:, 0].min() + forward_range[1])
        for _ in range(2000):
            xy = rng.uniform(low, high, (2, 2))
            if np.linalg.norm(xy[0] - xy[1]) < 0.115:
                continue
            gap = np.maximum(np.abs((xy - box.xpos[:2]) @ rot) - [0.1265, 0.09], 0)
            if np.any(np.linalg.norm(gap, axis=1) < 0.055):
                continue
            delta = xy - bases[(xy[:, 1] < 0).astype(int)]
            reach = np.linalg.norm(delta, axis=1)
            if np.any((reach < 0.215) | (reach > 0.60)):
                continue
            # Keep the cap and base in the full 1280 x 720 top view.
            xyz = np.column_stack((np.tile(xy, (2, 1)), [0.75, 0.75, 0.96, 0.96]))
            local = (xyz - cam.xpos) @ cam.xmat.reshape(3, 3)
            if np.any(np.abs(local[:, :2]) + 0.034 > -local[:, 2, None] * [640, 360] / focal):
                continue
            for i, point in enumerate(xy, 1):
                pose = d.joint(f"bottle_{i}_joint").qpos
                pose[:2] = point
                half = rng.uniform(-np.pi / 2, np.pi / 2)
                pose[3:] = [np.cos(half), 0, 0, np.sin(half)]
            mj.mj_forward(m, d)
            if not any(ids.intersection(m.geom_bodyid[c.geom]) for c in d.contact):
                return
        raise RuntimeError("Unable to find a clear two-bottle layout")

    def layout(self):
        return {
            name: self.data.joint(f"bottle_{i}_joint").qpos.copy().tolist()
            for i, name in enumerate(("guava", "mixed_fruit"), 1)
        }

    def observe(self):
        q = self.data.qpos[self.addr].copy()
        q[[6, 13]] = np.clip(1 - q[[6, 13]] / 0.04695, 0, 1)
        return q

    def command(self, q):
        target = np.array(q, dtype=float, copy=True)
        if target.shape != (14,) or not np.all(np.isfinite(target)):
            raise ValueError("Expected 14 finite arm and gripper values")
        target[[6, 13]] = 0.04695 * (1 - target[[6, 13]])
        self.data.ctrl[:] = np.clip(target, *self.model.actuator_ctrlrange.T)

    def step(self, q, seconds=1 / 30):
        self.command(q)
        mj.mj_step(self.model, self.data, nstep=max(1, round(seconds / self.model.opt.timestep)))
        return self.observe()

    def inside(self):
        box = self.data.body("bin_container")
        result = []
        for name, radius in zip(("bottle_1", "bottle_2"), self.radii):
            obj = self.data.body(name)
            local = (obj.xpos - box.xpos) @ box.xmat.reshape(3, 3)
            result.append(
                bool(
                    abs(local[0]) + radius < 0.123
                    and abs(local[1]) + radius < 0.0865
                    and 0 < local[2] < 0.015
                    and (obj.xmat.reshape(3, 3)[:, 2] @ box.xmat.reshape(3, 3)[:, 2]) > 0.95
                )
            )
        return result

    def replay(self, root=DEFAULT, source="action", fps=30, profile="pick"):
        if self.tropicana and profile == "pick" and self.layout_seed:
            if __package__:
                from .plan_pick import plan
            else:
                from plan_pick import plan
            self.reset(self.layout_seed)
            t, values = plan(self)
            self.reset(self.layout_seed)
        else:
            with np.load(root / (profile + ".npz")) as log:
                t, values = log["t"], log[source]
            if self.tropicana:
                self.reset(0)
            else:
                self.reset()
        dt = self.model.opt.timestep
        i = 0
        for frame in range(int(t[-1] * fps) + 1):
            while self.data.time + 0.5 * dt < frame / fps:
                while i + 1 < len(t) and t[i + 1] <= self.data.time:
                    i += 1
                self.command(values[i])
                before = self.data.time
                mj.mj_step(self.model, self.data)
                if self.data.time <= before or not np.isfinite(self.data.qpos).all():
                    raise RuntimeError("Unstable simulation")
            mj.mj_forward(self.model, self.data)
            yield frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--mode", choices=["pick", "replay", "measured", "manual", "check"], default="pick")
    parser.add_argument("--camera", choices=["top", "left", "right", "free"], default="top")
    parser.add_argument("--seed", type=int, help="Tropicana layout seed. Zero uses the original scene.")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    sim = BottleSim(args.root, seed=args.seed)
    m, d = sim.model, sim.data
    if sim.tropicana:
        print("Layout seed", sim.layout_seed, sim.layout(), flush=True)
    if args.mode == "check":
        profile, field = ("pick.npz", "action") if sim.tropicana else ("episode1.npz", "q")
        with np.load(args.root / profile) as log:
            np.testing.assert_allclose(sim.observe(), log[field][0], atol=1e-6)
        trace = []
        success = []
        for _ in sim.replay(args.root):
            success.append(all(sim.inside()))
            trace.append([d.body(name).xpos.copy() for name in ["bottle_1", "bottle_2", "bin_container"]])
        trace = np.array(trace)
        print("Peak base heights (m)", trace[:, :, 2].max(axis=0))
        print("Final XYZ (Guava, Mixed Fruit, box)" if sim.tropicana else "Final XYZ (maroon, orange, box)", trace[-1])
        print("Duration (s)", d.time, "warnings", d.warning.number)
        if not all(success[-30:]) or not np.all(trace[:, :, 2].max(axis=0)[:2] > 0.88):
            raise RuntimeError("Both bottles must clear the rim and settle upright for the last second")
        print("PASS: both bottles inside and upright")
        if d.warning.number.any():
            raise RuntimeError("MuJoCo warning during replay")
        return
    import mujoco.viewer as viewer

    reset = False
    next_seed = sim.layout_seed

    def on_key(key):
        nonlocal reset, next_seed
        if key in (ord("R"), ord("N")):
            next_seed = None if key == ord("N") else sim.layout_seed
            reset = True

    with viewer.launch_passive(m, d, key_callback=on_key) as window:
        if args.camera != "free":
            window.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = m.cam(args.camera).id
        while window.is_running():
            reset = False
            sim.reset(next_seed)
            if sim.tropicana:
                print("Layout seed", sim.layout_seed, flush=True)
            start = time.monotonic()
            if args.mode == "manual":
                while window.is_running() and not reset:
                    mj.mj_step(m, d, nstep=5)
                    window.sync()
                    time.sleep(max(0, start + d.time - time.monotonic()))
            else:
                for _ in sim.replay(
                    args.root,
                    "q" if args.mode == "measured" else "action",
                    profile="pick" if args.mode == "pick" else "episode1",
                ):
                    if reset or not window.is_running():
                        break
                    window.sync()
                    time.sleep(max(0, start + d.time - time.monotonic()))
                while window.is_running() and not reset:
                    window.sync()
                    time.sleep(0.03)


if __name__ == "__main__":
    main()

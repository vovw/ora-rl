"""Closed-loop MuJoCo evaluation through the already-running YAM HTTP policy bridge."""

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ora.playground.stations.yam_sponge import TASK, make
from ora.robot.protocol import encode_jpeg_rgb
from ora_sim.ora_uncap_scene.clearance import ArmClearance
from scripts.real2sim.sponge_reward import DEADLINES, SCORES

URL = "http://127.0.0.1:18202"


def request(path, payload=None):
    req = urllib.request.Request(
        URL + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"bridge HTTP {e.code}: {e.read()[:400]}") from e


def write_json(path, value):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


ARM = np.r_[0:6, 7:13]
HZ = 30
MAX_SPEED = 6.0
MAX_ACCEL = 60.0


def limited_plan(tail, previous, rows, stationary, bounds):
    """Bound joint command differences across chunk boundaries. Leave grippers independent."""
    plan = rows.copy()
    pos = tail[ARM]
    step = pos - previous[ARM]
    dv = MAX_ACCEL / HZ**2
    vmax = MAX_SPEED / HZ
    # Largest step that can brake to rest without passing the requested angle.
    offsets = np.arange(1, int(np.ceil(vmax / dv)) + 1)[:, None]
    for row in plan:
        if any(stationary):
            j = 0 if stationary[0] else 7
            row[j : j + 6] = tail[j : j + 6]
        delta = np.clip(row[ARM], *bounds[ARM].T) - pos
        braking = np.min(np.abs(delta) / offsets + dv * (offsets - 1) / 2, axis=0)
        step = np.clip(np.sign(delta) * np.minimum(vmax, braking), step - dv, step + dv)
        pos = pos + step
        row[ARM] = pos
    return plan


def chunk(st, stabilize=False):
    obs = st.karma_observation()
    q = obs["state"].copy()
    q[[6, 13]] = 1 - q[[6, 13]]
    payload = {
        key: {"__jpeg__": base64.b64encode(encode_jpeg_rgb(obs[key], 85)).decode()}
        for key in ("top_cam", "left_cam", "right_cam")
    }
    payload.update(state=q.tolist(), instruction=st.prompt)
    if stabilize:
        # Simulated time is paused until this exact observation's plan returns.
        payload.update(execution="client_pipelined", observation_seq=getattr(st, "request_index", len(st.commands) // 5))
    r = request("/act", payload)
    if getattr(st, "record_turns", None):
        if r.get("observation_seq") != payload["observation_seq"] or not r.get("ora_turns"):
            raise RuntimeError("Missing or mismatched Ora trace")
        st.record_turns(r)
    if stabilize:
        if r.get("execution") != "client_pipelined" or r.get("observation_seq") != payload["observation_seq"]:
            raise RuntimeError("Bridge did not acknowledge current-observation mode")
        if r.get("done"):
            return None, r.get("latency_ms"), (False, False)
    v = r["actions"]
    if isinstance(v, dict):
        rows = np.frombuffer(base64.b64decode(v["__numpy__"]), dtype=v["dtype"]).reshape(v["shape"]).astype(float)
    else:
        rows = np.asarray(v, dtype=float)
    if rows.shape != (5, 14) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid policy chunk {rows.shape}")
    rows[:, [6, 13]] = 1 - rows[:, [6, 13]]
    return rows, r.get("latency_ms"), r.get("stationary_arms", (False, False))


class IdleMonitor:
    """Use both fingertip midpoints at 6 Hz. Small joint jitter alone is not progress."""

    def __init__(self):
        self.best = 0
        self.attempts = 0
        self.samples = deque(maxlen=37)

    def refresh(self):
        self.attempts += 1
        self.samples.clear()

    def update(self, tips, inside):
        state = tuple(inside)
        if sum(state) > self.best:
            self.attempts = 0
            self.best = sum(state)
        if self.samples and self.samples[-1][1] != state:
            self.samples.clear()
        self.samples.append((tips, state))
        if len(self.samples) < self.samples.maxlen or all(state) or self.attempts >= 2:
            return False
        span = np.ptp([sample[0] for sample in self.samples], axis=0)
        return bool(np.max(np.linalg.norm(span, axis=1)) < 0.075)


def three_visible(path):
    """Return actual simulator seeds, which alternate full and original starts."""
    scenes = json.loads(path.read_text())["scenes"]
    chosen = []
    for seed in range(100):
        row = scenes[(seed // 2) + (seed % 2) * 50]
        visible = sum(160 <= x < 1120 and 180 <= y < 720 for x, y in row["pixels"])
        if visible == 3:
            chosen.append(dict(seed=seed, scene=row["scene"], crop_centers=visible))
    if len(scenes) != 100 or len(chosen) != 38 or len({r["scene"] for r in chosen}) != 38:
        raise ValueError("Expected the saved 38 three-center starts")
    return chosen


def episode(st, ep, root, stabilize=False, seconds=90, recover=False, layout=None):
    seed = layout["seed"] if layout else ep - 1
    st.reset(seed, TASK)
    out = root / f"ep-{ep}"
    out.mkdir(exist_ok=True)
    reset = request("/reset", {})
    initial_prompt = st.prompt
    events = []
    monitor = IdleMonitor()
    session_start = 0
    pending = None
    session_requests = 0
    trial = reset["trials"] + 1
    print("Episode", ep, "trial", trial, "seed", seed, flush=True)
    start = time.monotonic()
    proposed = []
    latency = []
    states = [st.joints()]
    reason = "time_limit"
    touched = 0
    two = 0
    s = st.sim
    m, d = s.model, s.data
    profile = getattr(st, "hold_profile", None)
    holds = []
    if stabilize and profile is None:
        for side in ("left", "right"):
            m.actuator_biasprm[m.actuator(side + "_joint4").id, 2] = -1.0
    box = m.body("bin_container").id
    fixed = bool(m.body_mocapid[box] >= 0)
    if fixed:
        st.poses[0] = s.trace_pose()
    tips = np.array(
        [[m.body(side + "_tip_" + finger).id for finger in ("left", "right")] for side in ("left", "right")]
    )
    last = 0

    def report(status):
        row = dict(
            episode=ep,
            stabilized=stabilize,
            time_limit_s=seconds,
            seed=seed,
            layout=layout,
            deadlines_s=DEADLINES if st.reward.timed else None,
            placement_seconds=list(st.reward.placed_at),
            trial=reset["trials"] + 1,
            fixed_box=fixed,
            recover_idle=recover,
            recoveries=events,
            prompt=initial_prompt,
            stop=status,
            frames=len(st.commands),
            hold_ticks=sum(holds),
            physics_requests=session_requests,
            sim_seconds=round(len(st.commands) / 30, 3),
            wall_seconds=round(time.monotonic() - start, 2),
            reward=st.rewards[-1] if st.rewards else 0.0,
            peak=max(st.rewards, default=0.0),
            inside=st.inside[-1] if st.inside else [False] * len(s.ids),
            box_touch_ticks=touched,
            both_hands_ticks=two,
        )
        count = sum(row["inside"])
        total = len(s.ids)
        row.update(success=count == total, count=count, occupancy_reward=SCORES[count] if total == 4 else count / total,
                   placement_rate=count / total, strict_success=count == total and touched == two == 0)
        write_json(root / "progress.json", row)
        print(ep, status, row["sim_seconds"], row["reward"], row["peak"], flush=True)
        return row

    report("running")
    while len(st.commands) < seconds * 30:
        i = len(proposed)
        if profile is not None:
            st.request_index = session_requests
        if pending:
            # Clear policy history only. Never teleport an arm, respawn objects or bypass preflight.
            h = request("/health")
            if h["trials"] != trial or h["requests"] != session_requests:
                raise RuntimeError("Unexpected client before recovery")
            request("/reset", {})
            trial += 1
            session_start = i
            session_requests = 0
            monitor.refresh()
            st.prompt = (
                "Continue placing all four yellow sponge balls in the cardboard box, one at a time. "
                "Check both sides for remaining balls. If holding a ball, lift it above the rim and release inside. "
                "Otherwise move clear of the box and pick up a remaining ball with the nearer hand. "
                "Keep the other hand clear. Do not touch the box."
            )
            if pending == "premature_done":
                st.prompt = "The task is incomplete. Look again for a ball outside the box. " + st.prompt
            events.append(dict(seconds=i / 6, trial=trial, inside=s.inside(), prompt=st.prompt, reason=pending))
            print("Replan after", pending, ep, i / 6, trial, flush=True)
            pending = None
        rows, ms, stationary = chunk(st, stabilize)
        session_requests += 1
        if (session_requests - 1) % 30 == 0:
            h = request("/health")
            if h["trials"] != trial or h["requests"] != session_requests:
                raise RuntimeError(f"Unexpected trial or client activity: {h}")
        if rows is None:
            if recover and monitor.attempts < 2 and not all(s.inside()):
                pending = "premature_done"
                continue
            reason = "policy_done"
            break
        if i == 0 and not stabilize:
            np.testing.assert_allclose(rows, np.tile(st.tail, (5, 1)), atol=1e-4)
        proposed.append(rows)
        latency.append(ms)
        if stabilize:
            wait = profile[i % len(profile)] if profile is not None else 0
            prev = st.commands[-2] if len(st.commands) > 1 and not wait else st.tail
            rows = limited_plan(st.tail, prev, rows, stationary, m.actuator_ctrlrange)
        if profile is not None:
            remaining = seconds * 30 - len(st.commands)
            rows = np.vstack([np.tile(st.tail, (wait, 1)), rows])[:remaining]
        try:
            st.check_plan(rows)
        except ArmClearance as exc:
            reason = "arm_clearance"
            print(str(exc), flush=True)
            break
        if profile is not None:
            holds.append(min(wait,len(rows)))
        for goal in rows:
            st._advance(s, st.tail, goal, (len(st.commands) + 1) / 30)
            st.tail = goal.copy()
            st.commands.append(goal.copy())
            st.poses.append(s.trace_pose() if fixed else d.qpos.copy())
            states.append(st.joints())
            st.inside.append(s.inside())
            st.rewards.append(st.reward.step()["reward"])
            cc = m.geom_bodyid[d.contact.geom]
            if cc.size:
                touched += int(bool(s.robot.intersection(cc[(cc == box).any(axis=1)].flat)))
                hands = {m.body(k).name.split("_")[0] for k in cc[np.isin(cc, s.ids).any(axis=1)].flat if k in s.robot}
                two += int(len(hands) > 1)
        if i % 30 == 0 or st.rewards[-1] != last:
            report("running")
            last = st.rewards[-1]
        if all(st.inside[-1]):
            reason = "success"
            break
        if recover and monitor.update(d.xpos[tips].mean(axis=1), st.inside[-1]):
            pending = "low_motion"
        if (
            (not recover or monitor.attempts >= 2)
            and len(proposed) - session_start >= 18
            and np.allclose(proposed[-18:], proposed[-1][-1], atol=1e-7, rtol=0)
        ):
            reason = "stationary_hold"
            break
    result = report(reason)
    np.savez_compressed(
        out / "trace.npz",
        qpos=st.poses,
        commands=st.commands,
        proposed=proposed,
        inside=st.inside,
        reward=st.rewards,
        simulated_state=states,
        latency_ms=np.asarray(latency, float),
        hold_ticks=np.asarray(holds, int),
    )
    write_json(out / "result.json", result)
    st.prompt = initial_prompt
    return result


def index_results(root):
    """Keep earlier completed trials when extending a batch with nonconsecutive seeds."""
    rows = [json.loads(path.read_text()) for path in root.glob("ep-*/result.json")]
    write_json(root / "results.json", sorted(rows, key=lambda r: r["episode"]))


def run(root, first=1, count=10, stabilize=False, seconds=90, fixed_box=False, recover=False, layouts=None):
    if recover and not stabilize:
        raise ValueError("Idle recovery requires --stabilize")
    if first < 1 or count < 1 or seconds < 1:
        raise ValueError("first, count and seconds must be positive")
    root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    h = request("/health")
    print(h)
    assert h["status"] == "ok" and h["horizon"] == 5 and h["control_hz"] == 30
    st = make(SimpleNamespace(seed=layouts[0]["seed"] if layouts else 0, task=TASK, fixed_box=fixed_box))
    try:
        for ep in range(first, first + count):
            layout = layouts[ep - 1] if layouts else None
            path = root / f"ep-{ep}" / "result.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if (
                    saved.get("layout") != layout
                    or saved.get("deadlines_s") != (list(DEADLINES) if st.reward.timed else None)
                    or saved.get("stabilized", False) != stabilize
                    or saved.get("time_limit_s", 90) != seconds
                    or saved.get("fixed_box", False) != fixed_box
                    or saved.get("recover_idle", False) != recover
                ):
                    raise ValueError("Choose a separate folder for a different controller")
                continue
            episode(st, ep, root, stabilize, seconds, recover, layout)
            index_results(root)
        request("/reset", {})
    finally:
        st.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--count", type=int, default=10)
    p.add_argument(
        "--stabilize", action="store_true", help="Current-observation plans, J4 kv=1, arm command rate limits"
    )
    p.add_argument("--seconds", type=int, default=90)
    p.add_argument("--fixed-box", action="store_true", help="Anchor the box at its normal spawn pose")
    p.add_argument(
        "--recover-idle",
        action="store_true",
        help="Refresh policy context for low-motion stalls, twice per new best ball count",
    )
    p.add_argument("--three-visible", action="store_true",
                   help="Run the 38 saved three-center scenes with 15/30/45/60s deadlines")
    args = p.parse_args()
    layouts = None
    if args.three_visible:
        starts = Path(__file__).resolve().parents[2] / "outputs/sponge-mixed-starts/scenes.json"
        layouts = three_visible(starts)
        os.environ["ORA_SPONGE_STARTS"] = str(starts)
        os.environ["ORA_SPONGE_TIMED"] = "1"
        if args.recover_idle:
            p.error("The three-visible suite resets context only between episodes")
        args.first, args.count, args.seconds = 1, len(layouts), 60
        args.stabilize = args.fixed_box = True
    run(args.folder, args.first, args.count, args.stabilize, args.seconds, args.fixed_box, args.recover_idle, layouts)

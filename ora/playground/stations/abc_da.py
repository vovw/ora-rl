"""ABC playground station with lockstep or wall-clock physics and first-order hold playback.

The physics thread steps at the native MuJoCo timestep. Camera workers render snapshots copied
under the physics lock. Each action chunk uses the measured observation as its end-effector
anchor and chains IK from the preceding plan. In lockstep, a late successor pauses simulation
at the last interval of its predecessor. The 3D view and background controls share the scene.
"""
from __future__ import annotations

import collections
import contextlib
import importlib.util
import mmap
import os
import random
import sys
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_HERE = Path(__file__).resolve()
_SG = _HERE.parents[3] / "serving/sglang"  # omni_yam: YAM kinematics + MJCF
if str(_SG) not in sys.path:
    sys.path.append(str(_SG))
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from ora.playground.presets import PRESETS, SIM_CLOCKS, SIM_PRESETS  # noqa: E402
from ora.robot.poses import HOME_Q, ZERO_Q  # noqa: E402
from ora.sim.abc.observation import ObservationPhaseRuntime  # noqa: E402
from ora.sim.abc.tasks.eval_defaults import resolve_prompt  # noqa: E402

GL_REBUILDS = 3  # GL context rebuilds per capture after GPU resets
import gl_scene  # noqa: E402  (one GL context per station, mesh lists reused across switches)
import scene_cache  # noqa: E402  (compiled scenes: one node-wide copy per unique scene, no recompiles)

scene_cache.install()
_spec = importlib.util.spec_from_file_location("agent_ui_station_abc_base", _HERE.with_name("abc.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

GRIPPERS = [6, 13]
CONTROL_DT = 1.0 / 30.0  # common.control_dt
SOURCE = (450, 600)  # camera_source_size
SHAPES = {"abc-sim": (SOURCE,) * 3}  # top / left / right model frames
CAMERAS = ("top", "left", "right")
PREVIEW_SIZE = (600, 800)  # [h, w] px: the task list's top-camera shot
_BUILD = threading.RLock()  # env builds, one at a time (the station's own and a task preview's)
PREFETCH_JOBS, PREFETCH_DELAY = int(os.environ.get("ABC_PREFETCH_JOBS", "3")), 1.0  # compile workers per prefetch (each on a node-wide slot); s after the reset
PREFETCH_WAIT = 60.0  # s a prefetch waits for a free slot (other clients', a superseded one's) or a preview's build
SEEDS = 100000  # a random variation's seed is drawn below this (as the page draws one)
RENDER_ORDER = ("left", "right", "top")
JOINTS = [f"{s}_joint{i}" for s in ("left",) for i in range(1, 7)] + ["left_left_finger"] + \
    [f"right_joint{i}" for i in range(1, 7)] + ["right_left_finger"]
IDLE_FROM_REST_S = 1.0  # a chunk after a longer hold starts from rest (the bridge's PAUSED status)
AT_HOME = 0.05  # rad (grippers: fraction): every joint this close to the home pose = the arms are home


def canonical(values) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).reshape(14).copy()
    out[GRIPPERS] = 1.0 - out[GRIPPERS]
    return out


class Job:
    def __init__(self, identity, knots, stationary, skipped=False):
        self.identity, self.knots, self.stationary, self.skipped = identity, knots, stationary, skipped
        self.started, self.done, self.prepared_at = Future(), Future(), time.monotonic()


class DaAbcStation:
    rec_tap = None  # recording: TickRing.push, one row per physics tick (station_server sets / clears it)
    sim_tap = None  # recording: SimStateLog.tap(data), the full sim state at 30 Hz (station_server sets / clears it)
    on_phase = None  # a reset's progress: the phase key, to the driver tab (station_server sets / clears it)

    def __init__(self, task, seed, variant, *, view=True, preset="abc-sim", sim_clock=None, view_port=None):
        from ora.robot.yamctl import LinearChunkPlayback
        from omni_yam.kinematics import YamKinematics

        self.Playback, self.seed = LinearChunkPlayback, int(seed)
        self.kin = YamKinematics(control_dt=CONTROL_DT)
        self.encoder = self.kin.encoder
        m = self.encoder.model
        self.bounds = np.array([m.joint(n).range.copy() if i not in GRIPPERS else [0.0, 1.0] for i, n in enumerate(JOINTS)])
        self.catalog, self.variants = base.task_catalog(), base.hardware_variants()
        self.variant = self._check_variant(variant or "abc_crank")
        if preset not in SIM_PRESETS:
            raise ValueError(f"unknown preset {preset!r} (this station: {', '.join(SIM_PRESETS)})")
        self.mode = PRESETS[preset]  # playground preset: camera preset + sim clock (the model frames / decode: the client)
        self.mode_name, self.preset = preset, self.mode["cameras"]
        self.pipe = self._mode_pipe()  # None: a strict camera preset (the catalog path)
        self.sim_clock = self._check_clock(sim_clock)
        bg = base._backgrounds()
        self.bg_root = bg.ensure_package()
        self.bg_catalog, self.room, self.table = bg.catalog(self.bg_root), bg.UI_ROOM, bg.UI_TABLE
        self.bg_default, self.bg_ui, self.bg_lib, self.bg_pos, self.slots = (bg.DEFAULT_ROOM, bg.DEFAULT_TABLE), (bg.UI_ROOM, bg.UI_TABLE), None, {}, False
        self.view = base.StationView() if view else None  # frames: view_frame (the station server's view thread)
        self.chunk_shown = True  # False from the page's Home / Zero Joint press until that ramp is done
        self.viser = None  # the same view drawn in the browser (WebGL), on a loopback viser server; one camera for both
        if self.view is not None and view_port is not None:
            import viser_view

            self.viser = viser_view.ViserView(view_port, base.STATION_XML, self.view.home, on_camera=self.view.follow, pose=self._pose, pin=base.pin)
            self.view.on_aim = self.viser.aim
        self.lock = threading.Lock()
        self.cam = ThreadPoolExecutor(1, thread_name_prefix="abc-camera", initializer=base.pin, initargs=("camera",))  # owns the EGL contexts
        self.env, self.renderers, self.snap, self.gls, self.timing = None, {}, None, None, {}
        self.timing, self.metrics, self.speed, self.fault, self._phase = {}, None, 1.0, None, None
        self.stop, self.running = False, False
        self.clock, self.stalls, self.stall_s = time.monotonic(), 0, 0.0
        self._open(task)
        self.thread = threading.Thread(target=self._physics, name="abc-physics", daemon=True)
        self.thread.start()

    # scene -------------------------------------------------------------------------------------------------------
    def _check_variant(self, variant):
        if base.parse_variant(variant)[0] not in {v["id"] for v in self.variants}:
            raise ValueError(f"unknown YAM variant {variant!r}")
        return base.canonical_variant(variant)

    @property
    def strict(self):  # the ABC catalog camera path (450x600 renders, then each comm size)
        return self.variant == "abc_crank" and self.pipe is None

    def pipeline(self):
        pipe = self.pipe
        return pipe if pipe is not None else self.default_pipeline()

    def default_pipeline(self, preset=None):
        if self.variant == "abc_crank":
            return [{"source": SOURCE, "render": s, "crop": None, "zoom": 1.0} for s in SHAPES[preset or self.strict_preset]]
        sizes = base.variant_cfg(self.variant).default_camera_sizes()  # ABC + a top swap: the wrists stay on the catalog
        return [{"source": None, "render": tuple(sizes[n]), "crop": None, "zoom": 1.0} if n in sizes
                else {"source": SOURCE, "render": s, "crop": None, "zoom": 1.0} for n, s in zip(CAMERAS, SHAPES[preset or self.strict_preset])]

    @staticmethod
    def _make_env(task, variant, seed, bg_root=None):
        """Build (compile or map from the scene cache) a task's env on a hardware variant; no GL. bg_root: with abc_sim's
        visual-only background quads for the walls and tabletop."""
        with _BUILD, scene_cache.seeded_construction(task):  # one build at a time: both patch abc_sim while they run
            return DaAbcStation._build_env(task, variant, seed, bg_root)

    def task_preview(self, task: str) -> bytes:
        """A top-camera shot (JPEG, PREVIEW_SIZE) of ``task`` at seed 0 on the ABC robot, for the task list's preview:
        from the node-wide cache, else rendered once here on the calling (preview) thread, with its own env and GL
        context: the station's scene, cameras and episode are untouched."""
        import cv2
        import mujoco

        if task not in {t["name"] for suite in self.catalog for t in suite["tasks"]}:
            raise ValueError(f"unknown task {task!r}")
        path = Path(scene_cache.DIR if scene_cache.ENABLED else "/tmp/abc-previews") / "previews" / f"{task}.jpg"
        try:
            return path.read_bytes()
        except OSError:
            pass
        env = self._make_env(task, "abc_crank", 0)
        try:
            env.reset(seed=0, randomize=True)
            renderer = mujoco.Renderer(env.model, *PREVIEW_SIZE)
            try:
                renderer.update_scene(env.data, camera="top")
                image = renderer.render()
            finally:
                renderer.close()
        finally:
            env.close()
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, path)
        return buf.tobytes()

    @staticmethod
    def _build_env(task, variant, seed, bg_root=None):
        import functools

        import abc_sim

        if bg_root is not None:
            make_env = abc_sim.make_env
            abc_sim.make_env = functools.partial(make_env, randomize_background=True, background_seed=0, background_resample="env",
                                                 background_variation_asset_dir=str(bg_root))  # fmt: skip
            try:
                return DaAbcStation._build_env(task, variant, seed)
            finally:
                abc_sim.make_env = make_env
        import view_parts

        cfg = base.variant_cfg(variant)
        crank = functools.partial(view_parts.crank_env, cfg)  # the crank scene, with the camera parts only the 3D views draw
        # inhand_transfer's make_env draws an object for a scene the first reset replaces: seeded, that is one cached scene
        kwargs = {"seed": seed} if abc_sim.resolve_task(task).env_task == "inhand_transfer" else {}
        make = functools.partial(abc_sim.make_env, render_cameras=False, chunk_dim=1, control_decimation=1, **kwargs)
        if variant == "abc_crank":  # the ABC evaluation's scene: abc_sim's own construction
            return make(task=task, environment_factory=crank)
        # Hardware variant scene with one native step per env.step.
        from ora.sim.abc.assets import ensure_scene_assets
        from ora.sim.abc.scene import AbcSceneCfg
        from ora.sim.abc.tasks.registry import resolve_task_spec

        ensure_scene_assets(resolve_task_spec(task).env_task)
        scene = AbcSceneCfg(gripper=cfg.gripper, variant=cfg)
        swap = {"environment_factory": crank} if cfg.gripper == "scene" else {}
        return scene.module_cls(scene).make_env(task, default_factory=lambda name, **options: make(task=name, **{**options, **swap}),
                                                **({} if swap else {"render_cameras": False}))  # fmt: skip

    def _plain(self):  # the reference cell: no background slot quads compiled in
        return (self.room, self.table) == self.bg_default or (self.room == "empty" and self.table == self.bg_default[1])

    def _open(self, task):
        t_open = time.perf_counter()

        import abc_sim

        resolved = abc_sim.resolve_task(task)
        slots = not self._plain()
        self._progress("build")
        env = self._make_env(task, self.variant, self.seed, self.bg_root if slots else None)
        # the new env is built while the old one still runs: a failed build leaves the station as it was (the shared
        # scene images make the overlap ~free); then swap
        with self.lock:
            self.running = False
            self._drop_jobs("scene reloaded")
            old, self.env = self.env, env
        if old is not None:
            self.cam.submit(self._close_renderers).result()
            old.close()
        self.slots = slots
        self.task = resolved.task_spec.name if resolved.task_spec is not None else task
        self.name = f"ABC sim · {self.task}"
        self.env = env
        t_open = time.perf_counter() - t_open
        self._reset(self.seed)
        self.timing["open"] = t_open  # close the old env + build the new one (before the reset)

    # mujoco.Renderer views (default options) on the camera thread, one per
    # source size, all on the station's one GL context (gl_scene.StationGL: one MjrContext per model, mesh display
    # lists reused across switches); update_scene + render per camera, in series; each frame's resize + JPEG runs on
    # a post thread meanwhile.
    def _create_renderers(self):
        import mujoco

        if getattr(self, "post", None) is None:
            self.post = ThreadPoolExecutor(2, thread_name_prefix="abc-cam-post", initializer=base.pin, initargs=("camera",))
        if self.gls is None:
            self.gls = gl_scene.StationGL()
        m = self.snap.model
        walls = [g for g in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in base.CELL_WALLS) if g >= 0]
        sizes = sorted({tuple(c.get("source") or c["render"]) for c in self.pipeline()})  # one view per source size
        self.renderers = dict(self.gls.bind(m, sizes, self._model_edit, walls))  # the cell walls' group is toggled

    @contextlib.contextmanager
    def _model_edit(self):
        """The GL upload edits the model's mesh face counts (restored after); collision reads them, so the physics lock
        is held, and only while no episode runs (yields False: full upload)."""
        self.lock.acquire()
        if self.running:
            self.lock.release()
            yield False
            return
        try:
            yield True
        finally:
            self.lock.release()

    def drain(self):
        """No successor is coming (the driver stopped): queued and playing chunks play out as in real time."""
        with self.lock:
            for job in list(self.jobs.values()) + list(self.pending):
                job.lookahead = False

    def _close_renderers(self):  # drop the model's context (the cached mesh lists and the GL context stay)
        if self.gls is not None:
            self.gls.release()
        self.renderers = {}

    def _progress(self, key):  # a reset's progress (build / reset / gl / show), pushed to the UI's wait box
        if self.on_phase is not None:
            self.on_phase(key)

    def _reset(self, seed):
        self._progress("reset")
        t0 = time.perf_counter()
        with self.lock:
            self.running = False
            self._drop_jobs("episode reset")
            env = self.env
            env.forget_arm_state()
            options = {"randomization": self.randomization} if getattr(self, "randomization", None) else None
            obs = env.reset(seed=int(seed), randomize=True, options=options)[0]

            task_runtime = env._task_runtime
            self.observation_phase = task_runtime if isinstance(task_runtime, ObservationPhaseRuntime) else None
            self.observation_token = None
            if self.observation_phase is not None:
                self.observation_phase.start_observation_phase(env.data)
            t1 = time.perf_counter()
            # the episode's instruction: ora's eval defaults over abc-rigor's native prompt (eval_defaults:
            # three tasks' wording); captures report the current native prompt
            self.prompt = resolve_prompt(self.task, obs["prompt"])
            self.hold = canonical(env.get_state())  # _publish_scene: the hold target is the measured reset pose
            self.home_q = HOME_Q.copy()  # Home: the shared pose (ora.robot.poses), where this reset put the arms
            self.engine, self.had_started, self.homing = None, False, None
            self.tail = self.prev = None  # planner history
            self.idle_since, self.anchor20, self.last_identity = None, None, 0.0
            self.episode_done, self.task_success, self.underflows = False, False, 0
            self.stalls, self.stall_s = 0, 0.0
            self.rt = self.sim_clock == "realtime"  # the chosen clock, from this episode on
            self.bottle_reward = None
            if os.environ.get("ORA_SETTLED_BOTTLES") == "1":
                from ora.sim.abc.bottle_reward import TASK, BottleReward
                if self.task == TASK:
                    self.bottle_reward = BottleReward(env.model)
            self.metrics = self._evaluate()
        # A randomized reset can recompile the scene. Rebuild the camera snapshot and renderers on the current model.
        import mujoco

        env.model.vis.quality.offsamples = 2  # camera_samples
        env.model.light_castshadow[:] = False  # camera_shadows: false (reflections stay on)
        self.snap = SimpleNamespace(model=env.model, data=mujoco.MjData(env.model), cur_step=0)
        t2 = time.perf_counter()
        self._progress("gl")
        self.cam.submit(self._create_renderers).result()  # same context: only the model's lists change
        t3 = time.perf_counter()
        self.bg_pos = {}
        self._apply_background()
        t4 = time.perf_counter()
        self.seed = int(seed)
        r = random.randrange(SEEDS - 2)  # a random variation that is neither this one nor the next: prefetched for
        self.spare = r if r < self.seed else r + 2  # the page's "Change variation seed" (describe()'s spare_seed)
        self._progress("show")
        if self.view is not None:
            self.view.bind(env.model)
        self._show()
        t5 = time.perf_counter()
        self.timing = {"env_reset": t1 - t0, "snap": t2 - t1, "gl": t3 - t2, "background": t4 - t3, "show": t5 - t4}

    def _apply_background(self):
        """Swap room and table images into the slot textures. Studio / white hide the
        quads (plain cell), "empty" also hides the cell walls. Visual only; the renderers re-upload just those textures."""
        import mujoco
        from abc_sim import background as B

        with self.lock:
            m, tids = self.env.model, []
            for name in base.CELL_WALLS:  # group 3 is drawn by neither the cameras nor the viewer
                g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
                if g >= 0:
                    m.geom_group[g] = 3 if self.room == "empty" else 2
            if self.slots and B.has_background_slots(m):
                if self.bg_lib is None:
                    self.bg_lib = B.BackgroundLibrary(self.bg_root, slot_cache=16)
                walls, tables = self.bg_lib.wall_types, self.bg_lib.table_types
                state = {"wallpaper_dir": f"rooms/{self.room if self.room in walls else walls[0]}/a",
                         "table_dir": f"tables/{self.table if self.table in tables else tables[0]}/a"}  # fmt: skip
                tids = B.write_background(m, self.bg_lib.slot_images(state))
                for k in B.SLOTS:
                    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, B.texture_name(k))
                    pos = self.bg_pos.setdefault(g, m.geom_pos[g].copy())
                    show = (self.table in tables) if k == "table" else (self.room in walls)
                    m.geom_group[g] = 2 if show else 3
                    m.geom_pos[g] = pos if show else pos - (0, 0, 50.0)
                mujoco.mj_forward(m, self.env.data)

        def upload():
            self.gls.upload_textures(m, tids)

        if tids:
            self.cam.submit(upload).result()
        if self.view is not None:  # the view's own scene: re-upload at its next frame
            self.view.retexture(tids)

    def _evaluate(self):
        r = self.env.evaluate_task()
        info = {} if r is None else r.to_info(squeeze=True)
        if self.bottle_reward is not None:
            info.update(self.bottle_reward.metrics())
        return {**info, "episode_done": getattr(self, "episode_done", False), "underflows": getattr(self, "underflows", 0),
                "sim_clock": "realtime" if getattr(self, "rt", True) else "lockstep", "stalls": getattr(self, "stalls", 0),
                "stall_s": round(getattr(self, "stall_s", 0.0), 3)}

    def _drop_jobs(self, why):
        for job in list(getattr(self, "jobs", {}).values()) + list(getattr(self, "pending", [])):
            for f in (job.started, job.done):
                if not f.done():
                    f.set_result(None)
        self.jobs, self.pending = {}, collections.deque()

    def _physics(self):
        base.pin("physics")

        next_tick, stalled = time.monotonic(), None
        while not self.stop:
            if not self.running:
                time.sleep(0.005)
                next_tick = time.monotonic()
                continue
            if self.rt:
                now = time.monotonic()
            else:  # lockstep: the sim clock; the world waits (no step, the clock stands still) while a chunk is late
                now = self.clock
                with self.lock:
                    hold = self.running and self._hold_world(now)
                if hold:
                    t = time.monotonic()
                    if hold == "stall":
                        self.stalls += stalled is None
                        self.stall_s += t - (stalled or t)
                        stalled = t
                    time.sleep(0.0005)
                    next_tick = time.monotonic()
                    continue
                stalled = None
            with self.lock:
                if not self.running:
                    continue
                env = self.env
                try:
                    self._stream(now)
                except (ValueError, RuntimeError) as exc:  # LinearHardwareStream: reject, fault, hold the command
                    self.fault = f"FOH playback rejected: {exc}"
                    print(self.fault, flush=True)
                    for job in list(self.jobs.values()) + list(self.pending):
                        for f in (job.started, job.done):
                            if not f.done():
                                f.set_exception(RuntimeError(self.fault))
                    self.jobs, self.pending, self.engine = {}, collections.deque(), None
                t0 = env.data.time
                _, _, terminated, truncated, info = env.step(canonical(self.hold), render_obs=False)
                if self.bottle_reward is not None:
                    self.bottle_reward.step(env.data, info["task_eval"])
                if "task_success" in info:
                    self.task_success = bool(info["task_success"])
                if (terminated or truncated) and not self.episode_done:  # the evaluator ended the episode (task_done)
                    self.episode_done = True
                if abs(env.data.time - t0 - env.model.opt.timestep) > 1e-9:
                    raise RuntimeError("ABC env.step must advance exactly one native step")
                tap = self.rec_tap
                if tap is not None:  # read-only: measured and commanded joints into the recorder's ring
                    tap(time.monotonic(), env.data.time, canonical(env.get_state()), self.hold)
                    sim = self.sim_tap
                    if sim is not None:
                        sim(env.data)
                dt = float(env.model.opt.timestep)
                if not self.rt:
                    self.clock = now + dt
            next_tick += dt
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)

    def _now(self):
        return time.monotonic() if self.rt else self.clock

    def _hold_world(self, now):
        """Lockstep (under the lock): False = step; "idle" = nothing to play; "stall" = sampling at ``now`` would enter
        the active chunk's last FOH interval, which needs the successor's first knot, and no successor is queued."""
        if self.homing is not None:
            return False
        e = self.engine
        if e is None:
            return False if self.pending else "idle"
        if self.pending:
            return False
        gate = e.gate(now)  # yamctl: 0 step, 1 idle, 2 the sample would enter the active chunk's last interval
        if gate == 2:
            job = self.jobs.get(e.active_identity)
            return "stall" if job is not None and getattr(job, "lookahead", True) else False  # sequential: plays out
        return "idle" if gate == 1 else False

    def _stream(self, now):

        if self.homing is not None:
            self.hold, finished = self.homing.sample(now)
            if finished:
                self.homing, f = None, self.home_done
                f.set_result(True)
            return
        if self.engine is None:
            if not self.pending:
                return
            self.engine = self.Playback(CONTROL_DT / self.speed, self.bounds, self.hold, now, recovery=self.had_started, speed=self.speed)
        e = self.engine
        while self.pending and not e.nq:
            job = self.pending.popleft()
            ready = max(job.prepared_at, now) if self.rt else min(job.prepared_at, e.last_time)  # lockstep: on time
            e.enqueue(job.identity, job.knots, ready, stationary_arms=np.asarray(job.stationary, bool))
            self.jobs[job.identity] = job
        before = e.underflows
        self.hold = e.sample(now)
        self.underflows += e.underflows - before  # FOH lookahead not ready at a boundary (late chunk)
        self.had_started = e.started_once
        for identity, row, count, _ in e.events:
            job = self.jobs.get(identity)
            if job is None:
                continue
            if row == 0 and not job.started.done():  # phase-locked capture: copy the state as the chunk starts
                job.started.set_result(self._copy())
            if row == count:
                self.metrics = self._evaluate()
                job.done.set_result(self.metrics)
                del self.jobs[identity]
        e.events.clear()
        idle = e.active_identity is None and not e.nq and not self.pending
        self.idle_since = (self.idle_since or now) if idle else None

    def submit(self, actions, speed: float = 1.0, lookahead: bool = True) -> Job:
        """``lookahead``: a successor is planned while this chunk plays (pipelined), so lockstep waits for it at the
        chunk's last interval; False (sequential: the next observation follows this chunk) plays it to completion."""
        actions = np.asarray(actions, np.float64).reshape(-1, 20)
        if self.anchor20 is None:  # planned before a home / reset: stale, never executed
            job = Job(0.0, None, None, skipped=True)
            job.started.set_result(None)
            job.done.set_result({**(self.metrics or {}), "skipped": "chunk planned before home / reset"})
            return job
        with self.lock:
            now = self._now()
            measured = canonical(self.env.get_state())
            rest = self.engine is None or (self.idle_since is not None and now - self.idle_since > IDLE_FROM_REST_S)
            seed = measured if self.tail is None else self.tail
            previous = None if rest else self.prev
            anchor = self.anchor20
            observation_phase, observation_token = self.observation_phase, self.observation_token
        t0 = time.monotonic()
        knots, stationary = self.kin.plan(actions, anchor, seed, previous)
        self.timing = {"plan_ms": (time.monotonic() - t0) * 1e3, "fast_ik": self.kin._fast is not None}
        with self.lock:
            if observation_phase is self.observation_phase and observation_phase is not None and observation_token is not None:
                observation_phase.acknowledge_observation(self.env.data, observation_token)
                if observation_token == self.observation_token:
                    self.observation_token = None
            if self.engine is not None and speed != self.speed and self.engine.active_identity is None and not self.engine.nq:
                self.engine = None
            if self.engine is None:
                self.speed = float(speed)
            identity = max(time.monotonic(), self.last_identity + 1e-6)
            self.last_identity = identity
            job = Job(identity, np.asarray(knots, np.float64), stationary)
            job.lookahead = bool(lookahead)
            if not self.rt:
                job.prepared_at = self.clock
            self.tail, self.prev = job.knots[-1].copy(), job.knots[-2].copy()
            e = self.engine
            if e is None or (e.active_identity is None and not e.nq and not self.pending):
                # Late (or first) chunk: the robot holds and LinearChunkPlayback first blends one period (or the
                # bootstrap ramp) into knot 0 before the chunk "starts". Capture now, from the held pose, instead of
                # after that blend (the 33 ms chunk-start wait); motion is unchanged. On-time chunks keep
                # capture at the chunk boundary (row 0).
                job.started.set_result(self._copy())
            self.pending.append(job)
            self.running = True
        for view in (self.view, self.viser) if self.chunk_shown else ():
            if view is not None:
                view.predictions(actions, anchor)
        return job

    def execute(self, actions, anchor, on_tick, speed: float = 1.0, on_start=None):
        """Blocking form (station servers without ``submit``): plan, play, and return the chunk-end metrics."""
        job = self.submit(actions, speed)
        snap = job.started.result()
        if on_start is not None:
            self._phase = snap
            on_start()
        while not job.done.done():
            time.sleep(1 / 30)
            on_tick(self.metrics)
        return job.done.result()

    def _copy(self):  # under the physics lock, copy the model state and its visible observation token together
        import mujoco

        m = self.env.model  # a ring of reused MjData (no ~1 ms allocation on the physics thread per chunk start); a
        ring = getattr(self, "_ring", None)  # slot is free once _render copied it, long before 8 more chunks start
        if ring is None or ring[0] is not m:
            ring = self._ring = [m, [mujoco.MjData(m) for _ in range(8)], 0]
        d = ring[1][ring[2] % 8]
        ring[2] += 1
        mujoco.mj_copyData(d, m, self.env.data)
        # the prompt: task runtimes (multi-drawer search) advance it during the episode (env.step syncs it)
        token = self.observation_phase.observation_token(d) if self.observation_phase is not None else None
        return d, self.env.cur_step, canonical(self.env.get_state()), time.monotonic(), m, self.env.prompt, token

    @staticmethod
    def _finish(im, size, jpeg):  # post thread: wrists PIL-bilinear to their comm size, then the JPEG
        from PIL import Image

        if size != SOURCE:  # "abc-sim": no resize
            im = np.asarray(Image.fromarray(im).resize((size[1], size[0]), Image.Resampling.BILINEAR))
        return im, (jpeg(im) if jpeg is not None else None)

    @staticmethod
    def _finish_pipe(im, cam, jpeg):  # post thread: the camera pipeline (UI camera presets / variants)
        im = np.ascontiguousarray(base.model_input(im, cam))
        return im, (jpeg(im) if jpeg is not None else None)

    def _render(self, snap, jpeg=None):  # camera thread (self.cam): one capture at a time
        import mujoco

        data, step, positions = snap[:3]
        if snap[4] is not self.snap.model or self.gls.model is not self.snap.model:  # a reset swapped the scene
            raise RuntimeError("capture of a replaced scene (reset in progress)")
        mujoco.mj_copyData(self.snap.data, self.snap.model, data)
        self.snap.cur_step = step
        mujoco.mj_forward(self.snap.model, self.snap.data)
        for attempt in range(GL_REBUILDS + 1):
            try:
                return self._render_views(positions, jpeg)
            except gl_scene.ContextLost as e:  # a GPU fault (Xid) reset the context: rebuild, render the same snapshot
                self.gl_resets = getattr(self, "gl_resets", 0) + 1
                print(f"[abc_da] {e} on GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} (reset {self.gl_resets}); "
                      f"rebuilding the renderers", flush=True)
                self.gls.abandon()
                self.gls = None
                if attempt == GL_REBUILDS:  # the GPU keeps resetting: fail this capture, the station stays up
                    raise RuntimeError(f"GPU keeps resetting graphics contexts ({self.gl_resets} resets): {e}") from e
                time.sleep(0.5 * (attempt + 1))
                self._create_renderers()

    def _render_views(self, positions, jpeg):  # camera thread: self.snap.data is posed
        shots, strict, pipe = {}, self.strict, self.pipeline()
        for cam in RENDER_ORDER:  # wrists first: their resize overlaps the top render, the top's JPEG is last and short
            c = pipe[CAMERAS.index(cam)]
            hw = tuple(c.get("source") or c["render"])
            r = self.renderers[hw]
            r.update_scene(self.snap.data, camera=cam)
            im = np.asarray(r.render(), np.uint8)
            self.gls.check()
            if im.shape != (*hw, 3):
                raise ValueError(f"ABC camera {cam!r} produced {im.shape}")
            shots[cam] = self.post.submit(self._finish, im, SHAPES[self.preset][CAMERAS.index(cam)], jpeg) if strict else \
                self.post.submit(self._finish_pipe, im, c, jpeg)
        state = np.asarray(self.encoder.encode(positions), np.float32)  # proprio comm is float32
        shots = [shots[c].result() for c in CAMERAS]
        return [x[0] for x in shots], state, [x[1] for x in shots]

    def _observe(self, snapshot, jpeg=None):  # camera thread
        if snapshot is None:
            with self.lock:
                snapshot = self._copy()
        images, state, jpegs = self._render(snapshot, jpeg)
        with self.lock:
            self.anchor20 = state.astype(np.float64)  # the observation anchoring the next chunk
            self.observation_token = snapshot[6]
        return {"images": images, "state": state, "q": snapshot[2].astype(np.float32), "metrics": self.metrics,
                "jpegs": jpegs, "t_copy": snapshot[3], "prompt": snapshot[5]}

    def capture(self, snapshot=None, jpeg=None) -> dict:
        """The observation for the next chunk: ``snapshot`` = a chunk-start copy (phase-locked), else the state now.
        ``jpeg(image) -> bytes``: also JPEG-encode each camera on the post threads (``jpegs``)."""
        if snapshot is None and self._phase is not None:  # blocking execute's on_start: its chunk-start copy
            snapshot, self._phase = self._phase, None
        return self.cam.submit(self._observe, snapshot, jpeg).result()

    def capture_started(self, job, jpeg) -> Future:
        """``capture`` for ``job``'s chunk start, begun by the thread that copies the state (a callback on
        job.started): no hop through the event loop or the station thread before the render."""
        out = Future()

        def done(f):
            exc = f.exception()
            out.set_exception(exc) if exc is not None else out.set_result(f.result())

        def go(f):
            exc = f.exception()
            if exc is not None:
                return out.set_exception(exc)
            if f.result() is None:  # dropped by a reset / home: no capture (the scene may be mid-swap)
                return out.set_result(None)
            try:
                self.cam.submit(self._observe, f.result(), jpeg).add_done_callback(done)
            except RuntimeError as e:  # the station is closing
                out.set_exception(e)

        job.started.add_done_callback(go)
        return out

    # UI station surface ---------------------------------------------------------------------------------------------
    def joints(self):
        with self.lock:
            return canonical(self.env.get_state()).astype(np.float32)

    def views(self):
        return self.capture_view()

    def frames(self):
        return self.capture_view()

    def capture_view(self):
        with self.lock:
            snapshot = self._copy()
        return self.cam.submit(self._render, snapshot).result()[0]  # (display: views / frames)

    def _pose(self):  # the sim's model and state now (qpos + mocap), for the browser's own view
        with self.lock:
            return (self.env.model, self.view.snapshot(self.env.data)[2]) if self.env is not None else (None, None)

    def _show(self):
        """The browser's own 3D view (viser): this reset's scene at its pose, built and sent on the view's scene thread."""
        if self.viser is None:
            return
        with self.lock:
            pose = self.view.snapshot(self.env.data)[2]
        self.viser.show(self.env.model, pose, self.view.scene, self.view.touch)

    def view_frame(self, last):
        """The 3D view's next frame (BGR) and its key, or (None, last) while it would show what ``last`` showed. The
        station server's view thread: the pose is copied under the physics lock, the frame drawn here on the view's own
        Vulkan context (filament_view; never the cameras' GL thread)."""
        v = self.view
        if v is None:
            return None, last
        with self.lock:
            m = self.env.model if self.env is not None else None
            if m is None or self.snap is None or self.snap.model is not m or v.model is not m:
                return None, last  # a scene being built
            snap = v.snapshot(self.env.data)
        if not v.changed(last, m, snap):
            return None, last
        return v.frame(m, v.posed(m, snap[2])), (*snap, m)

    def zero(self, on_tick, speed: float = 1.0, **_):
        """Zero Joint: poses.ZERO_Q (all 14 joints to 0, grippers open), the same bounded ramp as Home."""
        return self.home(on_tick, speed, target=ZERO_Q.copy())

    def home(self, on_tick, speed: float = 1.0, target=None, if_away: bool = False, **_):
        """Ramp the command to Home (poses.HOME_Q, the reset pose; or ``target``) with grippers open: the real station's rest ramp
        (yamctl.rest_ramp, >= 3 s; the UI speed is not used); planner and playback restart from rest.
        ``if_away`` (a new run starts from home): nothing happens when the arms are there already."""
        from ora.robot.yamctl import rest_ramp

        if if_away and float(np.max(np.abs(self.joints() - self.home_q))) < AT_HOME:
            return {**(self.metrics or {}), "at_home": True}
        t0 = time.monotonic()
        self.hide_chunk()
        with self.lock:
            self._drop_jobs("home")
            self.engine, self.tail, self.prev, self.anchor20 = None, None, None, None
            self.observation_token = None
            self.had_started = False
            self.home_done = Future()
            self.homing = rest_ramp(self.hold, self.home_q if target is None else target, self._now())
            self.running = True
        while not self.home_done.done():
            time.sleep(1 / 30)
            on_tick(self.metrics)
        time.sleep(0.2)  # settle
        self.timing = {"home_ms": (time.monotonic() - t0) * 1e3}
        self.chunk_shown = True
        return self.metrics

    def hide_chunk(self) -> None:
        """The predicted chunk's dots off, and none drawn until the Home / Zero Joint ramp is done (the page calls this
        the moment the button is pressed: the ramp itself waits for the chunk being played)."""
        self.chunk_shown = False
        for view in (self.view, self.viser):
            if view is not None:
                view.predictions(np.zeros((0, 20)), None)

    def _supersede(self) -> int:
        """A new prefetch generation: one still waiting does not start, one under way stops after the scene it is on
        (what it would compile next is for the state this client is leaving)."""
        self._prefetch_n = n = getattr(self, "_prefetch_n", 0) + 1
        if (stop := getattr(self, "_prefetch_stop", None)) is not None:
            stop[0] = 1
        return n

    def reset(self, seed, task, variant=None, randomization=None) -> dict:
        """``randomization``: abc_sim's reset request for this and later resets (e.g. {"nut_count": 20}), None = the task's own."""
        t0 = time.perf_counter()
        self.randomization = randomization or None
        self._supersede()  # no prefetch during this reset
        if seed is not None:
            self.seed = int(seed)
        else:  # a new task starts on the prewarmed seed 0 (a cached scene); a reset steps to the prefetched next seed
            self.seed = 0 if task and task != self.task else self.seed + 1
        variant = self._check_variant(variant) if variant else self.variant
        if variant != self.variant:  # new hardware: its default cameras, a new scene
            prev = self.variant, self.preset, self.pipe
            self.variant, self.preset = variant, self.mode["cameras"]
            self.pipe = self._mode_pipe()
            try:
                self._open(task or self.task)
            except Exception:
                self.variant, self.preset, self.pipe = prev  # the old scene still runs
                raise
        elif task and task != self.task:
            self._open(task)
        else:
            self._reset(self.seed)
        self.timing["total"] = time.perf_counter() - t0  # the reset's own phases are the other entries
        _trim()
        self._prefetch_next()
        return self.describe()

    def _prefetch_next(self):
        """Speculatively compile, into the shared cache, the scenes the next click needs while this client is idle: the
        next reset's (seed + 1, the UI's reset), a random variation's (the spare seed, which the page's "Change
        variation seed" picks first) and this task + seed on every other Robot-panel combination (a robot swap keeps
        task, seed and background), so each is a cached scene by the time it is asked for. Off the
        reset's reply: a moment later one forked copy of the station fans out into compile workers and exits (the cache
        is content-keyed: a wrong guess costs a compile and is the first scene evicted), one worker per free node-wide
        slot (scene_cache.prefetch_slot(); with none free it waits for one), on the cores for background compiles
        (PLAYGROUND_CPUS_COMPILE) when given; skipped mid-episode, and the next reset supersedes it."""
        if not scene_cache.ENABLED or os.environ.get("ABC_PREFETCH", "1") != "1":
            return
        n = self._supersede()

        def later():
            time.sleep(PREFETCH_DELAY)  # the reply, the page's first frames and the 3D view's new scene go first
            if n == self._prefetch_n:
                self._prefetch(n)

        threading.Thread(target=later, name="abc-prefetch", daemon=True).start()

    def _prefetch(self, n):
        others = (v for v in base.panel_variants() if v != self.variant)
        jobs = [self.seed + 1, self.spare, *others]  # a seed: on this robot; a variant: this task and seed on it
        slots, pid, t0 = [], None, time.monotonic()
        stop = mmap.mmap(-1, 1)  # shared with the workers: set, they take no further scene
        try:
            while pid is None and n == self._prefetch_n and not self.running and time.monotonic() - t0 < PREFETCH_WAIT:
                while len(slots) < PREFETCH_JOBS and (slot := scene_cache.prefetch_slot()) is not None:
                    slots.append(slot)
                if slots:
                    # physics is between steps (and idle: an episode never runs right after a reset), and no build is
                    # under way in another thread (a task preview's): the child must not inherit its lock or patches
                    with self.lock:
                        if not self.running and self.env is not None and _BUILD.acquire(blocking=False):
                            try:
                                self._prefetch_stop = stop  # before the check: a reset from here on finds it
                                if n == self._prefetch_n:
                                    with warnings.catch_warnings():
                                        warnings.simplefilter("ignore", DeprecationWarning)
                                        pid = os.fork()
                                    if pid == 0:  # child: compile only (no GL, no locks, no station threads)
                                        self._prefetch_child(jobs, slots, stop)
                            finally:
                                _BUILD.release()
                if pid is None:
                    time.sleep(0.25)  # no slot is free yet, or a preview is being built
            if pid:
                os.waitpid(pid, 0)
        finally:
            if getattr(self, "_prefetch_stop", None) is stop:
                self._prefetch_stop = None
            for slot in slots:
                scene_cache.release_slot(slot)

    def _prefetch_child(self, jobs, slots, stop):
        try:
            os.nice(10)
            base.pin("compile")
            scene_cache.own_slots(slots)  # not the slots of a superseded prefetch that is still on its last scenes
            scene_cache.FORK, scene_cache.SPECULATIVE = False, True
            k, kids, n = 0, [], len(slots)
            for i in range(1, n):  # the other workers: each its share of the jobs
                if (kid := os.fork()) == 0:
                    k, kids = i, []
                    break
                kids.append(kid)
            for job in jobs[k::n]:
                if stop[0]:  # superseded
                    break
                try:
                    if isinstance(job, int):
                        self.env.reset(seed=job, randomize=True)
                    else:
                        self._make_env(self.task, job, self.seed, self.bg_root if self.slots else None).reset(seed=self.seed, randomize=True)
                except Exception:  # noqa: BLE001 - a scene that does not build: the others still do
                    pass
            for kid in kids:
                os.waitpid(kid, 0)
        finally:
            os._exit(0)

    def set_cameras(self, preset, cameras):
        """The ``abc`` adapter's camera presets: "abc-sim" (abc_crank's catalog path; another variant: its
        default), a named preset, or per-camera {render: [h, w], crop: [x, y, w, h] | None, zoom}. Only the renderers
        change; the episode continues."""
        if preset in SHAPES and not cameras:
            pipe = None
        elif preset in base.CAMERA_PRESETS and not cameras:
            pipe = [{"source": None, **c} for c in base.CAMERA_PRESETS[preset]]
        else:
            if not cameras or len(cameras) != 3:
                raise ValueError("cameras needs three {render, crop, zoom}")
            pipe = [{"source": c.get("source"), "render": tuple(int(v) for v in c["render"]), "zoom": float(c.get("zoom", 1.0)),
                     "crop": tuple(int(v) for v in c["crop"]) if c.get("crop") is not None else None} for c in cameras]  # fmt: skip
        for name, c in zip(("Top", "Left wrist", "Right wrist"), pipe or ()):
            if errors := base.pipeline_errors(c):
                raise ValueError(f"{name}: " + "; ".join(errors))
        self._native(pipe)

        def swap():  # same model and context: only the views change (no upload)
            self.pipe = pipe
            self._create_renderers()

        self.preset = preset if pipe is None or preset in base.CAMERA_PRESETS else "Custom"
        self.cam.submit(swap).result()  # between captures (the camera thread renders one at a time)
        return self.describe()

    def _native(self, pipe):
        if pipe is not None and self.variant != "abc_crank":  # calibrated sensors render only their native aspect
            sensors = base.variant_cfg(self.variant).resolved_cameras()
            for key, c in zip(CAMERAS, pipe):
                c["source"] = base.native_source(sensors[key].resolution, c["render"]) if key in sensors else None
        return pipe

    def _mode_pipe(self):
        """The playground preset's cameras on this hardware: None = the catalog path (abc-sim), else its pipeline."""
        name = self.mode["cameras"]
        return None if name in SHAPES else self._native([{"source": None, **c} for c in base.CAMERA_PRESETS[name]])

    def _check_clock(self, clock):
        clock = clock or self.mode["sim_clock"]
        if clock not in SIM_CLOCKS:
            raise ValueError(f"unknown sim clock {clock!r} ({', '.join(SIM_CLOCKS)})")
        return clock

    def set_preset(self, name, sim_clock=None):
        """A playground preset (presets.py): its camera preset now, its sim clock from the next reset."""
        if name not in SIM_PRESETS:
            raise ValueError(f"unknown preset {name!r} (this station: {', '.join(SIM_PRESETS)})")
        self.mode, self.mode_name = PRESETS[name], name
        self.sim_clock = self._check_clock(sim_clock)  # from the next reset
        return self.set_cameras(self.mode["cameras"], None)

    @property
    def strict_preset(self):  # the catalog camera preset (SHAPES): the playground preset's own, else abc-sim
        return self.mode["cameras"] if self.mode["cameras"] in SHAPES else "abc-sim"

    def background(self, room, table):
        ids = {k: {x["id"] for x in self.bg_catalog[k]} for k in ("rooms", "tables")}
        if room and room not in ids["rooms"] or table and table not in ids["tables"]:
            raise ValueError(f"unknown background {room or table!r}")
        if (room or self.room, table or self.table) == (self.room, self.table):
            return self.describe()
        prev, (self.room, self.table) = (self.room, self.table), (room or self.room, table or self.table)
        if self.slots == self._plain():  # slot quads in or out (the plain cell is the reference scene): new episode, same seed
            try:
                self._open(self.task)
            except Exception:
                self.room, self.table = prev  # the old scene still runs
                raise
        else:
            self._apply_background()
            if self.viser is not None:  # the meshes that changed again (walls, table); the arms and objects stay
                self.viser.refresh_fixed(self.env.model)
        _trim()
        return self.describe()

    def describe(self) -> dict:
        pipe = self.pipeline()
        wire = [base._wire(c) for c in pipe]
        gripper = base.variant_cfg(self.variant).gripper
        return {"task": self.task, "prompt": self.prompt, "state_dim": 20, "seed": self.seed, "spare_seed": self.spare,
                "gripper": "crank" if gripper == "scene" else "linear", "variant": self.variant,
                "shapes": [(*base.pipeline_out(c), 3) for c in pipe],
                "camera_pipeline": {"preset": self.preset, "cameras": wire},
                "camera_presets": [{"name": k, "cameras": [base._wire(c) for c in self.default_pipeline(k)]} for k in SHAPES]
                + [{"name": k, "cameras": [base._wire({"source": None, **c}) for c in v]} for k, v in base.CAMERA_PRESETS.items()],
                "catalog": self.catalog, "variants": self.variants, "arms": base.ARMS, "hardware": base.hardware_options(self.variant),
                "preset": self.mode_name, "presets": {k: PRESETS[k] for k in SIM_PRESETS}, "sim_clock": self.sim_clock,
                "sim_clocks": SIM_CLOCKS,
                "view": self.view.describe() if self.view else None, "view_port": self.viser.port if self.viser else None,
                "backgrounds": self.bg_catalog, "room": self.room, "table": self.table}

    def close(self):
        self.stop = True
        self._supersede()  # a prefetch under way stops after the scenes it is on
        self.thread.join(timeout=2)
        self.cam.submit(lambda: (self._close_renderers(), self.gls and self.gls.close())).result()
        self.env.close()
        if self.view is not None:
            self.view.close()
        if self.viser is not None:
            self.viser.close()


_libc = None


def _trim():
    """Return the switch's freed heap to the OS (glibc keeps it otherwise: ~1 GB per client after a few scenes)."""
    global _libc
    try:
        if _libc is None:
            import ctypes

            _libc = ctypes.CDLL("libc.so.6")
        _libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass


def make(args) -> DaAbcStation:
    return DaAbcStation(args.task, args.seed, args.variant or "abc_crank", view=args.view,
                        preset=args.preset or "abc-sim", sim_clock=args.sim_clock, view_port=getattr(args, "view_port", None))

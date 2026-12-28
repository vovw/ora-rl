# SpongeBench-30 v1

Each policy receives the same 30 initial MuJoCo states in the same order. Each state has an anchored cardboard box, two YAM arms at the original home pose, and 4–6 smiley balls. The assignment was frozen before the first policy call. The manifest is `ora_sim/ora_sponge_scene/spongebench-30-v1.json` (SHA-256 `739510680a340edc2a1a50a69fb26cdc3d9819b2ac1b2562ee0f89147a01b95f`). Do not add these layouts to the training pool.

|Suite|Episodes|Left + right|Constraint|
|---|---:|---|---|
|A|6|2 + 2|Full spheres inside the policy crop with margin|
|B|6|2 + 2|Three projected centers in crop. The fourth ball can be partially visible. The missing center alternates sides.|
|C|3|1 + 3|Right-heavy|
|D|3|3 + 1|Left-heavy|
|E|3|2 + 2|Each pair has centers 72–84 mm apart|
|F|3|2 + 3, 3 + 2, 2 + 3|Five balls|
|G|3|3 + 3|Six balanced|
|H|3|2 + 4, 4 + 2, 2 + 4|Six asymmetric|

The other suites keep every center in the crop, though sphere edges may be clipped. Each policy encounters 135 balls. The scene generator uses seeds 3001001–3001030, marked D435 polygons and box yaw perturbations up to 0.05 radians. It rejects overlap and compares four-ball starts against the original 100-layout gallery covering the six training batches and the previous ten-seed comparison. The manifest stores the exact poses, including box position and quaternion before the arm and ball coordinates. Seeds alone are insufficient to recreate a scene in the old gallery sampler.

## Protocol

The target is all balls released and fully contained at one five-action boundary by 60 simulated seconds. No hold interval. Arm clearance stops, early policy stops, timeouts and stationary holds count as attempts. Transport failures leave an incomplete trial to resume. The box is anchored and contacts remain active. The client preflights each chunk at a 30 mm inter-arm margin. A fresh policy context is requested per scene. No mid-episode prompt changes or retries. The stock FP8 and merged Update 6 FP8 endpoints use 65,536 tokens, 0.1 text temperature, 0.6 action temperature, the same YAM Box bridge and current-observation mode. The HTTP bridge does not expose the policy sampling seed, so random choices may differ. Only one attempt per scene is collected.

The dashboard's strict SR also requires zero sampled ticks touching the box and zero ticks with both arms contacting balls. These checks at 30 Hz cannot detect all contacts between ticks or simultaneous free-space motion. The normalized placement metric averages each trial's fraction placed. The sum of balls placed divided by 135 is a separate count-weighted measure. Four-ball timing rewards use the original 15/30/45/60 second deadlines. Five- and six-ball scores use occupancy fraction only. Success time averages successful attempts. Paired wins compare binary success, including ties where both fail. Compare within suites before drawing conclusions from aggregate metrics.

## Run from the repository root

Use an idle policy endpoint. Do not run Karma or a second inference client concurrently. The scene builder and viewer do not connect to hardware.

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
py=envs/abc-sim/.venv/bin/python
"$py" -m pytest -q modal_dev/tests/test_sponge_{bench,reward}.py
"$py" -m scripts.real2sim.sponge_bench build
"$py" -m scripts.real2sim.sponge_bench report
```

Run the viewer with `~/karma/.venv/bin/python scripts/real2sim/sponge_bench_view.py` on port 8089. The optional W&B logger for this workspace runs separately with `~/.local/share/sponge-wb/bin/python scripts/real2sim/sponge_bench_wandb.py`. It uploads metrics and paired CSV only. Keep the W&B ID for resume.

With a verified base endpoint on Yambox port 18232 run `"$py" -u -m scripts.real2sim.sponge_bench base`. With the verified Update 6 endpoint on 18202 use the same command ending in `update6`. A port alone does not identify a model. The watcher in `scripts/real2sim/sponge_bench_switch.sh` is specific to this OMEN setup, the existing SSH master, both forwards, the base tmux job named spongebench-base, and the Update 6 deployment directory. It checks the base log for completion before switching.

Files are under `outputs/spongebench-30-v1/`. Each model has an MP4 per scene (combined pre-JPEG camera views at 6 Hz and a final rendered frame), a trace.npz per episode including proposed and executed actions, simulation states and rewards, and results.json. Paired.csv and summary.json refresh at episode boundaries. The first seven pose values preserve the mocap box pose. To resume an interrupted model, rerun its command. Only completed, matching records are skipped.

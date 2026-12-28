> **Looking for SpongeBench-30?** The [fork guide](../../docs/spongebench/README.md) covers the published anchored-box comparison, hardware trials, installation and training. The notes below describe the original scene and standalone exports.

# Four-bottle scene preview

From the repository root with ABC-Sim and the i2rt_yam assets installed, run

```sh
envs/abc-sim/.venv/bin/python scripts/real2sim/spawn.py
```

Edit scene.json and rerun to refresh outputs/real2sim. Use --config and --out for additional layouts. The XML references this checkout's robot assets by absolute path. Regenerate after moving machines. Load the home keyframe to use the reference arm pose. The preview advances physics for 0.5 seconds and renders the three ABC cameras at 600 × 450. Open index.html locally or serve that output directory on loopback.

## Measuring a layout

Use millimetres and grams. Facing the table from the robot bases, X points away from the bases, Y to the robot's left, Z up. Table center_xy_mm is in ABC world coordinates. Keep the base locations in mind when moving the table. surface_z_mm is the height of the top face in that same world frame. size_xyz_mm is front-to-back depth, left-to-right width and slab thickness.

Object xy_mm is relative to the table center. Measure from the near and right edges, then subtract half the depth and half the width respectively. A bottle's XY is halfway between its cap end and base end. At zero yaw the cap points along +X. Positive yaw rotates toward +Y. All bottles start on their sides. Box inside_xyz_mm is the clear opening along local X and Y and the interior height. Wall thickness also sets floor thickness. The box can move. These are example dimensions, approximate inertias and uniform colors. RGB material values change under illumination.

## Comparing frames

Take top and wrist frames at the same measured joint pose. Match the camera field of view and crop before comparing edges. The overlay slider blends photos selected locally in the browser. A 16:9 source needs camera calibration and a matching render pipeline to compare accurately with a 4:3 preview.

## Scope

Standalone MuJoCo preview only. ABC's round-bin evaluator and native randomizer are incompatible with this scene. For RL, register a separate task, sample only feasible tabletop positions, and compute membership using each bottle's center in the box frame. The origin is at the outside bottom of the box. Require local Z between the floor thickness and that thickness plus inside height, and absolute X and Y below half the corresponding interior spans. Keep the release and dwell checks. Verify the evaluator on edge, corner, held and bounce-out cases before training.

## I2RT YAM Box Home comparison

Run these from the repository root with the ABC-Sim environment installed.

```sh
python3 scripts/real2sim/fetch_i2rt.py
envs/abc-sim/.venv/bin/python scripts/real2sim/fit_home.py
```

The first command verifies the [I2RT station model](https://github.com/i2rt-robotics/i2rt/tree/efd1e43186abfc5a9659d8d50823dbc900198447/i2rt/robot_models/station/yambox_linear_4310_d405_mf118) and mesh Git object IDs against i2rt_assets.json and caches them with the upstream license. The second builds outputs/home-fit/scene.xml and the comparison page from the local Home capture. Use the home keyframe. The default spacing is 610 mm. The two comparison variants move the bases and attached wrist cameras. The MF118 is omitted in favor of the fitted D435 pose. Wrist cameras use the I2RT optical frames and the measured D405 pinhole intrinsics.

This is a pose preview. The upstream model provides kinematics. We use gravity compensation and ABC position actuators, and exclude adjacent base and first-link mesh overlap. The contact behavior and actuator response have not been validated against physical trajectories. This preview is separate from the live controller and ABC training station.

## Ten Quest demonstrations with Karma

From this repo, preview the station-specific command with
`~/karma/.venv/bin/python -m scripts.real2sim.collect`. The launcher looks up
the calibrated RealSense serials and prints the corresponding Karma ASIC IDs.
It requires the local Karma checkout with the recording options
`--ora-home` and `--camera-size`. The live invocation replaces the launcher
process with Karma's CLI. Karma runs preflight, Viser on port 8080, USB Quest,
and its standard LeRobot v3 recorder.

Connect the Quest and clear both arm paths before running the following.
The arms move to Ora Home automatically at startup.

```sh
~/karma/.venv/bin/python -m scripts.real2sim.collect --live
```

Wait for Ready. Right B starts a take or discards and restarts an open take.
Hold still for two seconds before picking up the bottles. After placing them,
open the grippers while clutched, move clear of obstacles, release the clutches
and click each thumbstick to return that arm to Home. The thumbstick controls
arm joints only. Wait for both arms to settle, then press Left Y to save.
Karma accepts the buttons at any pose. The arms remain live between takes.
Keep people clear of moving arms. On the tenth save or Ctrl+C, Karma parks and
disables motors. Interrupting parking can disable motors in place.

After shutdown, run `~/karma/.venv/bin/python -m scripts.real2sim.check_trials --snapshots`.
The checker expects both ends at Home, 30 Hz, and all three 1280 × 720 views.
The loop clock records software sampling time. It does not measure sensor exposure time.

### Ora bottle demo start

Use `~/karma/.venv/bin/python -m scripts.real2sim.collect --bottle-home --live`
to select Karma's `--ora-bottle-home` for startup and thumbstick returns.
The target is command row 62 at the first observation in the public
[bottle-unscrew YAM Box demo](https://ora-omni.github.io/demos/bottle-unscrew/episode.json).
It is an inference example. Ora's training reset distribution is unknown.
Keep the generated `-demo` directory suffix so the checker selects the correct target.
Without this option, the launcher retains Playground Home.

Run `~/karma/.venv/bin/python -m scripts.real2sim.compare_home` after rebuilding
the home scene to refresh the [start comparison](http://localhost:8676/starts/).

### Episode 1 visual reconstruction

The December 19 run ending in 013619-059653-demo has manually annotated box
corners in fit_trials.py. The annotations are specific to these frames.
From the repo root, with the original home-fit/scene.xml and recorded
intrinsics in place, use

```sh
~/karma/.venv/bin/python -m scripts.real2sim.trial_frames
OPENBLAS_NUM_THREADS=1 envs/abc-sim/.venv/bin/python scripts/real2sim/fit_trials.py
```

This rebuilds [the comparison](http://localhost:8676/episode1/) under
outputs/home-fit/episode1. The original scene remains the reference for
nominal camera frames and gripper landmarks. The fit uses measured q14 at
row zero for all ten takes. The first seven constrain extrinsics and
effective base separation. In the last three the D435 corners locate the
box, and the visible D405 corners test reprojection. The fit assumes the box
sits flush on the table. The scene builder adds 1 mm of initial clearance.
The last take has a rotated box. Error summaries use the visible annotated
corners only. The estimated spacing can absorb errors in the camera mounts
and kinematics. Do not use it as a hardware measurement.

Load keyframe 0 from episode1/scene.xml on this machine. The XML uses the
local I2RT mesh cache. Wrist lens remapping, area light sampling, gain and
the Ora top crop are applied by the renderer in fit_trials.py. The scene is
for checking the start image. Contact dynamics and moving frames remain
unvalidated.

## Runnable physical simulation

[Open the local player](http://localhost:8676/episode1/sim/) or read [SIM.md](SIM.md) for the scripted task, episode replay, setup and limitations. After rebuilding the videos, run `bash scripts/real2sim/package_sim.sh` to refresh the download.

### Local GPU evaluation

Run `bash scripts/real2sim/deploy_4090.sh` on Yambox to send the simulation
to the configured `ORA_SSH_HOST` using SSH. It creates a fresh directory under ~/ora-bottles,
uses the existing ~/Ora FP8 setup and runs a 24-chunk (4 s) closed-loop check.
A private loopback WebSocket is stopped at exit. No physical station runs.
A headless test with identity actions first checks the three renderers and IK.
The second phase uses model outputs, 5×20 per chunk, and joint target
interpolation at a simulated 30 Hz. The trace returns to Yambox for MP4
rendering. The overhead replay shows the full frame, while inference receives
the Ora crop. Containment checks require both bottles upright for one second.
A short run checks integration and initial motion, not the full task.

If the GPU has an existing dedicated Ora WebSocket, run
`ORA_WS=ws://127.0.0.1:PORT bash scripts/real2sim/rtx_run.sh` directly in the
installed simulation directory. An HTTP-only /act bridge cannot serve this client.

### Two-bottle GRPO smoke test

The Modal trainer selects the offline station `yam_bottles` for task
`yam_two_bottles`. Its prompt is “Stand both bottles upright in the cardboard
box, one at a time.” Each rollout opens a fresh context. Seed 0 reproduces
the measured scene. Other seeds perturb each bottle by up to 20 mm per axis,
the box by 10 mm per axis, and its yaw by 3 degrees. The station returns
the post-action observation after each group of five actions.

Use the following commands from the repository root to repeat the test.
The final command starts a paid H100 job with a 900-second budget guard.

```bash
python3 scripts/real2sim/stage_eval.py
envs/abc-sim/.venv/bin/python -m scripts.real2sim.smoke_reward
run=yam2-smoke-$(date -u +%Y%m%d-%H%M%S)
ORA_MODAL_GPU=H100 modal run modal_dev/app.py::train_grpo \
  --run-name "$run" --task yam_two_bottles --seeds 0 --iters 1 \
  --group-size 4 --num-stations 2 --max-chunks 72 --max-context-tokens 32768 \
  --reward-mode shaped --eval-every 1 --eval-seeds 11 --eval-max-chunks 36 --max-hours 0.25
```

This exercises one optimizer update with four 12-second attempts and one
6-second greedy evaluation. The evaluation tests checkpoint loading. For
a performance comparison use matching seeds and episode lengths before
and after training. The saved adapter and optimizer are on the ora-outputs
volume under `rl/$run/iter-0000/adapter`.

For new runs a grasp requires both fingertips on the same hand in contact
with the bottle and at least 5% measured closure for six consecutive samples.
Older traces without a closure threshold replay with their original contact-only rule.
Each bottle retains its best reach (0.02), grasp (0.05), upright lift (0.08),
or transport (0.12). A released upright bottle in contact with the box floor
earns 0.30 while placed and 0.40 after 30 consecutive 30 Hz samples.
Both settled adds 0.20. Losing placement returns that bottle to its retained
milestone. There are no deductions. GRPO receives the final reward.
The viewer checks every recorded reward against the simulated poses.

To render the iteration locally from a new run directory, keep the same
`run` value and use the calibrated scene staged for that job.

```bash
src=rl/$run/iter-0000
dest=outputs/home-fit/episode1/$run/iter-0000
mkdir -p "$dest"
for item in traces rollout_summary.json grpo_metrics.json eval_summary.json; do
  modal volume get ora-outputs "$src/$item" "$dest/$item"
done
envs/abc-sim/.venv/bin/python -m scripts.real2sim.grpo_viewer "$dest"
echo "http://localhost:8676/episode1/$run/iter-0000/"
```

### Two-hour YAM training run

Run `yam2-grpo-20261219-072809` starts from the base BF16 checkpoint. The
measured scene is seed 0, then the station advances one seed each batch.
Four stations collect eight sampled episodes per scene. Each gets a fresh
32,768-token context and up to 180 chunks (30 seconds). Greedy evaluation uses
270 chunks (45 seconds) on seeds 101 and 102 every third batch and at the
planned final update. The 7,200-second guard includes initialization and
evaluation. The training loop reserves time for evaluation and can finish early.

The log is in `logs/grpo/yam2-grpo-20261219-072809.log`. The user service
`yam2-grpo-20261219-072809-viewer` reads it, fetches completed iteration
summaries and simulation traces from the outputs volume, then verifies
and renders them locally. The local viewer uses port 8676 under
`/episode1/yam2-grpo-20261219-072809/`. Neither model weights nor optimizer
files are copied to the viewer. The Modal app is detached and can continue
if the viewer disconnects.

### One-hour continuation from Batch 6

The continuation uses the same run name and resumes from `iter-0005/adapter` with
AdamW state. The new local log is `logs/grpo/yam2-grpo-20261219-072809-resume-092246.log`.
Its first six summary rows are copied from the previous run so the dashboard
can display both stages. New batches start with `iter-0006`, scene seed 6.
Each group now has four sampled 30-second trajectories in four parallel
stations. The task, prompt, horizon, rewards, learning rate and KL weight
are unchanged. The same two evaluation seeds run for up to 45 seconds each.
The job requests one H100 with six CPU cores and 32 GiB of host RAM using
`ORA_GRPO_COMPACT=1`. The wall guard is 3600 seconds including checkpoint
restoration and evaluation. The training loop reserves time for the final
evaluation and stops launching batches when another full iteration is unlikely
to fit.

The trainer skips vocabulary projections on observation positions before
the first predicted token when the model supports `logits_to_keep`. The
full sequence still updates attention and recurrent caches. To run a local
parity check with all logits, set `ORA_FULL_LOGITS=1`. Reference probabilities
remain on device during training, metrics are read back after accumulation,
and image positions are identified from host token IDs.

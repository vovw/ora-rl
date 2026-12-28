> **Looking for SpongeBench-30?** The [fork guide](../../docs/spongebench/README.md) covers the published anchored-box comparison, hardware trials, installation and training. The notes below describe the original scene and standalone exports.

# SpongeRL · YAM Real2Sim

Pick up four yellow smiley balls one at a time, lift each above the cardboard rim and release it into the box. Use one hand at a time and avoid touching the box.

## Standalone download

Unzip, enter the directory containing this README and run these commands in a Python 3.12 environment. The replay is local and never connects to a robot. The desktop viewer needs a display. Omit the last line on a headless machine.

```bash
python -m pip install mujoco==4.0.1 numpy scipy
python -m scripts.real2sim.sponge_replay --seed 3 --recorded --headless
python -m scripts.real2sim.sponge_replay --seed 3 --recorded
```

Omit `--recorded` for a static start. The scene file is `ora_sim/ora_sponge_scene/scene.xml`. Use the home keyframe for seed 0. Seeds 0–4 are the five measured starts in order. Larger nonnegative seeds select a measured home and box with deterministic XY jitter up to 32 mm on each ball, random face rotations and rejection of overlapping starts. The download contains the MuJoCo replay, assets, and the five recorded command and joint traces. Keep the traces local if you do not want to share hardware data. Training and the policy bridge live in the full ora-rl repo.

## Scene and calibration

The source is Karma run `spongerl-20261225-224814`. It contains 4,278 frames per view and five episodes of 369, 483, 634, 1,067 and 1,725 control ticks. Four recordings ended through an abort event. A saved episode can therefore be partial.

The model inherits the I2RT meshes, gripper drives, measured table (1600 × 800 × 20 mm at 750 mm), and moving 140 g cardboard box from the two-bottle scene. The box is 253 × 180 × 130 mm outside with 3.5 mm walls. Two noncolliding panels approximate the inner flaps. The balls are 69 mm diameter, 16 g each. Diameter is estimated from the images and user range. Mass, friction, rolling resistance and compliance are provisional. Rigid spheres with compliant MuJoCo contacts approximate foam. The printed smiles rotate with the spheres and exert no forces.

The D435 raw RGB reference and the first recorded 14D joint state of each episode define each start. The pixel annotations in `starts.json` give four ball centers and box rim corners on the full 1280 × 720 frame. Each D435 ray was intersected with the ball center plane at 784.5 mm or the rim plane at 880 mm. A planar rigid fit of the box corners gives center and yaw. The 20 simulated ball centers project within about two pixels of the picked overhead points on those same frames. This is an in-sample geometry check. Wrist views, robot poses, print rotations, background objects and shadows remain approximate.

`fit.json` contains simulation-only effective mount and joint offsets relative to the bottle rig. They were estimated using wrist markers in moving top frames, wrist views, grasp locations and replay outcomes. Never apply them to robot encoders or real controllers. The effective mount positions differ from the nominal CAD. The prior bottle calibration used about 583 mm spacing rather than the earlier reported 460 mm. Re-measure the base centers and ball mass before treating this as a calibrated dynamics model.

## Reward and playback

| Released balls inside | Score |
|---|---|
| 0 | 0 |
| 1 | 0.2 |
| 2 | 0.4 |
| 3 | 0.6 |
| 4 | 1.0 |

The last ball earns 0.2 plus a 0.2 completion bonus. The score uses current occupancy, never sums over ticks and drops if a ball exits. Each sphere must fit inside the box in its current local frame and clear the rim, with 1 mm wall and 2 mm floor contact tolerance. The box must be upright (vertical axis dot product above 0.95) and the ball clear of robot contact. There is no dwell timer, hand-use penalty, box-touch penalty or grasp bonus. An airborne released sphere fully below the rim can count. The live station separately checks proposed chunks at 1 ms resolution and stops before committing a chunk if opposite arms would pass within 30 mm.

The preview uses recorded 14D joint position commands at 30 Hz, held across 33, 34 and 33 physics substeps in sequence. Each trace contains `commands`, `recorded_state`, `simulated_state`, `qpos` (including reset), `inside` and `reward`. The preview is passive open-loop playback, bypassing online action decoding and preflight. It does not evaluate Ora or show a policy success rate. The recorded images and traces were used for calibration, so these are not independent test episodes.

| Episode | Approx. real final count | Original hull | Corrected fingers | New score |
|---|---|---|---|---|
| 1 | 2 | 2 | 1 | 0.2 |
| 2 | 2 | 1 | 0 | 0.0 |
| 3 | 3 | 2 | 0 | 0.0 |
| 4 | 4 | 4 | 0 | 0.0 |
| 5 | 3 | 2 | 2 | 0.4 |

## Finger contact correction

Each fingertip now uses 13 convex pieces clipped from its local CAD mesh. The original STL is visual only. The collision pieces are embedded in the MJCF, with no extra margins. They preserve the frame opening, while approximating small surface features such as teeth and screw recesses. Body inertias, actuators, camera calibration, ball properties, score and the recorded commands were unchanged.

In the original episode 4 at tick 122, MuJoCo reported a contact even though the ball surface was 19.56 mm from one visible finger. The rechecked pose is clear on both jaws. The corrected command replay peaks at two balls, then the box tips and the final score is zero. The old four-ball result is not evidence of a valid grasp. The calibration still needs independent hardware validation, particularly for foam compression, grip slippage and box motion.

The 30 Hz audit of the five corrected replays found no gap above 0.1 mm in 2,601 fingertip and ball contact samples. This samples the recorded control ticks, not every 1 ms physics step or all possible grasp poses. The full repo can reproduce the audit with `python -m scripts.real2sim.sponge_contacts` in the simulation environment. It uses the visible triangles, not the collision hull, as the distance reference. The standalone download contains only the corrected scene and its traces.

## Full repository

The adapter is `ora/playground/stations/yam_sponge.py` and the GRPO task is `yam_sponge`. Use shaped reward mode to preserve the levels above. `karma_observation()` provides the three RGB images, the exact recorded task instruction and the raw 14D joint/gripper vector. The standard Ora station additionally encodes the 14D vector to its native 20D policy state and exposes raw joints as `q`. The calibrated three-view pipeline renders at 1280 × 720, crops the top at (160, 180) to 960 × 540, models wrist lens distortion and bilinearly halves each wrist to 640 × 360. JPEG quality 85 is applied once at transport. Each action chunk has five 30 Hz ticks. The observation is refreshed after the chunk. A 65,536-token cap and fresh session per episode are policy-server settings outside the scene.

Run from the repository root on Yambox. The first command checks the scene and the second starts the simulation station.

```bash
export EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
envs/abc-sim/.venv/bin/python -m scripts.real2sim.check_sponge
envs/abc-sim/.venv/bin/python -m ora.playground.station_server --adapter yam_sponge --task yam_sponge --seed 3 --port 8790 --no-view
```

Rebuild the scene after changing the source settings with `python -m scripts.real2sim.sponge` in the simulation environment. Recreate the comparisons with FFmpeg and the original dataset using the following commands.

```bash
data="$HOME/karma/rollouts/spongerl-20261225-224814"
~/karma/.venv/bin/python -m scripts.real2sim.sponge_extract "$data" outputs/sponge-input
envs/abc-sim/.venv/bin/python -m scripts.real2sim.sponge_review "$data" outputs/sponge-input/data.npz
```

## Per-camera footage

From the repository root, after generating the previous comparison traces, run this in the same EGL environment.

```bash
envs/abc-sim/.venv/bin/python -m scripts.real2sim.sponge_cameras 4 1 2 3 5
```

Each episode directory under `outputs/sponge` contains `top.mp4` (960 × 540), `left_wrist.mp4` and `right_wrist.mp4` (640 × 360), plus a labeled synchronized `cameras.mp4`. Every frame uses the MuJoCo state immediately before a 30 Hz control tick. Frame zero is the home pose. The images pass through the calibrated crop or resize and JPEG 85 before H.264 encoding. The combined view enlarges the top image for display. These are replay views at every tick. Live Ora normally requests only one observation per action chunk.

The local viewer opens episode 4 by default. Choose a camera during playback to stay at the same time. To publish just the videos, images and metrics on a LAN, use the media-only directory with `scripts/real2sim/sponge_serve.py`. The LAN handler serves a limited set of paths and supports byte-range seeking. The raw traces and ZIP remain outside its routes.

## Four-ball controller and recovery checks

The full repository supports a separate fixed-box evaluation. It requires an idle Ora YAM bridge on localhost port 18202. The script resets the bridge on startup. These flags only affect simulated playback.

```bash
MUJOCO_GL=egl envs/abc-sim/.venv/bin/python -m scripts.real2sim.sponge_infer \
  outputs/sponge-recovery --first 41 --count 1 --seconds 60 \
  --stabilize --fixed-box --recover-idle
```

- `--stabilize` requests current-observation plans and bounds arm command speed and acceleration at 6 rad/s and 60 rad/s². Joint 4 uses velocity gain 1 on each arm.
- `--fixed-box` anchors the box at the original layout pose. All walls and the bottom still collide. This models a secured box and changes the difficulty of the task. The replay format preserves the seven box pose fields before arm and ball coordinates.
- `--recover-idle` checks both gripper midpoints every five ticks. When both stay within a 75 mm bounding-box diagonal for six seconds without an occupancy change, the client refreshes policy context with an instruction to continue the task. An early policy completion signal with balls still outside also requests a refresh. Two refreshes are available initially. A new highest ball count restores the allowance to two. Losing and replacing a ball cannot replenish it. All refreshes share the same physical state and time limit. A refresh can also trigger during deliberate slow motion. The result JSON records the event times, bridge trials and prompts. One stationary hand alone is expected.
- The original four-ball reward, 30 mm arm clearance check and box-contact diagnostics remain active. Compare results separately from movable-box runs and uninterrupted single-context trials.

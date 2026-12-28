# YAM Box · two bottles into a cardboard box

This is an offline MuJoCo model for the measured YAM station. It requires no
Quest, cameras, CAN interface, Modal service or model weights. Use the scripted
motion in simulation only. It was generated for this one object layout.

## Run the download

Extract the ZIP. In the extracted folder, use a desktop terminal with Python 3.12.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install "mujoco==4.0.1" numpy
.venv/bin/python bottle_sim.py --mode check
.venv/bin/python bottle_sim.py --camera free
```

The check runs without a display. The native viewer needs a graphical desktop.
Press R to restart. Choose --camera top, left, right or free. In the free view,
drag to orbit and scroll to zoom. Close the window to exit. Use the MP4s on a
headless workstation. The four video panels are overhead, oblique, left and right.

| Mode | Behavior |
| --- | --- |
| pick (default) | The right arm lifts orange first. The left arm places maroon second. |
| replay | Apply episode 1's recorded command targets with recorded software timing. |
| measured | Use measured positions as actuator references with the same timing. |
| manual | Hold the start pose. Open the viewer's Controls panel to edit actuator targets. |
| check | Check the start, lift heights, upright containment and solver warnings. |

## What works and what remains

The scripted task uses joint targets from bounded inverse kinematics with cosine
interpolation. MuJoCo resolves gravity, grasp forces, release, and contact with
the free box. Neither bottle is attached to an arm. Both bottle bases clear
the 880 mm rim and settle inside for the final second. The check measures
the base centers in box coordinates with radius margins and checks that each
bottle's up axis has dot product above 0.95 with the box up axis. The final
base heights are about 753.5 mm. This test covers a fixed start only.

The separate real-command replay misses the orange grasp and tips the maroon
bottle outside the box. The physical take placed both inside. Wrist offsets,
finger contact geometry, controller tracking, sensor timing, masses and grip
forces need dynamic calibration before using these results to predict hardware
performance. No policy was trained or deployed. The existing RL task with
four bottles and a round bin is separate from this scene.

## Data and conventions

Karma recorded ten local LeRobot v3 episodes, 7,977 rows, 9 discarded takes or
restarts and 47 stalled ticks. All three streams decoded. Trial 1 contains
1,134 rows over 38.06 seconds. The target rate was 30 Hz. The loop clock
includes gaps and does not give hardware exposure timestamps. Trial 1 starts
within 4 degrees of the requested pose but finishes away from Home.

The previous Playground Home and the public bottle demo have different wrist
angles. The new start target is command row 62 in the [published Ora bottle
example](https://ora-omni.github.io/demos/bottle-unscrew/episode.json).
It is an inference example. The model uses the *measured* first state from
our own episode 1. Arm order is left, then right. Each arm has six radians
and one normalized gripper value, 0 open and 1 closed. The simulator converts
each gripper to a 0–0.04695 m finger slide, with the second slide coupled.
The stock Home and real hardware settings remain unchanged.

The package includes episode1.npz (t, q, action) and pick.npz (t, action).
Only the first demonstration's numeric trace is included. The original multi-camera
videos stay in the local dataset. The two MP4 previews contain simulation only.
Load scene.xml and reset keyframe 0 before stepping. Mesh paths are relative.

## Scene and calibration

- Table width 1600 mm, depth 800 mm, thickness 20 mm, surface 750 mm above ground.
- Box external dimensions 253 × 180 × 130 mm. Assumed wall 3.5 mm, mass 140 g.
- Maroon height 285 mm, base diameter 80 mm, neck 35 mm, cap height 60 mm.
  Orange height 260 mm, base diameter 70 mm, cap diameter 50 mm, cap height 30 mm.
  Bottle profiles are approximations. Assumed masses are 38 g and 32 g.
- Overhead D435 and two D405 wrists capture 1280 × 720. The Ora overhead
  crop starts at (160,180) and measures 960 × 540. Wrist inputs are 640 × 360.
  The wrist views were checked against arm movement in a previous recording.
- fit.json contains intrinsics, distortion, q14 and effective geometry. Manual
  box corners, the rail scale and gripper landmarks constrain the camera fit.
  Starts 1–7 fit camera offsets. In starts 8–10 only the overhead corners locate
  the box. The mean error for visible held-out wrist corners is 3.5 px left
  and 5.7 px right at 640 × 360. See errors.json. These are static landmark
  errors only. The largest mismatch is the rotated box in take 10.
- Effective base spacing is about 583 mm. The I2RT nominal spacing is 610 mm.
  The earlier 460 mm measurement needs checking against the base centers.
  The fit can absorb mount or joint calibration errors. Do not transfer this
  estimate to hardware configuration.
- The still comparison uses softened shadows, exposure adjustment and wrist
  lens remapping. The live simulator uses faster pinhole rendering, a lighter
  upper link and lower shadow resolution. Colors, cables and light are approximate.
- Dynamics use a 1 ms implicitfast step, elliptic friction cone, impratio 10,
  and bottle friction coefficients 2, 0.02, 0.002. These were selected to
  stabilize a scripted grasp after the initial grasp slipped. They are estimates.
  The box starts 1 mm above the tabletop to settle under gravity.

## Development and reproduction

On the shared checkout run these commands from ~/kakad/ora-rl. They read the
existing local recording and do not start hardware. The full fit requires
the previous nominal home-fit scene, the I2RT cache and the saved intrinsics.

```sh
~/karma/.venv/bin/python -m scripts.real2sim.trial_frames
OPENBLAS_NUM_THREADS=1 envs/abc-sim/.venv/bin/python scripts/real2sim/fit_trials.py
~/karma/.venv/bin/python scripts/real2sim/export_sim.py
envs/abc-sim/.venv/bin/python scripts/real2sim/plan_pick.py
envs/abc-sim/.venv/bin/python scripts/real2sim/bottle_sim.py --mode check
envs/abc-sim/.venv/bin/python scripts/real2sim/render_pick.py
envs/abc-sim/.venv/bin/python scripts/real2sim/render_pick.py episode1
```

In the standalone folder plan_pick.py additionally needs SciPy. render_pick.py
uses Linux EGL and FFmpeg. For a control loop, import BottleSim, call reset(),
observe(), then step(q14, seconds). Step duration rounds to the closest
physics step. The replay uses absolute sample times to avoid accumulated drift.
The inside() method returns maroon and orange containment flags. There is no
Gymnasium wrapper or validated training reward yet.

The local collection launcher invokes Karma teleop --record with --ora-bottle-home,
the station camera serial map and native Quest buttons. See scripts/real2sim/README.md
for capture, the Home variants and visual validation. This folder is simulation only.

The [I2RT YAM models](https://github.com/i2rt-robotics/i2rt/tree/efd1e43186abfc5a9659d8d50823dbc900198447)
include the MIT terms in assets/LICENSE. The scene adapts the Ora/ABC bottle
template with new box, bottle, camera and simulation settings. See LICENSE and NOTICE.

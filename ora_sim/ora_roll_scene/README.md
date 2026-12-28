# YAM roll and marker

Load scene.xml with MuJoCo (tested locally with 4.0.1). The bundled meshes, camera optics, robot and object states are sufficient for simulation. Reset to keyframe 0 to use the measured Episode 2 starting pose.

From the repository root, launch an interactive physics viewer with the top camera. Press R to reset.

```bash
envs/abc-sim/.venv/bin/python -m scripts.real2sim.bottle_sim --root ora_sim/ora_roll_scene --mode manual --camera top
```

For a headless test, use the following command.

```bash
envs/abc-sim/.venv/bin/python -m scripts.real2sim.check_roll
```

## Training interface

Use task yam_roll_marker with modal_dev/app.py::train_grpo and reward mode shaped. Start a new run name. This scene archive contains the physics assets. The station and learner live in the ora-rl repository. No hardware or demonstration files are needed at training time.

- ora/playground/stations/yam_roll_marker.py implements the YAM station. Seed 0 is the reconstructed scene. Other seeds independently jitter each object's X and Y by up to 25 mm and yaw by up to 12 degrees. Each group shares one seed. Every reset starts with both objects horizontal.
- capture returns a 960 by 540 top image, two 640 by 360 wrist views, and a 20-value robot state. execute consumes five 20-value relative actions per chunk. IK drives the 14 actuators at 30 Hz with a 1 ms physics step. Rollout uses the post-action camera capture.
- scripts/real2sim/roll_reward.py scores each tick. GRPO consumes the final score. Approach and grasp progress keep the highest credit reached, without per-tick accumulation. No explicit penalties. A released upright roll earns 0.32, then 0.40 after 15 ticks. Marker progress requires the upright stage. The marker adds up to 0.44 before release, 0.50 during insertion dwell and 0.60 on success. The prompt specifies sides. Scoring allows either arm.
- Success requires a released upright roll and a released marker reaching the table through the bore for 30 consecutive ticks after the upright stage. The roll may stand on either end. The marker may enter either end first. Losing the placement breaks the dwell.
- scripts/real2sim/ora_eval.py --roll-marker is a separate fixed-scene evaluation with the two binary stage flags and a one-second window. Use the station for the shaped reward.

## Calibration limits

The first joint observation and overhead pixel locations come from run ora-icl-roll-marker-20261220-071647, attempt 2. Calibration uses the earlier YAM D435 and D405 rig. The physical roll is approximated by 32 rigid wall pieces, 85 mm outside diameter, 45 mm hole, 99 mm height and 64 g mass. The stepped marker measures 140 mm overall with a 16 mm barrel and an 18 mm diameter, 45 mm long cap. Its mass is 17 g. The geometry uses the approximate measurements provided by the operator. Contact parameters are fitted estimates. Paper deformation is approximated with compliant finger contacts.

## Episode 2 contact calibration

The marker begins 2 mm farther along X and 14 mm lower in Y than the top-only estimate, with a -2 degree yaw correction. The roll correction is +6 mm in X and -2 mm in Y. The left wrist view during approach informed the fit. All changes are fixed at reset. No object poses are prescribed during the replay. Both hands use the same force-limited finger servo. The gains, contact impedance and friction are fitted parameters, not hardware measurements.

Run `envs/abc-sim/.venv/bin/python -m scripts.real2sim.roll_replay` in the original workspace to reproduce the comparison from the saved recording. It uses the training scene and follows the measured arm positions at the 30 fps recording rate. The simulated fingers track the measured openings as targets, allowing contact to resist closure. This is a contact check, not a policy evaluation. The recording's frame rate omits wall-clock stalls.

The marker is now lifted and carried, then released outside the roll. The right fingers overlap the simulated roll by up to 23 mm, and the average simulated jaw gap over frames 100 through 249 is roughly 21 mm versus 60 mm measured. The roll stands about 7 cm from the observed position. The current rigid roll and contact fit need further work before relying on the environment for transfer. Validate on separate trajectories before a long training run.

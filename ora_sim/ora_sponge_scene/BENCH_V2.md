# SpongeBench-30 V2

The scene manifest remains byte-identical to V1. Its version describes the frozen layouts. Each model's config.json records the physics version, server settings, calibration scale and six timing profiles. V2 writes to outputs/spongebench-30-v2. Never combine V1 model results with V2 model results in a paired comparison.

## Changes

* The cardboard box is the original 140 g free body in scene.xml, including floor, walls, friction and inertia. The same starting poses, camera pipeline, prompt, rewards, 30 mm inter-arm preflight and 60 s deadline apply. A tilted box must still pass the upright check for a ball to count.
* Each scene uses the recorded hold profile indexed by seed modulo six for both policies. Profiles loop if exhausted. Time between successive first commands in the hardware chunks is rounded cumulatively to 30 Hz, with extra ticks allocated before applying the next five commands. Startup latency is excluded. These are recorded schedules, independent of runtime network speed. During a hold, the last target stays active, physics advances at 1 ms, checks run and rewards accrue. A chunk can end early at 60 s. Camera frames in the video are held until the next policy observation. The final frame shows the terminal pose.
* The simulated arm uses 0.6 times the nominal Karma gain vectors for both Kp and Kd. No changes to physical motor settings. The gripper controller is unchanged.

## Calibration and limitations

The first three episodes from each of the two December 26 five-episode runs in sponge_calibrate.py supplied timing and tuning. Episodes 4 and 5 of each run were held out. We compared unloaded command replays at hardware timing against the pre-command state. The original simulation gains and scales 0.6, 0.8, 1.0, 1.2 were candidates. Mean absolute joint error on the six training episodes selected 0.6. Held-out error was 0.570 degrees versus 0.576 for V1 gains under the same timing. This small difference does not validate contact behavior. The recorded hardware trials included contacts. The calibration replay moved props away.

Base spacing remains 546.76 mm in the effective fit pending a physical J1-axis measurement. The 69 mm spheres are still rigid with compliant contacts. Ball mass (16 g), box mass (140 g), friction, grip force and foam deformation need physical validation. No claim of exact hardware equivalence.

## Anchored evaluation

The default launcher now uses v2-fixed. This retains V2 timing and gains but fixes the box at each scene's original position and orientation. The movable results remain in spongebench-30-v2. For the anchored comparison, results and videos go to spongebench-30-v2-fixed.

## Reproduction

Run from the repository root with the MuJoCo environment. The live launcher verifies Update 6, processes any missing episodes and switches the dedicated 4090 server to base after all 30 Update 6 results are saved. It requires the Yambox SSH master and an idle bridge. Do not invoke it during an active evaluation.

```bash
export SPONGEBENCH_TRACE=1 SPONGEBENCH_OUT="$PWD/outputs/traced/spongebench-30-v2-fixed" SPONGEBENCH_PHYSICS=v2-fixed
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
py=envs/abc-sim/.venv/bin/python
"$py" -m scripts.real2sim.sponge_bench build
bash scripts/real2sim/sponge_bench_v2.sh
"$py" -m scripts.real2sim.sponge_bench_audit both
```

The automatic replay check after both models compares every saved pose and recomputes containment and reward. Use the same environment variables for manual checks. The viewer uses SPONGEBENCH_PORT=8091 and scripts/real2sim/sponge_bench_view.py with Karma's Python.


## Ora text traces

The traced comparison uses outputs/traced/spongebench-30-v2-fixed. Previous untraced attempts remain under outputs/spongebench-30-v2-fixed. Each model folder contains a JSONL file per scene next to its MP4. Each line represents one policy request. The request index is zero-based. The tick and simulation time identify the input observation before inference and hold ticks. A request may include several backend turns. Empty text means no text was emitted on that turn. Use the recorded commands in the episode trace.npz for executed actions. Ora descriptions are predictions and may disagree with the simulator.

Update 6 uses a separate loopback bridge on port 18234 connected to the verified engine. Base uses the same instrumented bridge code on 18232. The viewer on port 8091 exposes the JSONL and video files to the LAN. The text timestamps seek the paired player after each video is complete.

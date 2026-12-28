# SpongeBench-30

[Interactive comparison](https://dimios45-spongebench-30.static.hf.space/) · [Paired CSV](paired.csv) · [Summary by suite](summary.json) · [Hardware trials](real.json) · [Training](training.md)

Both policies received the same instruction.

> pick up the sponge ball lift it up nicely then drop it in the box and make sure you use only 1 hand at a time and do not touch the box

The [public Space](https://huggingface.co/spaces/Dimios45/SpongeBench-30) contains 60 simulated videos, 10 hardware videos and 60 simulation JSONL traces. Select the camera, press play, then choose a timestamp to inspect a model prediction against the video. In [B2](https://dimios45-spongebench-30.static.hf.space/#sim-B2) SpongeRL placed four balls and base Ora placed one. In [E1](https://dimios45-spongebench-30.static.hf.space/#sim-E1) the outcome reversed.

## Reading the results

The release uses **v2-fixed**. Each policy ran once per frozen layout using FP8 on an RTX 4090, a fresh 65,536-token context, text temperature 0.1 and action temperature 0.6. A seed fixes the initial state and delay profile. It does not fix sampled policy outputs. Replaying logged commands checks the simulator and scores. Running inference again can produce a different trajectory.

| Measure | Base Ora | SpongeRL Update 6 |
|---|---:|---:|
| All balls inside and released | 1/30 | 3/30 |
| Strict successes | 0/30 | 1/30 |
| Total balls placed | 51/135 | 59/135 |
| Mean of per-episode placement fractions | 37.6% | 45.7% |
| Mean four-ball reward | 0.295 | 0.438 |
| Episodes with sampled box contact | 25/30 | 24/30 |
| Arm clearance stops | 2 | 1 |

SpongeRL placed more balls on 13 starts, base Ora on 11 and they tied on 6. Only four trials across both models cleared every ball. This is preliminary evidence from this sweep, with substantial failure rates for both policies. Pooling the ball counts gives more weight to six-ball scenes than averaging episode fractions.

**Scoring.** The entire ball must be inside the upright box and clear of robot contact. The episode ends on completion at a chunk boundary, a stop condition, or 60 simulated seconds. Strict success additionally excludes sampled robot–box contact and simultaneous two-hand contact with balls. Contacts are sampled at 30 Hz. The 30 mm inter-arm preflight operates on simulated geometry and is not a hardware safety guarantee.

For four balls, the current placements are ordered by most recent entry. A ball earns 0.15, increased to 0.20 if it meets the corresponding deadline of 15, 30, 45 or 60 seconds. The fourth on-time placement adds a further 0.20. A ball leaving the box loses its credit. Earlier missed bonuses stay missed, so a complete trial can score below 1. Five- and six-ball scenes use the fraction inside. See [reward code](../../scripts/real2sim/sponge_reward.py) and [benchmark aggregation](../../scripts/real2sim/sponge_bench.py).

## Hardware comparison

The same two YAM arms, Ora Home pose, instruction, five-action horizon and 60-second limit were used for each policy. Three attempts had two balls per side, one had one on the left and three on the right, and the last had three per side. The operator recreated the arrangements by hand. The real box could move.

| Trial | Base Ora | SpongeRL |
|---|---|---|
| 1 | Success | Incomplete |
| 2 | Incomplete | Success |
| 3 | Success | Success |
| 4 | Incomplete | Success |
| 5 | Incomplete | Success |

Nine recordings ended by manual interruption. Base trial 5 reached the time limit. All ten operator labels are included. Treat this as a small hardware demonstration. Its labels and starts differ from automated simulation scoring. The Space aligns frames to command times and holds the final frame of shorter recordings. There are no saved hardware text traces.

## Scene catalog

| Task | Assets and instructions | Purpose |
|---|---|---|
| `yam_sponge` | [Smiley balls](../../ora_sim/ora_sponge_scene/README.md) | Pick and drop, 4–6 balls in the benchmark |
| `yam_two_bottles` | [Bottle scene](../../ora_sim/ora_eval_scene) · [Setup](../../scripts/real2sim/README.md) | Place both bottles upright |
| Bottle variant | [Tropicana](../../ora_sim/ora_tropicana_scene/README.md) | Alternative bottle geometry and textures |
| `yam_roll_marker` | [Roll and marker](../../ora_sim/ora_roll_scene/README.md) | Stand the roll upright and insert the marker |
| `yam_uncap_sort` | [Marker sorting](../../ora_sim/ora_uncap_scene/README.md) | Separate caps and bodies into two trays |
| `yam_cube_stack` | [Letter cubes](../../ora_sim/ora_cube_scene/README.md) | Build an alphabetically ordered stack |

The separate ABC task uses [bottle dwell scoring](../../ora/sim/abc/bottle_reward.py). The I2RT mesh license is included in each assets folder. The scene-specific READMEs also describe earlier standalone bundles. Local recordings, generated media and model weights are excluded from this checkout.

## Render the 30 starts

Run in a Linux checkout with uv, Python 3.12 and working EGL. These commands render scenes and check camera shapes and collision clearance without starting a model or moving hardware.

```bash
git submodule update --init --recursive
uv sync --project envs/abc-sim --frozen
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
export SPONGEBENCH_PHYSICS=v2-fixed SPONGEBENCH_TRACE=1
export SPONGEBENCH_OUT="$PWD/outputs/traced/spongebench-30-v2-fixed"
py=envs/abc-sim/.venv/bin/python
"$py" -m scripts.real2sim.check_sponge
"$py" -m scripts.real2sim.sponge_bench build
"$py" -m pytest -q modal_dev/tests/test_sponge_bench.py modal_dev/tests/test_sponge_reward.py
```

Expect 30 validated starts, four images per scene under `$SPONGEBENCH_OUT/starts`, a ZIP and a checksummed manifest. The [frozen layout file](../../ora_sim/ora_sponge_scene/spongebench-30-v1.json) retains its original V1 name. [Suite definitions](../../ora_sim/ora_sponge_scene/SPONGEBENCH.md) apply across versions. V1 uses the old controller and timing. V2 adds measured delays and fitted gains with a movable box. V2-fixed keeps those changes and anchors the box. Keep their outputs separate.

## Calibration and limitations

The top D435 image is cropped from 1280 × 720 at (160, 180) to 960 × 540. Each D405 wrist view is reduced to 640 × 360. The client sends JPEG quality 85 and a 14-value joint and gripper state. The recorded no-prefetch delays leave the previous target active while simulation time and scoring advance. A five-command chunk at 30 Hz does not imply six new observations every second.

The calibrated first-joint spacing is approximately 547 mm. The reported physical measurement was 460 mm and the nominal CAD is 610 mm. Verify the rotation centers before using the fit elsewhere. Never apply fitted offsets to physical encoders. The 69 mm spheres approximate foam with compliant contacts. Their 16 g mass, the box's 140 g mass and grip friction need independent measurement. See the [calibration comparison](../../ora_sim/ora_sponge_scene/BENCH_V2.md).

## Audit an existing evaluation

Use the environment variables above with a complete local run. The audit needs FFmpeg and ffprobe. The replay check re-simulates saved commands and compares positions, contact flags and rewards for both models.

```bash
"$py" -m scripts.real2sim.sponge_bench_audit both
"$py" -m scripts.real2sim.sponge_bench_replay_check
```

Each model has a config, results, per-scene MP4 and JSONL, and per-episode `trace.npz` with proposed actions, executed commands, simulator state, containment, latency, timing holds and reward. The public site provides videos, text traces and aggregate metrics. Independent physics replay requires the original local NPZ files. See [deployment prerequisites](training.md#paired-inference) before running a new sweep.

---
title: SpongeBench-30
emoji: 🟡
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Ora vs SpongeRL in simulation and on a real YAM robot
models:
- Dimios45/spongerl
- Amazon-FAR/Ora-FP8
---

# SpongeBench-30

[Open the comparison](https://dimios45-spongebench-30.static.hf.space/) to watch base Ora and [SpongeRL Update 6](https://huggingface.co/Dimios45/spongerl) tackle the same task. Both arms start in Ora Home. The instruction asks the robot to pick up the sponge balls one at a time and drop them into the box without touching it.

| Evaluation | Base Ora | SpongeRL |
| --- | ---: | ---: |
| Simulation successes | 1/30 | 3/30 |
| Strict simulation successes | 0/30 | 1/30 |
| Balls placed in simulation | 51/135 | 59/135 |
| Mean reward on 21 four-ball scenes | 0.295 | 0.438 |
| Operator-labeled hardware successes | 2/5 | 4/5 |

Try [B2](https://dimios45-spongebench-30.static.hf.space/#sim-B2) and [E1](https://dimios45-spongebench-30.static.hf.space/#sim-E1) for examples where different models finished ahead. Use [Real world](https://dimios45-spongebench-30.static.hf.space/#real-1) to see the physical robot.

## What was measured

Each simulation model attempted each layout once, with an anchored box, a shared recorded delay schedule per seed, a 60-second limit and a fresh 65,536-token context. The simulation served FP8 models on an RTX 4090 with five-action chunks at 30 Hz. All 30 saved pairs passed deterministic command replay checks. Scene seeds specify the starts. Sampling may give different actions on repeat runs.

Success requires every ball released and inside the box at the end. Strict success also requires no sampled box contact or simultaneous two-hand ball contact. For four balls, placements earn 0.15 each, increasing to 0.20 by the respective 15, 30, 45 and 60 second deadlines. A fourth on-time placement earns a further 0.20. Only balls remaining in the box count. Five- and six-ball trials use the fraction placed.

On hardware, the operator manually recreated similar layouts and labeled the outcomes. Nine videos end at a manual stop and one reached the time limit. All ten are included. The physical box could move. The hardware comparison is exploratory and uses a different scoring procedure from simulation. The small samples do not establish a reliable improvement in success probability.

## Files

- `media/sim` contains 60 silent videos and one JSONL file per video. Each line records a policy request. Times refer to the input observation. Some requests have no emitted text. Model descriptions may disagree with observed motion.
- `media/real` contains ten silent three-camera composites. Video frames are aligned to recorded command timestamps, with gaps held. No hardware text traces were recorded.
- `paired.csv` contains the simulation outcomes by seed. `summary.json` contains the aggregates. `sim.json` and `real.json` drive the viewer.

The viewer runs entirely in the browser. It requires no robot connection, model download or GPU.

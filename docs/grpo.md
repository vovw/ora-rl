# Train Ora with GRPO

[Repository overview](../README.md) · [Modal setup](modal-dev.md) · [Training on a prepared GPU](spongebench/training.md#training-on-a-prepared-gpu-machine) · [Ora inference](../README.md#usage)

Choose an ABC Sim task to try the trainer on a standard environment, or use a YAM station to reproduce your own workspace. Both paths use the same [training driver](../modal_dev/rl/train.py).

## Check a scene locally

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). This smoke test needs no robot, checkpoint or GPU server.

```bash
uv run --no-project --python 3.12 --with mujoco==4.0.1 --with numpy --with scipy \
  python -m scripts.real2sim.sponge_replay --seed 3 --headless
```

Remove `--headless` for the desktop viewer. The smoke test holds the arms at home in the free-box scene. To see the anchored evaluation layouts, [render the 30 benchmark starts](spongebench/README.md#render-the-30-starts).

## Run a training batch on Modal

Set up your Modal account and [populate the model and simulator volumes](modal-dev.md#one-time-setup) first. The commands below start **paid GPU jobs**. Run one from the repository root. Each requests one iteration with four attempts on a single layout. Choose a new run name for each experiment.

### ABC Sim

The bottle task rewards bottles that settle in the bin and remain clear of the grippers. See the [settling and scoring logic](../ora/sim/abc/bottle_reward.py).

```bash
modal run modal_dev/app.py::train_grpo \
  --run-name abc-bottles-smoke --task throw_plastic_bottles_in_bin \
  --seeds 0 --iters 1 --group-size 4 --num-stations 2 \
  --max-chunks 120 --reward-mode shaped
```

For another ABC task, change `--task`. The [Modal guide](modal-dev.md) also covers multi-task runs, evaluation and resuming training.

### Custom YAM scene

```bash
modal run modal_dev/app.py::train_grpo \
  --run-name yam-sponge-smoke --task yam_sponge \
  --seeds 0 --iters 1 --group-size 4 --num-stations 2 \
  --max-chunks 360 --reward-mode raw
```

This quick run uses the default free box and the station’s untimed reward. For the anchored box, timed placements and randomized training pool used in SpongeRL, follow the [SpongeRL training guide](spongebench/training.md). The [scene catalog](../ora_sim/README.md) lists the other task IDs. Tropicana is a bottle variant without a separate GRPO task ID.

### Read the training logs

```bash
modal volume ls ora-outputs rl/yam-sponge-smoke
modal volume get ora-outputs rl/yam-sponge-smoke/metrics.jsonl ./metrics.jsonl
```

Replace the run name for ABC Sim. Look at the reward spread within each layout and the number of active groups. A group of identical scores yields zero advantage. If all groups tie, the trainer skips the update. For a longer run, add seeds and use `--seed-stride` to rotate layouts. Reserve different seeds for evaluation.

## How the trainer works

1. The [rollout worker](../modal_dev/rl/rollout.py) serves Ora with SGLang and samples several attempts for each task and scene seed. It records actions, token log probabilities, visual features and station metrics.
2. The [GRPO trainer](../modal_dev/rl/grpo.py) compares returns within each group, then updates LoRA adapters on the BF16 policy. The vision encoder stays frozen.
3. The [driver](../modal_dev/rl/train.py) saves the adapter and optimizer state, then prepares merged weights for the next round of on-policy collection.

## Adapt a real workspace

| Real YAM · overhead camera | MuJoCo · reconstructed view |
|:---:|:---:|
| ![Four yellow sponge balls around a cardboard box between the real YAM arms](spongebench/yam-overhead.jpg) | ![The same starting layout rendered from the calibrated MuJoCo camera](spongebench/mujoco-overhead.jpg) |

We measured the 1,600 × 800 mm table and cardboard box, then used five recorded hardware starts to match the scene in MuJoCo. We reproduced Ora’s camera inputs with a 960 × 540 crop from the overhead RealSense D435 and 640 × 360 views from the two D405 wrist cameras.

Replaying recorded commands exposed a grasping error. A simulated ball could make contact while the visible fingertip was nearly 20 mm away. We replaced each fingertip’s collision shape with 13 smaller pieces that preserve the opening in the gripper. The balls still approximate foam with rigid spheres and compliant contacts.

[Scene and calibration](../ora_sim/ora_sponge_scene/README.md) · [Fingertip contact check](../ora_sim/ora_sponge_scene/README.md#finger-contact-correction) · [Scene builder](../scripts/real2sim/sponge.py)

For a new task, use the [Sponge station](../ora/playground/stations/yam_sponge.py) as a template. Implement reset, observations, termination and a [reward function](../scripts/real2sim/sponge_reward.py). Register the task in `YAM_ADAPTERS` in the [rollout worker](../modal_dev/rl/rollout.py) and check custom task handling in the [driver](../modal_dev/rl/train.py) and [Modal launcher](../modal_dev/app.py). A scene XML alone does not define an RL task.

## Return to hardware

We merged Update 6 into the BF16 base and quantized it to FP8 at serving time. The baseline used the stock Ora FP8 checkpoint. Both ran through SGLang on an RTX 4090 with a fresh 65,536-token context per episode. Karma supplied the three camera views and joint state, then executed five actions at a time at 30 Hz.

The paired simulation benchmark used an anchored box, a fitted controller and recorded delay profiles. We added the controller and timing refinements after training. The [benchmark guide](spongebench/README.md) documents these differences and explains how to replay the saved commands.

Use the [hardware setup guide](launch-real-playground.md) to check the camera mapping, joint state and home pose before running a policy on the robot.

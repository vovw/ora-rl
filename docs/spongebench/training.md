# Training and deploying SpongeRL

[Results and simulator setup](README.md) · [Six adapters](https://huggingface.co/Dimios45/spongerl/tree/main/checkpoints) · [GRPO configuration](https://huggingface.co/Dimios45/spongerl/blob/main/grpo_config.json) · [Modal setup](../modal-dev.md)

## What produced Update 6

Training used one A100 PCIe 80 GB for approximately 3 h 14 min within a four-hour budget. It started from [Amazon-FAR/Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713) and used on-policy simulation without a task-specific SFT stage. The published hardware and benchmark comparison uses the [sixth adapter](https://huggingface.co/Dimios45/spongerl/tree/main/checkpoints/step-06). The earlier ten-episode hardware session in the model card evaluated step 4 separately.

Each iteration selected four layouts. Each layout received two attempts with distinct policy sampling seeds, giving eight trajectories across four concurrent stations. GRPO compares returns **within each layout**. If both attempts tie, that layout contributes no advantage. Across the six iterations, 15 of 24 groups contributed 30 trajectories and 59,530 policy tokens.

| Policy collecting data | Completions | Mean return | Saved update |
|---|---:|---:|---:|
| Base | 1/8 | 0.48750 | 1 |
| Step 1 | 1/8 | 0.52500 | 2 |
| Step 2 | 2/8 | 0.45000 | 3 |
| Step 3 | 3/8 | 0.61875 | 4 |
| Step 4 | 3/8 | 0.45625 | 5 |
| Step 5 | 2/8 | 0.50000 | 6 |

The 12/48 training completions span different policies and starts. Use the [paired benchmark](README.md) to evaluate the final model. Training used the earlier anchored simulator. The fitted controller and recorded delay schedules were added later for V2.

## How one update works

1. [The driver](../../modal_dev/rl/train.py) chooses seeds, starts a rollout subprocess, launches the update, and stages the next serving checkpoint.
2. [The rollout worker](../../modal_dev/rl/rollout.py) starts stations, obtains policy samples, and records observations, sampled tokens, action masks, old log probabilities and station metrics. The timed sponge reward uses the station return directly.
3. [The trainer](../../modal_dev/rl/grpo.py) computes within-group advantages and reference log probabilities with LoRA disabled. It scores grouped policy tokens in the requested trailing logits, preserving full attention and recurrent updates. `ORA_FULL_LOGITS=1` switches off the suffix optimization for debugging.
4. One epoch with one-turn gradient windows produces one AdamW step per active batch. The original run used rank 16, alpha 32, no dropout, learning rate 1e-5, weight decay 0.01, gradient cap 1.0, clipping 0.2 and KL weight 0.04. The vision encoder stays frozen.

A context limit of 65,536 tokens is the default after the upstream merge. The training success tracker now defaults to five consecutive successful chunks. Periodic trainer evaluation uses upstream SIM decoding and disables success draining. The separate 4090 sweep uses its own action and text temperatures and completion rule. These paths are distinct experiments.

## Reproduce the seed selection

Use the ABC environment from the [setup instructions](README.md#render-the-30-starts). The committed [training library](../../ora_sim/ora_sponge_scene/training/scenes.json) contains 100 starts. The [pool](../../ora_sim/ora_sponge_scene/training/three-visible.json) contains 38 starts where three projected ball centers fall inside the top crop. The fourth ball may be partially visible. All four count toward the reward.

```bash
export ORA_SPONGE_STARTS="$PWD/ora_sim/ora_sponge_scene/training/scenes.json"
export ORA_SPONGE_POOL="$PWD/ora_sim/ora_sponge_scene/training/three-visible.json"
export ORA_SPONGE_TIMED=1
envs/abc-sim/.venv/bin/python - <<'PY'
import json, os, random
from pathlib import Path
from scripts.real2sim.sponge_infer import three_visible
rows = three_visible(Path(os.environ["ORA_SPONGE_STARTS"]))
assert rows == json.loads(Path(os.environ["ORA_SPONGE_POOL"]).read_text())
random.Random(42).shuffle(rows)
print("First group of four layouts", [row["seed"] for row in rows[:4]])
PY
```

## Training on a prepared GPU machine

Set the three interpreter paths for your environment. `RL_PYTHON` must have PyTorch, Transformers with Qwen3.5 support, PEFT, and the training dependencies. `SGLANG_PYTHON` must have the Ora-patched SGLang runtime. `ABC_SIM_PYTHON` must point at the MuJoCo environment. The [Modal image](../../modal_dev/image.py) records the package setup. Set `SPONGE_BASE` to a local BF16 checkpoint with all tokenizer and action sidecars.

This command runs one paid GPU iteration when executed on a rented machine. It uses the seed pool above. Use a fresh run name and enough local storage for a separate merged checkpoint.

```bash
export PYTHONPATH="$PWD" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export ABC_SIM_PYTHON="$PWD/envs/abc-sim/.venv/bin/python"
export SGLANG_PYTHON="${SGLANG_PYTHON:?Path to the SGLang interpreter}"
pool=$("$ABC_SIM_PYTHON" -c 'import json,os,random; a=json.load(open(os.environ["ORA_SPONGE_POOL"])); random.Random(42).shuffle(a); print(",".join(str(r["seed"]) for r in a))')
"${RL_PYTHON:?Path to the training interpreter}" -m modal_dev.rl.train \
  --run-name "sponge-check-$(date +%Y%m%d-%H%M%S)" --task yam_sponge \
  --base-checkpoint "${SPONGE_BASE:?Path to Ora BF16}" --output-root "$PWD/outputs/rl" \
  --seeds "$(cut -d, -f1-4 <<<"$pool")" --seed-pool "$pool" \
  --iters 1 --group-size 2 --num-stations 4 --max-chunks 360 \
  --max-context-tokens 65536 --mem-fraction 0.70 --reward-mode raw --no-wandb
```

The [RunPod launcher](../../scripts/real2sim/sponge_four_hours.sh) documents the original machine layout. It expects a prebuilt runtime under `/opt`, a mounted `/workspace/sponge-rl` with A100 setup and cache scripts, and an archived trainer. Those host files are external. [sponge_train.py](../../scripts/real2sim/sponge_train.py) records offline W&B metrics and persists completed iterations. The generic command above disables W&B. For an exact optimizer resume, retain the run directory with its adapter, AdamW state and metrics. The public adapters alone support inference or a new optimization run.

## Paired inference

The comparison serves stock Ora FP8 and a BF16 base merged with Update 6 and quantized to FP8 at serving time. Both use the same action pipeline. The two weight preparation paths differ. The [merge utility](../../scripts/real2sim/merge_yam.py) preserves the sidecars needed by Ora.

The [lab launcher](../../scripts/real2sim/sponge_bench_v2.sh) is specific to a two-machine setup. It expects an authenticated SSH master, a dedicated 4090, the remote Ora checkout under `/home/sra/Ora`, a prepared `~/ora-sponge/update6-efab23d5` deployment with its launcher, bridge and checksums, and the cached base model. It verifies the deployed adapter and stops that specific serving process before starting base Ora. Run it only on a dedicated server with hardware rollout clients stopped. It reuses compatible completed episodes. Archive the output directory first to start a new comparison.

Configure the SSH destination through `ORA_SSH_HOST` or a line such as `ORA_SSH_HOST=robot@gpu-host` in `.real2sim.local` at the repo root. The same ignored file supports `YAM_TOP_SERIAL`, `YAM_LEFT_SERIAL` and `YAM_RIGHT_SERIAL` for separate hardware scripts. Keep credentials outside this file. Simulation does not require camera serials. Commands that invoke Karma rollout or capture can move the physical arms.

For a local run, set the benchmark variables from the [render instructions](README.md#render-the-30-starts) first. The [viewer](../../scripts/real2sim/sponge_bench_view.py) uses aiohttp and binds all interfaces, so use a trusted network. The published static Space is independent of the live server.

```bash
SPONGEBENCH_PORT=8091 uv run --no-project --with aiohttp python scripts/real2sim/sponge_bench_view.py
```

## Share the results

The [static viewer source](../../scripts/real2sim/showcase) runs without a model. To inspect the published files locally, download the public snapshot into a new directory, then serve that directory on loopback.

```bash
hf download Dimios45/SpongeBench-30 --repo-type space --local-dir outputs/public-space
python3 -m http.server 8080 --bind 127.0.0.1 --directory outputs/public-space
```

For a new release, [hardware.py](../../scripts/real2sim/showcase/hardware.py) matches recorded commands to the Karma tick clock. Its two recording paths and trial layouts describe this experiment. [pack.py](../../scripts/real2sim/showcase/pack.py) prepares posters, replays, JSONL and summary data. Use FFmpeg, PyAV, PyArrow and NumPy. Review camera footage, labels, prompt and aggregate text before publishing. The renderer expects the generated media and JSON beside `index.html` and `app.js`.

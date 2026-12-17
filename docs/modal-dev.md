# Modal Dev & RL Workflow for Ora

This repository includes a complete Modal GPU development setup in [`modal_dev/`](../modal_dev/app.py) built for iterating rapidly on **Ora RL** (SGLang stateful rollouts, ABC-Sim / `reasoning_pnp` MuJoCo environments, and PyTorch BF16 policy training).

## Architecture

- **CUDA 13.0 + 3 isolated environments baked into a cached image** (`modal_dev/image.py`):
  - `envs/sglang/.venv` — pinned `sglang==0.5.23+miles.de700e69` (`torch==2.14.1+cu130`, `transformers==5.19.0`) with Ora's verified streaming-session / attention-eviction / visual-capture patch applied.
  - `envs/abc-sim/.venv` — pinned `mujoco==4.0.1`, `abc-sim` (editable from pinned `abc-rigor@254140d`), `mink`, `viser`, `mcap`, configured for headless GPU EGL (`MUJOCO_GL=egl`).
  - `envs/rl/.venv` — dedicated RL training & experimentation environment aligned with SGLang (`torch==2.14.1+cu130`, `transformers==5.19.0`, `peft`, `accelerate`, `wandb`, `einops`, `datasets`, `tensorboard`, `pytest`, `ipython`).
- **Instant code sync**: local files are mounted at `/workspace` at container startup (`copy=False`), so editing `ora/`, `serving/`, or `modal_dev/` never rebuilds the image.
- **Persistent Modal Volumes** (`modal_dev/config.py`):
  - `ora-models` → `/vol/models` (BF16 + FP8 policies, DFlash2 drafters, and your RL checkpoints)
  - `ora-sim-assets` → `/vol/sim-assets` (all sha256-verified ABC-Sim mesh/texture packages)
  - `ora-cache` → `/vol/cache` (HF Hub, Triton, FlashInfer, TorchInductor, ABC backgrounds, converted SGLang drafters)
  - `ora-outputs` → `/vol/outputs` (eval reports, step traces, MCAP recordings, RL logs & checkpoints, and the shared spend ledger at `/vol/outputs/_budget/ledger.json`)
- **Fail-Closed $50 Spend Guardrail** (`modal_dev/budget.py`):
  - Every Modal entrypoint (`setup_volumes`, `smoke_test`, `eval_trial`, `eval_suite_parallel`, `run_cmd`, `sandbox`, `playground`, `dev_shell`) enforces a default **$50.00 USD** cap before launching containers, clamps timeouts to the remaining budget (splitting remaining budget evenly across parallel workers and accounting for Modal's 3x Sandbox CPU/RAM rate), and records actual elapsed runtime & cost in `finally`.

## Spend Limit & Cost Controls ($50 Default Cap)

### 1. Built-In Fail-Closed Guardrail (`modal_dev/budget.py`)

All `modal_dev/app.py` entrypoints automatically enforce a fail-closed spend guardrail backed by two synchronized ledgers:
- **Shared Modal Volume ledger** (authoritative across machines): `ora-outputs:/_budget/ledger.json` (`/vol/outputs/_budget/ledger.json`)
- **Local mirror** (gitignored, excluded from container sync): `.modal_spend_ledger.json`

How it protects your spend:
- **Pre-flight refusal**: before spawning any GPU function, parallel `.spawn()` sweep, or Sandbox, the guardrail merges local + volume ledgers and refuses to launch (`BudgetExceededError`) if `spent >= limit` or if remaining budget cannot cover the minimum run window across all requested workers.
- **Automatic timeout clamping**: requested timeouts are clamped to `floor((remaining / workers) / rate_per_sec)` at the Modal decorator, local caller (with `handle.cancel(terminate_containers=True)`), Sandbox creation (`timeout=`), and in-container deadline (`SIGALRM`), so no single job, sweep, or sandbox can breach the cap.
- **Accurate Modal per-second pricing**: models `B300`, `B200`, `H200`, `H100`, `RTX-PRO-6000`, `A100-80GB`, `A100-40GB`, `L40S`, `A10G`, `L4`, `T4` (including multi-GPU specs like `H100:2` and fallback lists), plus physical CPU cores, GiB RAM, and Modal's **3x CPU/RAM multiplier** for Sandboxes. Unknown GPUs or corrupted ledger files fail closed.
- **Guaranteed accounting**: actual elapsed runtime and estimated USD cost are recorded in `finally` on both success and failure (deduplicated by `run_id`). Detached sandboxes reserve their clamped max timeout upfront fail-closed.

Check spend or update the limit anytime (runs purely locally, **$0 compute cost**):

```bash
# View tracked spend, remaining budget, recent runs, and month-to-date Modal billing
modal run modal_dev/app.py::budget_status

# Machine-readable JSON status
modal run modal_dev/app.py::budget_status --as-json

# Persist a new spend cap (USD) to both ora-outputs volume and local mirror
modal run modal_dev/app.py::budget_set --limit 50.0

# One-off per-command override via environment variable
ORA_MODAL_BUDGET_USD=25.0 modal run modal_dev/app.py::eval_trial --seeds 0
```

You can also query Modal's own official workspace billing report (completed hourly/daily intervals):

```bash
modal billing report --for "this month"
modal billing report --for today --resolution h
```

> **Note on interactive shells:** Prefer `modal run modal_dev/app.py::sandbox` over `modal shell modal_dev/app.py::dev_shell`. Both clamp container timeouts to remaining budget, but `sandbox` performs full pre-flight rejection before container allocation and records a fail-closed reservation immediately.

### 2. Account / Workspace-Level Hard Cap (Modal Web UI)

Modal CLI v1.4.1 (`modal billing`) and the Modal Python SDK (`modal.billing.workspace_billing_report`) only expose **read-only** billing reporting; neither the CLI nor SDK provides a command to configure account/workspace spending limits.

To enforce a hard **$50.00** server-side safety net across your entire Modal workspace in addition to the repo guardrail:
1. Sign in to the Modal Dashboard and open **https://modal.com/settings/billing** (**Settings → Usage & Billing**; requires Workspace Owner or Manager permissions).
2. Set **Workspace Budget (Usage Limit)** (hard monthly cap before credits) and/or **Spend Limit** (hard monthly cap on net out-of-pocket spend after credits) to **$50.00**.
3. Save the setting — Modal will automatically halt workspace execution if the monthly cap is reached.

## One-Time Setup

Hydrate the persistent volumes on CPU (no GPU cost while downloading weights and meshes):

```bash
# Downloads Ora-BF16 (policy), Ora-FP8 (policy-fp8), Ora-DFlash2-FP8 (dflash2-fp8),
# all ABC-Sim mesh packages, and procedural station backgrounds.
modal run modal_dev/app.py::setup_volumes
```

You can also customize components, e.g. `--components policy,policy-fp8,dflash2-fp8,dflash2` or `--skip-assets` / `--skip-models`.

## Verify the GPU Environment

Run the full H100 verification (CUDA 13, SGLang patch receipt audit, SGLang + RL protocol contract tests, RL env BF16 check, and headless MuJoCo EGL 3-camera rendering):

```bash
modal run modal_dev/app.py::smoke_test
```

## Headless ABC / Reasoning-PnP Rollouts & Evals

Run a single trial on H100:

```bash
modal run modal_dev/app.py::eval_trial \
  --out smoke-fp8 \
  --tasks '^put_plastic_bottles_in_bin$' \
  --seeds 0 \
  --precision fp8
```

Evaluate a reasoning suite or your own RL checkpoint (BF16):

```bash
modal run modal_dev/app.py::eval_trial \
  --out rl-ckpt-v1 \
  --suite v1 \
  --tasks '^reasoning_pnp_ctrl' \
  --seeds 0-4 \
  --precision bf16 \
  --checkpoint /vol/outputs/rl/my_run/ckpt-100
```

Fan out a full benchmark suite across parallel Modal GPUs:

```bash
modal run modal_dev/app.py::eval_suite_parallel \
  --out abc-fp8-full \
  --suite abc_crank \
  --seeds 0-19 \
  --precision fp8 \
  --workers 4 \
  --stations-per-worker 4
```

## Interactive GPU Development

### Quick interactive shell
```bash
modal shell modal_dev/app.py::dev_shell
```

### Persistent multi-terminal Sandbox (recommended for active RL hacking)
```bash
# Launch an H100 sandbox for 4 hours (override GPU with --gpu H200, H100:2, B200, etc.)
modal run modal_dev/app.py::sandbox --gpu H100 --hours 4

# Attach from one or more terminals with the printed sandbox ID:
modal shell sb-...
```

Inside the container, you start in `/workspace` with convenience aliases:
- `rl-py` → `/workspace/envs/rl/.venv/bin/python`
- `sglang-py` → `/workspace/envs/sglang/.venv/bin/python`
- `sim-py` → `/workspace/envs/abc-sim/.venv/bin/python`

### Run any RL training or experiment command
```bash
# Sanity-check BF16 Ora forward + backward pass on H100
modal run modal_dev/app.py::run_cmd --env rl \
  --cmd "python modal_dev/rl_starter.py --check-bf16-forward"

# Multi-GPU run (e.g., 2x H100 or H200)
ORA_MODAL_GPU=H100:2 modal run modal_dev/app.py::run_cmd --env rl \
  --cmd "torchrun --nproc_per_node=2 your_rl_train.py"
```

### Live Browser Sim Playground
Drive and visually inspect base or RL-trained Ora checkpoints in your browser via an HTTPS Modal tunnel:

```bash
modal run modal_dev/app.py::playground --precision fp8 --stations 1
```

## On-Policy GRPO + LoRA RL Training (`1× H100`)

This repo includes an end-to-end on-policy **GRPO + LoRA** RL pipeline (`modal_dev/rl/rollout.py`, `modal_dev/rl/grpo.py`, `modal_dev/rl/train.py`) designed for a single **H100 (80GB)** under the `$50` spend guardrail:

- **Alternating subprocess architecture** (0 MB VRAM overlap between SGLang & PyTorch):
  1. `envs/sglang/.venv -m modal_dev.rl.rollout` runs patched SGLang BF16 with `capture_visual_features=True` (`qwen35-actor-postcast-image-v2`) and `return_logprob=True` across `N` concurrent headless ABC-Sim stations, saves `ep_XXXX.pt` trajectories, then releases 100% of GPU VRAM.
  2. `envs/rl/.venv -m modal_dev.rl.grpo` loads `Ora-BF16` with PEFT LoRA (`r=16`, `lora_alpha=32`, language attention + GDN + MLP only), computes zero-extra-VRAM reference logprobs via `with model.disable_adapter():`, replays exact protocol-masked logprobs (`Qwen35SglangProtocolCfg`) with injected BF16 visual features + windowed attention-KV eviction (`window_turns=1`), optimizes clipped GRPO + Schulman k3 KL penalty, saves lightweight LoRA adapters to `/vol/outputs/rl/<run_name>/iter-XXXX/adapter/`, and merges BF16 weights + Ora sidecars into `/tmp/rl_active_ckpt` for the next rollout iteration.

Launch a GRPO training run on Modal H100:

```bash
# Quick 2-iteration smoke run (~$0.50–$1.00 on H100)
modal run modal_dev/app.py::train_grpo \
  --run-name abc-grpo-smoke \
  --task turn_mug_right_side_up \
  --seeds 0 \
  --iters 2 \
  --group-size 4 \
  --num-stations 2 \
  --max-chunks 120

# Multi-task GRPO + LoRA training & periodic multi-task greedy eval
modal run modal_dev/app.py::train_grpo \
  --run-name abc-multitask-v1 \
  --tasks load_plates_into_dish_rack,inhand_transfer_item_to_other_side,hang_mug_on_mug_rack \
  --seeds 0,1 \
  --iters 10 \
  --group-size 8 \
  --num-stations 4 \
  --max-chunks 250 \
  --lr 1e-5 \
  --kl-beta 0.04 \
  --eval-every 2 \
  --eval-seeds 2,3

# Resume from the latest saved LoRA adapter in /vol/outputs/rl/abc-multitask-v1
modal run modal_dev/app.py::train_grpo \
  --run-name abc-grpo-v1 \
  --iters 20 \
  --resume
```

Inspect metrics & adapters on `ora-outputs`:

```bash
modal volume ls ora-outputs rl/abc-grpo-v1
modal volume get ora-outputs rl/abc-grpo-v1/metrics.jsonl ./metrics.jsonl
```

Attach a W&B secret (`ORA_MODAL_SECRETS=wandb-secret`) to stream per-iteration `mean_reward`, `success_rate`, `policy_loss`, `kl`, `clip_frac`, `mean_abs_logprob_diff`, and `grad_norm` live to Weights & Biases.

## GPU Overrides, Secrets, and Fetching Artifacts

- **Override GPU** for any command:
  ```bash
  ORA_MODAL_GPU=H200 modal run modal_dev/app.py::...
  ORA_MODAL_GPU=H100:2 modal run modal_dev/app.py::...
  ORA_MODAL_GPU=B200 modal run modal_dev/app.py::...
  ```
- **Attach W&B / Hugging Face Secrets**:
  Create secrets in Modal once (`modal secret create wandb-secret WANDB_API_KEY=...`), then pass:
  ```bash
  ORA_MODAL_SECRETS=wandb-secret,huggingface-secret modal run modal_dev/app.py::run_cmd ...
  ```
- **Inspect or download results from Modal Volumes**:
  ```bash
  modal volume ls ora-outputs evals/smoke-fp8
  modal volume get ora-outputs evals/smoke-fp8/report.json ./report.json
  ```

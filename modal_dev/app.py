"""Modal entrypoints for Ora RL development, volume hydration, evaluation, and interactive GPUs.

All GPU/CPU entrypoints enforce a fail-closed spend guardrail (default $50.00 USD,
configurable via `ORA_MODAL_BUDGET_USD` or `modal run modal_dev/app.py::budget_set`).

Quick commands (from repo root):
  # 0. Check or configure the spend guardrail ($0 — runs locally)
  modal run modal_dev/app.py::budget_status
  modal run modal_dev/app.py::budget_set --limit 50.0

  # 1. One-time hydration of persistent volumes (BF16 + FP8 checkpoints & all ABC sim assets)
  modal run modal_dev/app.py::setup_volumes

  # 2. Verify CUDA 13, patched SGLang contract tests, and MuJoCo EGL on H100
  modal run modal_dev/app.py::smoke_test

  # 3. Run a 1-trial headless ABC rollout on H100
  modal run modal_dev/app.py::eval_trial --tasks '^put_plastic_bottles_in_bin$' --seeds 0

  # 4. Open an interactive GPU dev shell (fast code sync, persistent volumes)
  modal shell modal_dev/app.py::dev_shell

  # 5. Launch a persistent GPU Sandbox (attach from multiple terminals with `modal shell <id>`)
  modal run modal_dev/app.py::sandbox --gpu H100 --hours 4

  # 6. Run any custom RL training / rollout command on Modal GPU
  modal run modal_dev/app.py::run_cmd --env rl --cmd "python modal_dev/rl_starter.py --help"

  # 7. Launch iterative on-policy GRPO + LoRA RL training on 1x H100
  modal run modal_dev/app.py::train_grpo --run-name abc-grpo-v1 --task turn_mug_right_side_up --seeds 0,1 --iters 10 --group-size 8

  # 8. Override GPU anytime via env var:
  ORA_MODAL_GPU=H200 modal run modal_dev/app.py::eval_trial ...
  ORA_MODAL_GPU=H100:2 modal run modal_dev/app.py::run_cmd --cmd "..."
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import modal

from modal_dev.budget import (
    DEFAULT_BUDGET_USD,
    BudgetExceededError,
    _record_run_locally_and_remote,
    clamp_decorator_timeout,
    container_budget_guard,
    effective_limit_usd,
    format_budget_status,
    get_budget_status,
    local_budget_guard,
    plan_budget,
    reserve_sandbox_budget,
    set_budget_limit,
    settle_sandbox_run,
    sync_ledgers,
    total_spent_usd,
    utc_now_iso,
)
from modal_dev.config import (
    APP_NAME,
    CACHE_MOUNT,
    DEFAULT_GPU,
    MODELS_MOUNT,
    OPT_ABC_RIGOR_DIR,
    OPT_ABC_SIM_VENV,
    OPT_RL_VENV,
    OPT_SGLANG_VENV,
    OUTPUTS_MOUNT,
    SIM_ASSETS_MOUNT,
    VOLUMES,
    cache_vol,
    configured_secrets,
    models_vol,
    outputs_vol,
    sim_assets_vol,
)
from modal_dev.image import dev_image
from modal_dev.runtime import bootstrap_workspace, managed_sglang_and_stations

app = modal.App(APP_NAME)
SECRETS = configured_secrets()

# Default requested timeouts (seconds); automatically clamped to remaining budget
# at import time (decorator) and dynamically at pre-flight / inside containers.
HYDRATE_CPU, HYDRATE_MEM_MB, HYDRATE_TIMEOUT_S = 8, 16384, 60 * 60
SMOKE_CPU, SMOKE_MEM_MB, SMOKE_TIMEOUT_S = 8, 32768, 60 * 20
EVAL_CPU, EVAL_MEM_MB, EVAL_TIMEOUT_S = 12, 49152, 60 * 60 * 4
RUN_CMD_CPU, RUN_CMD_MEM_MB, RUN_CMD_TIMEOUT_S = 12, 65536, 60 * 60 * 12
DEV_SHELL_CPU, DEV_SHELL_MEM_MB, DEV_SHELL_TIMEOUT_S = 12, 65536, 60 * 60 * 6
PLAYGROUND_CPU, PLAYGROUND_MEM_MB, PLAYGROUND_TIMEOUT_S = 12, 49152, 60 * 60 * 3
# Match the requested resources in both the local and container-side spend guards.
GRPO_COMPACT = os.environ.get("ORA_GRPO_COMPACT", "0")
TRAIN_GRPO_CPU, TRAIN_GRPO_MEM_MB = (6, 32768) if GRPO_COMPACT == "1" else (12, 65536)
TRAIN_GRPO_TIMEOUT_S = 60 * 60 * 6

_CALLER_TIMEOUT_GRACE_S = 30.0


def _expand_seeds_spec(seeds: str | None) -> str | None:
    """Expand seed range specs (e.g. '0-4' or '0-2,7,9-10') into comma-separated ints for `ora.playground.suite`."""
    if seeds is None:
        return None
    raw = seeds.strip()
    if not raw:
        return None
    expanded: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid seed range {part!r}: end < start")
            expanded.extend(str(s) for s in range(lo, hi + 1))
        else:
            expanded.append(str(int(part)))
    return ",".join(expanded) if expanded else None


def _await_call_with_budget_cancel(handle: modal.FunctionCall, *, timeout_seconds: int, job: str):
    """Wait for a Modal FunctionCall up to its budget-clamped deadline, cancelling on timeout."""
    try:
        return handle.get(timeout=float(timeout_seconds) + _CALLER_TIMEOUT_GRACE_S)
    except TimeoutError as exc:
        try:
            handle.cancel(terminate_containers=True)
        except Exception:
            pass
        raise BudgetExceededError(
            f"{job!r} exceeded its budget-clamped timeout ({timeout_seconds}s) and was cancelled."
        ) from exc


# ---------------------------------------------------------------------------
# 0. Spend-Limit Guardrail Management ($0 — runs purely locally)
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def budget_status(
    recent: int = 15,
    include_modal_billing: bool = True,
    as_json: bool = False,
) -> None:
    """Display tracked Modal spend, remaining budget, limit, and recent runs."""
    status = get_budget_status(
        volume=outputs_vol,
        default_gpu=DEFAULT_GPU,
        recent=recent,
        include_modal_billing=include_modal_billing,
    )
    if as_json:
        print(json.dumps(status, indent=2))
    else:
        print(format_budget_status(status))


@app.local_entrypoint()
def budget_set(limit: float = DEFAULT_BUDGET_USD) -> None:
    """Set the persistent spend limit (USD) in both the volume ledger and local mirror."""
    updated = set_budget_limit(limit, volume=outputs_vol)
    spent = total_spent_usd(updated)
    eff_limit = effective_limit_usd(updated)
    remaining = max(0.0, eff_limit - spent)
    print(
        f"Updated Ora Modal spend limit to ${updated['limit_usd']:.2f} "
        f"(tracked spend: ${spent:.4f}, remaining: ${remaining:.4f})."
    )
    if eff_limit != float(updated["limit_usd"]):
        print(
            f"Note: ORA_MODAL_BUDGET_USD is currently set in your shell (${eff_limit:.2f}) "
            "and takes precedence over the persisted limit while set."
        )


# ---------------------------------------------------------------------------
# 1. Persistent volume hydration (runs on CPU — no GPU cost for downloads!)
# ---------------------------------------------------------------------------
@app.function(
    image=dev_image,
    cpu=HYDRATE_CPU,
    memory=HYDRATE_MEM_MB,
    timeout=clamp_decorator_timeout(
        HYDRATE_TIMEOUT_S, gpu=None, cpu=HYDRATE_CPU, memory_mb=HYDRATE_MEM_MB
    ),
    volumes=VOLUMES,
    secrets=SECRETS,
)
def _hydrate_volumes(
    components: list[str],
    skip_models: bool = False,
    skip_assets: bool = False,
    asset_jobs: int = 8,
    budget_run_id: str | None = None,
    budget_timeout_seconds: int = HYDRATE_TIMEOUT_S,
) -> dict:
    with container_budget_guard(
        "setup_volumes",
        run_id=budget_run_id,
        gpu=None,
        cpu=HYDRATE_CPU,
        memory_mb=HYDRATE_MEM_MB,
        timeout_seconds=budget_timeout_seconds,
        outputs_vol=outputs_vol,
    ):
        ws = bootstrap_workspace(build_mjshare=False)
        summary: dict = {"models": [], "assets": "skipped", "backgrounds": "skipped"}

        if not skip_models and components:
            print(f"Downloading Ora HF components {components} -> {MODELS_MOUNT} ...", flush=True)
            subprocess.run(
                [
                    f"{OPT_RL_VENV}/bin/python",
                    "-m",
                    "modal_dev.runtime",
                    "install-models",
                    "--models-dir",
                    MODELS_MOUNT,
                    "--components",
                    *components,
                ],
                cwd=ws,
                env={**os.environ, "PYTHONPATH": str(ws)},
                check=True,
            )
            models_vol.commit()
            summary["models"] = components
            print(f"Committed models volume: {components}", flush=True)

        if not skip_assets:
            print(f"Installing ABC-Sim mesh/texture asset packages -> {SIM_ASSETS_MOUNT} ...", flush=True)
            sim_py = f"{OPT_ABC_SIM_VENV}/bin/python"
            sim_env = {**os.environ, "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}"}

            # Query required packages via ora.sim.abc.assets
            out = subprocess.check_output(
                [sim_py, "-m", "ora.sim.abc.assets", "--all"],
                cwd=ws,
                env=sim_env,
                text=True,
            )
            # Line looks like: python .../prepare.py --sim-package pkg1 pkg2 ...
            marker = "--sim-package "
            pkgs: list[str] = []
            for line in out.splitlines():
                if marker in line:
                    pkgs.extend(shlex.split(line.split(marker, 1)[1]))
            pkgs = list(dict.fromkeys(pkgs))
            print(f"Found {len(pkgs)} asset packages: {pkgs}", flush=True)

            # Install in parallel with bounded concurrency
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _install_pkg(pkg: str) -> str:
                subprocess.run(
                    [sim_py, f"{OPT_ABC_RIGOR_DIR}/prepare.py", "--sim-package", pkg],
                    cwd=ws,
                    env=sim_env,
                    check=True,
                )
                return pkg

            with ThreadPoolExecutor(max_workers=max(1, asset_jobs)) as pool:
                futs = {pool.submit(_install_pkg, p): p for p in pkgs}
                for fut in as_completed(futs):
                    done_pkg = fut.result()
                    print(f"  asset ready: {done_pkg}", flush=True)

            check_out = subprocess.check_output(
                [sim_py, "-m", "ora.sim.abc.assets", "--all", "--check"],
                cwd=ws,
                env=sim_env,
                text=True,
            )
            if "MISSING" in check_out:
                raise RuntimeError(f"Some ABC sim assets are still missing:\n{check_out}")
            sim_assets_vol.commit()
            summary["assets"] = f"verified ({len(pkgs)} packages)"
            print(f"Committed sim-assets volume ({len(pkgs)} packages verified).", flush=True)

            # Build procedural station backgrounds once into cache volume
            print("Generating shared procedural station backgrounds -> /vol/cache/abc_sim ...", flush=True)
            subprocess.run(
                [
                    sim_py,
                    "-c",
                    "from ora.playground.stations.backgrounds import catalog, ensure_package; "
                    "c = catalog(ensure_package()); print('backgrounds ready:', list(c.keys()))",
                ],
                cwd=ws,
                env=sim_env,
                check=True,
            )
            cache_vol.commit()
            summary["backgrounds"] = "ready"

        return summary


@app.local_entrypoint()
def setup_volumes(
    components: str = "policy,policy-fp8,dflash2-fp8",
    skip_models: bool = False,
    skip_assets: bool = False,
    asset_jobs: int = 8,
) -> None:
    """Hydrate persistent Modal volumes with Ora checkpoints (BF16 + FP8) and ABC sim assets.

    Args:
        components: Comma-separated components from scripts/playground_models.py RELEASE:
            policy (BF16, for RL training), policy-fp8, dflash2-fp8, dflash2, policy-nvfp4, dflash2-nvfp4.
        skip_models: Skip downloading HF model checkpoints.
        skip_assets: Skip downloading ABC-Sim mesh assets & procedural backgrounds.
        asset_jobs: Number of parallel asset package downloads.
    """
    comp_list = [c.strip() for c in components.split(",") if c.strip()]
    with local_budget_guard(
        "setup_volumes",
        gpu=None,
        cpu=HYDRATE_CPU,
        memory_mb=HYDRATE_MEM_MB,
        requested_timeout_seconds=HYDRATE_TIMEOUT_S,
        volume=outputs_vol,
    ) as plan:
        handle = _hydrate_volumes.spawn(
            components=comp_list,
            skip_models=skip_models,
            skip_assets=skip_assets,
            asset_jobs=asset_jobs,
            budget_run_id=plan.run_id,
            budget_timeout_seconds=plan.timeout_seconds,
        )
        res = _await_call_with_budget_cancel(
            handle, timeout_seconds=plan.timeout_seconds, job="setup_volumes"
        )
    print("\nVolume hydration complete:")
    print(json.dumps(res, indent=2))


# ---------------------------------------------------------------------------
# 2. GPU Runtime & RL Contract Smoke Test
# ---------------------------------------------------------------------------
@app.function(
    image=dev_image,
    gpu=DEFAULT_GPU,
    cpu=SMOKE_CPU,
    memory=SMOKE_MEM_MB,
    timeout=clamp_decorator_timeout(
        SMOKE_TIMEOUT_S, gpu=DEFAULT_GPU, cpu=SMOKE_CPU, memory_mb=SMOKE_MEM_MB
    ),
    volumes=VOLUMES,
    secrets=SECRETS,
)
def _run_smoke_test(
    check_sim_render: bool = True,
    budget_run_id: str | None = None,
    budget_timeout_seconds: int = SMOKE_TIMEOUT_S,
) -> dict:
    with container_budget_guard(
        "smoke_test",
        run_id=budget_run_id,
        gpu=DEFAULT_GPU,
        cpu=SMOKE_CPU,
        memory_mb=SMOKE_MEM_MB,
        timeout_seconds=budget_timeout_seconds,
        outputs_vol=outputs_vol,
    ):
        ws = bootstrap_workspace(build_mjshare=True)
        report: dict = {}

        print("=== 1. GPU & CUDA 13 Toolkit ===", flush=True)
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip()
        nvcc_info = subprocess.check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1]
        print(f"GPU:  {gpu_info}")
        print(f"NVCC: {nvcc_info}")
        report["gpu"] = gpu_info
        report["nvcc"] = nvcc_info

        print("\n=== 2. SGLang Patched Runtime Audit & Contract Tests ===", flush=True)
        sglang_py = f"{OPT_SGLANG_VENV}/bin/python"
        subprocess.run(
            [
                sglang_py,
                "-c",
                "import torch, sglang; "
                "assert torch.cuda.is_available(), 'CUDA unavailable'; "
                "from ora.rl.rollout.sglang_serving import validate_serving_runtime; "
                "validate_serving_runtime(audit_files=True); "
                "print('SGLang runtime audit PASSED:', sglang.__version__, 'CUDA:', torch.version.cuda)",
            ],
            cwd=ws,
            env={**os.environ, "PYTHONPATH": str(ws)},
            check=True,
        )
        subprocess.run(
            [
                sglang_py,
                "-m",
                "pytest",
                "-q",
                "envs/sglang/tests",
                "ora/tests/rl/rollout/test_sglang_protocol.py",
            ],
            cwd=ws,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ws)},
            check=True,
        )
        report["sglang_contracts"] = "passed"

        print("\n=== 3. RL Training Env Check ===", flush=True)
        rl_py = f"{OPT_RL_VENV}/bin/python"
        subprocess.run(
            [
                rl_py,
                "-c",
                "import torch, transformers, peft, accelerate, wandb, einops; "
                "from transformers import Qwen3_5ForConditionalGeneration; "
                "from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg; "
                "assert torch.cuda.is_available(); "
                "x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16); "
                "_ = x @ x.T; torch.cuda.synchronize(); "
                "print('RL env PASSED: torch', torch.__version__, 'GPU BF16 matmul ok')",
            ],
            cwd=ws,
            env={**os.environ, "PYTHONPATH": str(ws)},
            check=True,
        )
        report["rl_env"] = "passed"

        print("\n=== 4. Volume Inventory ===", flush=True)
        installed_models = sorted(
            p.name for p in Path(MODELS_MOUNT).iterdir() if not p.name.startswith(".") and (p / "config.json").exists()
        )
        report["installed_models"] = installed_models
        print(f"Models on {MODELS_MOUNT}: {installed_models}")

        if check_sim_render:
            print("\n=== 5. MuJoCo Headless EGL Rendering & ABC-Sim Check ===", flush=True)
            sim_py = f"{OPT_ABC_SIM_VENV}/bin/python"
            sim_env = {**os.environ, "MUJOCO_GL": "egl", "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}"}
            check_out = subprocess.check_output(
                [sim_py, "-m", "ora.sim.abc.assets", "--all", "--check"],
                cwd=ws,
                env=sim_env,
                text=True,
            )
            missing = [line for line in check_out.splitlines() if "MISSING" in line]
            report["sim_assets_missing"] = len(missing)
            if missing:
                print(f"WARNING: {len(missing)} asset packages missing (run setup_volumes to hydrate).")
            else:
                subprocess.run(
                    [
                        sim_py,
                        "-c",
                        "import mujoco, abc_sim; "
                        "from ora.sim.abc.tasks.registry import resolve_task_spec; "
                        "spec = resolve_task_spec('put_plastic_bottles_in_bin'); "
                        "env = abc_sim.make_env(task=spec.name, render_cameras=True); "
                        "obs, info = env.reset(seed=0); "
                        "imgs = {}; "
                        "[imgs.update({f'{k}.{sk}': sv.shape for sk, sv in v.items() if hasattr(sv, 'shape') and len(sv.shape) == 3}) "
                        "if isinstance(v, dict) else (imgs.__setitem__(k, v.shape) if hasattr(v, 'shape') and len(v.shape) == 3 else None) "
                        "for k, v in obs.items()]; "
                        "env.close(); "
                        "assert len(imgs) >= 3, f'Expected >=3 rendered camera images, got {imgs} (obs keys={list(obs.keys())})'; "
                        "print('ABC-Sim EGL render PASSED:', spec.name, imgs)",
                    ],
                    cwd=ws,
                    env=sim_env,
                    check=True,
                )
                report["sim_egl_render"] = "passed"

        return report


@app.local_entrypoint()
def smoke_test(check_sim_render: bool = True) -> None:
    """Verify CUDA 13, patched SGLang contracts, RL env, and headless MuJoCo EGL on GPU."""
    with local_budget_guard(
        "smoke_test",
        gpu=DEFAULT_GPU,
        cpu=SMOKE_CPU,
        memory_mb=SMOKE_MEM_MB,
        requested_timeout_seconds=SMOKE_TIMEOUT_S,
        volume=outputs_vol,
    ) as plan:
        handle = _run_smoke_test.spawn(
            check_sim_render=check_sim_render,
            budget_run_id=plan.run_id,
            budget_timeout_seconds=plan.timeout_seconds,
        )
        res = _await_call_with_budget_cancel(
            handle, timeout_seconds=plan.timeout_seconds, job="smoke_test"
        )
    print("\n=== Smoke Test Summary ===")
    print(json.dumps(res, indent=2))


# ---------------------------------------------------------------------------
# 3. Headless ABC / Reasoning-PnP Evaluation & Parallel Fan-Out
# ---------------------------------------------------------------------------
@app.function(
    image=dev_image,
    gpu=DEFAULT_GPU,
    cpu=EVAL_CPU,
    memory=EVAL_MEM_MB,
    timeout=clamp_decorator_timeout(
        EVAL_TIMEOUT_S, gpu=DEFAULT_GPU, cpu=EVAL_CPU, memory_mb=EVAL_MEM_MB
    ),
    volumes=VOLUMES,
    secrets=SECRETS,
)
def _run_eval_worker(
    *,
    out_subdir: str,
    suite: str = "abc_crank",
    tasks_regex: str | None = None,
    seeds: str | None = None,
    precision: str = "fp8",
    checkpoint: str | None = None,
    adapter: str | None = None,
    drafter: str = "none",
    num_stations: int = 2,
    max_clients: int = 4,
    max_context_tokens: int = 131_072,
    num_chunks: int | None = None,
    record: bool = False,
    budget_run_id: str | None = None,
    budget_timeout_seconds: int = EVAL_TIMEOUT_S,
) -> dict:
    with container_budget_guard(
        "eval_worker",
        run_id=budget_run_id,
        gpu=DEFAULT_GPU,
        cpu=EVAL_CPU,
        memory_mb=EVAL_MEM_MB,
        timeout_seconds=budget_timeout_seconds,
        outputs_vol=outputs_vol,
    ):
        ws = bootstrap_workspace(build_mjshare=True)
        out_dir = Path(OUTPUTS_MOUNT) / "evals" / out_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        log_dir = out_dir / "_logs"

        merged_dir: Path | None = None
        effective_checkpoint = checkpoint
        effective_precision = precision
        t0 = time.monotonic()
        try:
            if adapter:
                base_ckpt = checkpoint or f"{MODELS_MOUNT}/policy"
                merged_dir = Path("/tmp/eval_merged_ckpt")
                merge_env = {
                    **os.environ,
                    "VIRTUAL_ENV": OPT_RL_VENV,
                    "PATH": f"{OPT_RL_VENV}/bin:/usr/local/cuda/bin:{os.environ.get('PATH', '')}",
                    "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}:{os.environ.get('PYTHONPATH', '')}",
                }
                merge_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                merge_cmd = [
                    f"{OPT_RL_VENV}/bin/python",
                    "-m",
                    "modal_dev.rl.grpo",
                    "--merge-only",
                    "--base-checkpoint",
                    str(base_ckpt),
                    "--adapter-in",
                    str(adapter),
                    "--merge-out-dir",
                    str(merged_dir),
                ]
                print("Merging LoRA adapter for eval:", " ".join(merge_cmd), flush=True)
                subprocess.run(merge_cmd, cwd=ws, env=merge_env, check=True)
                effective_checkpoint = str(merged_dir)
                effective_precision = "bf16"

            with managed_sglang_and_stations(
                precision=effective_precision,
                checkpoint=effective_checkpoint,
                drafter=drafter,
                num_stations=num_stations,
                max_clients=max_clients,
                max_context_tokens=max_context_tokens,
                log_dir=log_dir,
            ) as svc:
                station_spec = ",".join(str(p) for p in svc["station_ports"])
                cmd = [
                    f"{OPT_ABC_SIM_VENV}/bin/python",
                    "-m",
                    "ora.playground.suite",
                    str(out_dir),
                    "--suite",
                    suite,
                    "--model",
                    str(svc["model_port"]),
                    "--stations",
                    station_spec,
                ]
                if tasks_regex:
                    cmd.extend(["--tasks", tasks_regex])
                expanded_seeds = _expand_seeds_spec(seeds)
                if expanded_seeds is not None:
                    cmd.extend(["--seeds", expanded_seeds])
                if num_chunks is not None:
                    cmd.extend(["--num-chunks", str(num_chunks)])
                if record:
                    cmd.extend(["--record", str(out_dir / "recordings")])

                print("Running suite:", " ".join(cmd), flush=True)
                subprocess.run(
                    cmd,
                    cwd=ws,
                    env={**os.environ, "MUJOCO_GL": "egl", "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}"},
                    check=True,
                )
        finally:
            if merged_dir is not None and merged_dir.exists():
                shutil.rmtree(merged_dir, ignore_errors=True)

        cache_vol.commit()
        outputs_vol.commit()

        report_path = out_dir / "report.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        report["wall_seconds"] = round(time.monotonic() - t0, 1)
        report["output_dir"] = str(out_dir)
        return report


@app.local_entrypoint()
def eval_trial(
    out: str = "smoke-fp8",
    suite: str = "abc_crank",
    tasks: str = "^put_plastic_bottles_in_bin$",
    seeds: str = "0",
    precision: str = "fp8",
    checkpoint: str = "",
    adapter: str = "",
    drafter: str = "none",
    stations: int = 1,
    num_chunks: int = 0,
    record: bool = False,
) -> None:
    """Run headless ABC / reasoning_pnp evaluation trial(s) on a Modal GPU.

    Examples:
      modal run modal_dev/app.py::eval_trial --tasks '^put_plastic_bottles_in_bin$' --seeds 0
      modal run modal_dev/app.py::eval_trial --suite v1 --tasks '^reasoning_pnp_ctrl' --seeds 0 --precision bf16
      modal run modal_dev/app.py::eval_trial --checkpoint /vol/outputs/rl/run1/ckpt-100 --precision bf16 --seeds 0-4
      modal run modal_dev/app.py::eval_trial --adapter /vol/outputs/rl/plates-hillclimb-v2/iter-0001/adapter --tasks '^load_plates_into_dish_rack$' --seeds 10-19
    """
    with local_budget_guard(
        "eval_trial",
        gpu=DEFAULT_GPU,
        cpu=EVAL_CPU,
        memory_mb=EVAL_MEM_MB,
        requested_timeout_seconds=EVAL_TIMEOUT_S,
        volume=outputs_vol,
    ) as plan:
        handle = _run_eval_worker.spawn(
            out_subdir=out,
            suite=suite,
            tasks_regex=tasks or None,
            seeds=seeds or None,
            precision=precision,
            checkpoint=checkpoint or None,
            adapter=adapter or None,
            drafter=drafter,
            num_stations=stations,
            max_clients=max(4, stations * 2),
            num_chunks=num_chunks if num_chunks > 0 else None,
            record=record,
            budget_run_id=plan.run_id,
            budget_timeout_seconds=plan.timeout_seconds,
        )
        res = _await_call_with_budget_cancel(
            handle, timeout_seconds=plan.timeout_seconds, job="eval_trial"
        )
    print("\n=== Eval Report ===")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def eval_suite_parallel(
    out: str = "abc-parallel-fp8",
    suite: str = "abc_crank",
    seeds: str = "0-19",
    precision: str = "fp8",
    checkpoint: str = "",
    drafter: str = "none",
    workers: int = 4,
    stations_per_worker: int = 4,
) -> None:
    """Shard a full benchmark suite across multiple Modal GPUs in parallel.

    Each worker container gets a disjoint slice of tasks and an equal share of
    the remaining spend budget so parallel fan-out cannot breach the cap.
    """
    from ora.playground.suite import load_suite

    cfg = load_suite(suite)
    all_tasks: list[str] = list(cfg["tasks"])
    shards: list[list[str]] = [[] for _ in range(min(workers, len(all_tasks)))]
    for i, task_name in enumerate(all_tasks):
        shards[i % len(shards)].append(task_name)

    ledger = sync_ledgers(volume=outputs_vol, persist_local=True)
    plan = plan_budget(
        job="eval_suite_parallel",
        ledger=ledger,
        gpu=DEFAULT_GPU,
        cpu=EVAL_CPU,
        memory_mb=EVAL_MEM_MB,
        requested_timeout_seconds=EVAL_TIMEOUT_S,
        workers=len(shards),
    )
    print(plan.format_banner(), flush=True)
    print(
        f"Launching {len(shards)} parallel Modal {DEFAULT_GPU} workers for suite={suite} "
        f"({len(all_tasks)} tasks, seeds={seeds}, precision={precision})..."
    )

    handles: list[tuple[int, list[str], str, str, float, modal.FunctionCall]] = []
    shard_statuses: dict[int, tuple[str, float, str]] = {}
    try:
        for idx, shard_tasks in enumerate(shards):
            regex = "^(" + "|".join(shard_tasks) + ")$"
            worker_run_id = plan.worker_run_id(idx)
            started_at = utc_now_iso()
            t0 = time.monotonic()
            h = _run_eval_worker.spawn(
                out_subdir=f"{out}/shard-{idx:02d}",
                suite=suite,
                tasks_regex=regex,
                seeds=seeds,
                precision=precision,
                checkpoint=checkpoint or None,
                drafter=drafter,
                num_stations=stations_per_worker,
                max_clients=max(4, stations_per_worker * 2),
                budget_run_id=worker_run_id,
                budget_timeout_seconds=plan.timeout_seconds,
            )
            handles.append((idx, shard_tasks, worker_run_id, started_at, t0, h))

        results = []
        for idx, shard_tasks, worker_run_id, started_at, t0, h in handles:
            remaining_wait = max(1.0, (t0 + plan.timeout_seconds + _CALLER_TIMEOUT_GRACE_S) - time.monotonic())
            try:
                r = h.get(timeout=remaining_wait)
                elapsed = max(0.0, time.monotonic() - t0)
                shard_statuses[idx] = ("completed", elapsed, f"shard={idx:02d}")
                print(f"Shard {idx:02d} ({len(shard_tasks)} tasks) done: {r.get('strict_percent', '?')}%")
                results.append(r)
            except TimeoutError as exc:
                elapsed = max(0.0, time.monotonic() - t0)
                shard_statuses[idx] = ("timeout", elapsed, f"shard={idx:02d} budget timeout")
                try:
                    h.cancel(terminate_containers=True)
                except Exception:
                    pass
                raise BudgetExceededError(
                    f"Shard {idx:02d} exceeded per-worker budget timeout ({plan.timeout_seconds}s) and was cancelled."
                ) from exc
            except BaseException as exc:
                elapsed = max(0.0, time.monotonic() - t0)
                shard_statuses[idx] = ("failed", elapsed, f"shard={idx:02d} {type(exc).__name__}")
                raise
    finally:
        # Cancel any still-running shards if we aborted early, and record every shard's spend.
        for idx, _shard_tasks, worker_run_id, started_at, t0, h in handles:
            if idx not in shard_statuses:
                try:
                    h.cancel(terminate_containers=True)
                except Exception:
                    pass
                elapsed = max(0.0, time.monotonic() - t0)
                shard_statuses[idx] = ("cancelled", elapsed, f"shard={idx:02d} aborted")
            status, elapsed, note = shard_statuses[idx]
            _record_run_locally_and_remote(
                run_id=worker_run_id,
                job=f"eval_suite_parallel/shard-{idx:02d}",
                gpu=plan.gpu,
                cpu=plan.cpu,
                memory_mb=plan.memory_mb,
                is_sandbox=False,
                elapsed_seconds=elapsed,
                status=status,
                started_at=started_at,
                note=note,
                volume=outputs_vol,
            )

    total_trials = sum(r.get("trials", 0) for r in results)
    total_complete = sum(r.get("complete", 0) for r in results)
    total_success = sum(r.get("success", 0) for r in results)
    total_errors = sum(r.get("error", 0) for r in results)
    summary = {
        "suite": suite,
        "precision": precision,
        "workers": len(shards),
        "trials": total_trials,
        "complete": total_complete,
        "success": total_success,
        "error": total_errors,
        "strict_percent": round(100.0 * total_success / max(1, total_trials), 2),
    }
    print("\n=== Aggregated Parallel Suite Summary ===")
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# 4. General GPU Command Runner (for RL training, profiling, rollouts, pytest)
# ---------------------------------------------------------------------------
@app.function(
    image=dev_image,
    gpu=DEFAULT_GPU,
    cpu=RUN_CMD_CPU,
    memory=RUN_CMD_MEM_MB,
    timeout=clamp_decorator_timeout(
        RUN_CMD_TIMEOUT_S, gpu=DEFAULT_GPU, cpu=RUN_CMD_CPU, memory_mb=RUN_CMD_MEM_MB
    ),
    volumes=VOLUMES,
    secrets=SECRETS,
)
def _run_gpu_command(
    cmd: str,
    env_name: str = "rl",
    build_mjshare: bool = False,
    budget_run_id: str | None = None,
    budget_timeout_seconds: int = RUN_CMD_TIMEOUT_S,
) -> int:
    with container_budget_guard(
        "run_cmd",
        run_id=budget_run_id,
        gpu=DEFAULT_GPU,
        cpu=RUN_CMD_CPU,
        memory_mb=RUN_CMD_MEM_MB,
        timeout_seconds=budget_timeout_seconds,
        outputs_vol=outputs_vol,
    ):
        ws = bootstrap_workspace(build_mjshare=build_mjshare)
        venv_map = {
            "rl": OPT_RL_VENV,
            "sglang": OPT_SGLANG_VENV,
            "abc-sim": OPT_ABC_SIM_VENV,
        }
        if env_name not in venv_map:
            raise ValueError(f"Unknown env {env_name!r}; choose from {list(venv_map)}")
        venv = venv_map[env_name]
        run_env = {
            **os.environ,
            "VIRTUAL_ENV": venv,
            "PATH": f"{venv}/bin:/usr/local/cuda/bin:{os.environ.get('PATH', '')}",
            "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}:{os.environ.get('PYTHONPATH', '')}",
        }
        print(f"[modal {DEFAULT_GPU} | env={env_name}] $ {cmd}", flush=True)
        proc = subprocess.run(["bash", "-lc", cmd], cwd=ws, env=run_env, check=False)
        outputs_vol.commit()
        models_vol.commit()
        cache_vol.commit()
        if proc.returncode != 0:
            raise RuntimeError(f"Command exited with code {proc.returncode}")
        return proc.returncode


@app.local_entrypoint()
def run_cmd(cmd: str, env: str = "rl", build_mjshare: bool = False) -> None:
    """Run any command / RL script on Modal GPU with /workspace synced and volumes mounted.

    Examples:
      modal run modal_dev/app.py::run_cmd --env rl --cmd "python modal_dev/rl_starter.py --task put_plastic_bottles_in_bin"
      ORA_MODAL_GPU=H100:2 modal run modal_dev/app.py::run_cmd --env rl --cmd "torchrun --nproc_per_node=2 ..."
    """
    with local_budget_guard(
        "run_cmd",
        gpu=DEFAULT_GPU,
        cpu=RUN_CMD_CPU,
        memory_mb=RUN_CMD_MEM_MB,
        requested_timeout_seconds=RUN_CMD_TIMEOUT_S,
        volume=outputs_vol,
    ) as plan:
        handle = _run_gpu_command.spawn(
            cmd=cmd,
            env_name=env,
            build_mjshare=build_mjshare,
            budget_run_id=plan.run_id,
            budget_timeout_seconds=plan.timeout_seconds,
        )
        _await_call_with_budget_cancel(
            handle, timeout_seconds=plan.timeout_seconds, job="run_cmd"
        )


# ---------------------------------------------------------------------------
# 5. Interactive GPU Dev Shell (`modal shell modal_dev/app.py::dev_shell`)
# ---------------------------------------------------------------------------
@app.function(
    image=dev_image,
    gpu=DEFAULT_GPU,
    cpu=DEV_SHELL_CPU,
    memory=DEV_SHELL_MEM_MB,
    timeout=clamp_decorator_timeout(
        DEV_SHELL_TIMEOUT_S, gpu=DEFAULT_GPU, cpu=DEV_SHELL_CPU, memory_mb=DEV_SHELL_MEM_MB
    ),
    volumes=VOLUMES,
    secrets=SECRETS,
)
def dev_shell() -> None:
    """Target for `modal shell modal_dev/app.py::dev_shell`."""
    with container_budget_guard(
        "dev_shell",
        run_id=None,
        gpu=DEFAULT_GPU,
        cpu=DEV_SHELL_CPU,
        memory_mb=DEV_SHELL_MEM_MB,
        timeout_seconds=DEV_SHELL_TIMEOUT_S,
        outputs_vol=outputs_vol,
    ):
        bootstrap_workspace(build_mjshare=True)


# ---------------------------------------------------------------------------
# 6. Long-Lived Interactive GPU Sandbox (multi-terminal tmux / port tunnel)
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def sandbox(
    gpu: str = "",
    hours: float = 4.0,
    port: int = 0,
    cpu: int = 12,
    memory_gb: int = 64,
) -> None:
    """Spin up an interactive GPU Sandbox and print the `modal shell` command to attach.

    Timeout is automatically clamped to the remaining spend budget (including
    Modal's 3x Sandbox CPU/RAM rate) and reserved fail-closed in the ledger.

    Examples:
      modal run modal_dev/app.py::sandbox
      modal run modal_dev/app.py::sandbox --gpu H200 --hours 8 --port 8770
    """
    target_gpu = gpu or DEFAULT_GPU
    requested_timeout_s = int(hours * 3600)
    memory_mb = int(memory_gb * 1024)

    ledger = sync_ledgers(volume=outputs_vol, persist_local=True)
    plan = plan_budget(
        job="sandbox",
        ledger=ledger,
        gpu=target_gpu,
        cpu=cpu,
        memory_mb=memory_mb,
        requested_timeout_seconds=requested_timeout_s,
        workers=1,
        is_sandbox=True,
    )
    print(plan.format_banner(), flush=True)

    kwargs: dict = {
        "app": app,
        "image": dev_image,
        "gpu": target_gpu,
        "cpu": cpu,
        "memory": memory_mb,
        "timeout": plan.timeout_seconds,
        "volumes": VOLUMES,
        "secrets": SECRETS,
    }
    if port > 0:
        kwargs["encrypted_ports"] = [port]

    started_at = utc_now_iso()
    t0 = time.monotonic()
    with modal.enable_output():
        sb = modal.Sandbox.create(**kwargs)

    # Record fail-closed reservation immediately for the clamped lifetime.
    reserve_sandbox_budget(
        plan=plan,
        sandbox_id=sb.object_id,
        started_at=started_at,
        volume=outputs_vol,
    )

    # Bootstrap workspace symlinks and volumes right away.
    init = sb.exec(
        f"{OPT_RL_VENV}/bin/python",
        "-c",
        "from modal_dev.runtime import bootstrap_workspace; bootstrap_workspace(build_mjshare=True); print('READY')",
    )
    init.wait()
    out = init.stdout.read().strip()
    if init.returncode != 0:
        err = init.stderr.read()
        sb.terminate()
        elapsed = max(0.0, time.monotonic() - t0)
        settle_sandbox_run(
            plan=plan,
            sandbox_id=sb.object_id,
            elapsed_seconds=elapsed,
            status="failed",
            started_at=started_at,
            note="sandbox bootstrap failed",
            volume=outputs_vol,
        )
        raise RuntimeError(f"Sandbox bootstrap failed:\n{out}\n{err}")

    effective_hours = plan.timeout_seconds / 3600.0
    clamp_str = f" (clamped from {hours:.2f}h to fit budget)" if plan.was_clamped else ""
    print("\n=== Ora RL GPU Sandbox Ready ===")
    print(f"Sandbox ID : {sb.object_id}")
    print(f"GPU        : {target_gpu} ({cpu} CPU, {memory_gb} GiB RAM, {effective_hours:.2f}h timeout{clamp_str})")
    print(f"Budget cap : reserved max ${plan.max_total_cost_usd:.4f} of ${plan.limit_usd:.2f} limit")
    print(f"Attach cmd : modal shell {sb.object_id}")
    print(f"Kill cmd   : modal sandbox terminate {sb.object_id}")
    if port > 0:
        tunnels = sb.tunnels()
        if port in tunnels:
            print(f"Tunnel URL : {tunnels[port].url}  (forwards container :{port})")
    print(
        "\nInside the shell, you're in /workspace with:\n"
        "  rl-py     -> /workspace/envs/rl/.venv/bin/python\n"
        "  sglang-py -> /workspace/envs/sglang/.venv/bin/python\n"
        "  sim-py    -> /workspace/envs/abc-sim/.venv/bin/python\n"
        "  /vol/models, /vol/sim-assets, /vol/cache, /vol/outputs mounted.\n"
        "Tip: run `modal volume ls ora-outputs` or `modal volume get ora-outputs ...` locally to fetch artifacts."
    )


# ---------------------------------------------------------------------------
# 7. Live Browser Sim Playground with HTTPS Tunnel (`modal.forward`)
# ---------------------------------------------------------------------------
@app.function(
    image=dev_image,
    gpu=DEFAULT_GPU,
    cpu=PLAYGROUND_CPU,
    memory=PLAYGROUND_MEM_MB,
    timeout=clamp_decorator_timeout(
        PLAYGROUND_TIMEOUT_S, gpu=DEFAULT_GPU, cpu=PLAYGROUND_CPU, memory_mb=PLAYGROUND_MEM_MB
    ),
    volumes=VOLUMES,
    secrets=SECRETS,
)
def _serve_playground(
    precision: str = "fp8",
    checkpoint: str = "",
    drafter: str = "auto",
    stations: int = 1,
    task: str = "put_plastic_bottles_in_bin",
    budget_run_id: str | None = None,
    budget_timeout_seconds: int = PLAYGROUND_TIMEOUT_S,
) -> None:
    with container_budget_guard(
        "playground",
        run_id=budget_run_id,
        gpu=DEFAULT_GPU,
        cpu=PLAYGROUND_CPU,
        memory_mb=PLAYGROUND_MEM_MB,
        timeout_seconds=budget_timeout_seconds,
        outputs_vol=outputs_vol,
    ):
        ws = bootstrap_workspace(build_mjshare=True)
        with modal.forward(8770) as tunnel:
            print(f"\n>>> Ora Browser Playground URL: {tunnel.url} <<<\n", flush=True)
            with managed_sglang_and_stations(
                precision=precision,
                checkpoint=checkpoint or None,
                drafter=drafter,
                num_stations=stations,
                max_clients=max(4, stations * 2),
                task=task,
            ) as svc:
                cmd = [
                    f"{OPT_ABC_SIM_VENV}/bin/python",
                    f"{ws}/ora/playground/server.py",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8770",
                    "--model",
                    f"ws://127.0.0.1:{svc['model_port']}",
                ]
                for sp in svc["station_ports"]:
                    cmd.extend(["--station", f"ws://127.0.0.1:{sp}"])
                print("Starting Playground UI server on 0.0.0.0:8770 ...", flush=True)
                subprocess.run(
                    cmd,
                    cwd=ws,
                    env={**os.environ, "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}"},
                    check=True,
                )


@app.local_entrypoint()
def playground(
    precision: str = "fp8",
    checkpoint: str = "",
    drafter: str = "auto",
    stations: int = 1,
    task: str = "put_plastic_bottles_in_bin",
) -> None:
    """Launch the interactive Ora sim playground UI on Modal GPU with an HTTPS tunnel."""
    with local_budget_guard(
        "playground",
        gpu=DEFAULT_GPU,
        cpu=PLAYGROUND_CPU,
        memory_mb=PLAYGROUND_MEM_MB,
        requested_timeout_seconds=PLAYGROUND_TIMEOUT_S,
        volume=outputs_vol,
    ) as plan:
        handle = _serve_playground.spawn(
            precision=precision,
            checkpoint=checkpoint,
            drafter=drafter,
            stations=stations,
            task=task,
            budget_run_id=plan.run_id,
            budget_timeout_seconds=plan.timeout_seconds,
        )
        _await_call_with_budget_cancel(
            handle, timeout_seconds=plan.timeout_seconds, job="playground"
        )


# ---------------------------------------------------------------------------
# 8. On-Policy GRPO + LoRA RL Training (`modal run modal_dev/app.py::train_grpo`)
# ---------------------------------------------------------------------------
@app.function(
    image=dev_image,
    gpu=DEFAULT_GPU,
    cpu=TRAIN_GRPO_CPU,
    memory=TRAIN_GRPO_MEM_MB,
    env={"ORA_GRPO_COMPACT": GRPO_COMPACT},
    timeout=clamp_decorator_timeout(
        TRAIN_GRPO_TIMEOUT_S, gpu=DEFAULT_GPU, cpu=TRAIN_GRPO_CPU, memory_mb=TRAIN_GRPO_MEM_MB
    ),
    volumes=VOLUMES,
    secrets=SECRETS,
)
def _run_train_grpo(
    *,
    run_name: str,
    task: str,
    tasks: str = "",
    seeds: str,
    iters: int,
    group_size: int,
    num_stations: int,
    max_chunks: int,
    training_seconds: int = 0,
    eval_max_chunks: int = 0,
    seed_stride: int = 0,
    lr: float,
    kl_beta: float,
    clip_eps: float,
    ppo_epochs: int,
    window_turns: int,
    reward_mode: str,
    progress_weight: float,
    lora_r: int,
    lora_alpha: int,
    action_temperature: float,
    text_temperature: float,
    route_temperature: float,
    eval_every: int,
    eval_seeds: str,
    resume: bool,
    stop_on_success: bool,
    force_opening_reasoning: bool,
    base_checkpoint: str,
    max_context_tokens: int = 65536,
    mem_fraction: float = 0.78,
    success_hold_chunks: int = 5,
    budget_run_id: str | None = None,
    budget_timeout_seconds: int = TRAIN_GRPO_TIMEOUT_S,
) -> dict:
    with container_budget_guard(
        "train_grpo",
        run_id=budget_run_id,
        gpu=DEFAULT_GPU,
        cpu=TRAIN_GRPO_CPU,
        memory_mb=TRAIN_GRPO_MEM_MB,
        timeout_seconds=budget_timeout_seconds,
        outputs_vol=outputs_vol,
    ):
        ws = bootstrap_workspace(build_mjshare=(tasks or task) not in ("yam_two_bottles", "yam_roll_marker", "yam_uncap_sort", "yam_cube_stack", "yam_sponge"))
        run_dir = Path(OUTPUTS_MOUNT) / "rl" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = run_dir / "metrics.jsonl"

        cmd = [
            f"{OPT_RL_VENV}/bin/python",
            "-m",
            "modal_dev.rl.train",
            "--run-name",
            run_name,
            *(["--tasks", tasks] if tasks and tasks.strip() else ["--task", task]),
            "--seeds",
            seeds,
            "--iters",
            str(iters),
            "--group-size",
            str(group_size),
            "--num-stations",
            str(num_stations),
            "--max-chunks",
            str(max_chunks),
            "--training-seconds",
            str(training_seconds),
            "--eval-max-chunks",
            str(eval_max_chunks),
            "--seed-stride",
            str(seed_stride),
            "--base-checkpoint",
            base_checkpoint,
            "--output-root",
            f"{OUTPUTS_MOUNT}/rl",
            "--sglang-python",
            f"{OPT_SGLANG_VENV}/bin/python",
            "--lr",
            str(lr),
            "--kl-beta",
            str(kl_beta),
            "--clip-eps",
            str(clip_eps),
            "--ppo-epochs",
            str(ppo_epochs),
            "--window-turns",
            str(window_turns),
            "--reward-mode",
            reward_mode,
            "--progress-weight",
            str(progress_weight),
            "--lora-r",
            str(lora_r),
            "--lora-alpha",
            str(lora_alpha),
            "--action-temperature",
            str(action_temperature),
            "--text-temperature",
            str(text_temperature),
            "--route-temperature",
            str(route_temperature),
            "--eval-every",
            str(eval_every),
            "--max-context-tokens",
            str(max_context_tokens),
            "--mem-fraction",
            str(mem_fraction),
            "--success-hold-chunks",
            str(success_hold_chunks),
            "--force-opening-reasoning" if force_opening_reasoning else "--no-force-opening-reasoning",
            "--stop-on-success" if stop_on_success else "--no-stop-on-success",
        ]
        if eval_seeds:
            cmd.extend(["--eval-seeds", eval_seeds])
        if resume:
            cmd.append("--resume")

        run_env = {
            **os.environ,
            "VIRTUAL_ENV": OPT_RL_VENV,
            "PATH": f"{OPT_RL_VENV}/bin:/usr/local/cuda/bin:{os.environ.get('PATH', '')}",
            "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}:{os.environ.get('PYTHONPATH', '')}",
            "SGLANG_PYTHON": f"{OPT_SGLANG_VENV}/bin/python",
            "ABC_SIM_PYTHON": f"{OPT_ABC_SIM_VENV}/bin/python",
        }
        run_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        print(f"[modal {DEFAULT_GPU} | train_grpo] $ {' '.join(cmd)}", flush=True)
        last_size = metrics_file.stat().st_size if metrics_file.is_file() else 0
        proc = subprocess.Popen(cmd, cwd=ws, env=run_env)
        try:
            while proc.poll() is None:
                time.sleep(5.0)
                if metrics_file.is_file():
                    cur_size = metrics_file.stat().st_size
                    if cur_size > last_size:
                        outputs_vol.commit()
                        last_size = cur_size
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            outputs_vol.commit()
            cache_vol.commit()

        if proc.returncode != 0:
            raise RuntimeError(f"train_grpo exited with code {proc.returncode}")

        records = []
        if metrics_file.is_file():
            for line in metrics_file.read_text().splitlines():
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return {
            "run_name": run_name,
            "run_dir": str(run_dir),
            "metrics_jsonl": str(metrics_file),
            "total_logged_iters": len(records),
            "last_iter": records[-1] if records else None,
        }


@app.local_entrypoint()
def train_grpo(
    run_name: str = "abc-grpo-v1",
    task: str = "turn_mug_right_side_up",
    tasks: str = "",
    seeds: str = "0,1",
    iters: int = 10,
    group_size: int = 8,
    num_stations: int = 4,
    max_chunks: int = 250,
    training_seconds: int = 0,
    eval_max_chunks: int = 0,
    seed_stride: int = 0,
    lr: float = 1e-5,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    ppo_epochs: int = 1,
    window_turns: int = 1,
    reward_mode: str = "shaped",
    progress_weight: float = 0.1,
    lora_r: int = 16,
    lora_alpha: int = 32,
    action_temperature: float = 0.6,
    text_temperature: float = 0.2,
    route_temperature: float = 0.6,
    eval_every: int = 0,
    eval_seeds: str = "",
    resume: bool = False,
    stop_on_success: bool = True,
    force_opening_reasoning: bool = True,
    base_checkpoint: str = "/vol/models/policy",
    max_context_tokens: int = 65536,
    mem_fraction: float = 0.78,
    success_hold_chunks: int = 5,
    max_hours: float = 6.0,
) -> None:
    """Run iterative on-policy GRPO + LoRA RL training on Modal H100 under the $50 spend guardrail.

    Examples:
      modal run modal_dev/app.py::train_grpo \\
        --run-name abc-grpo-v1 --task turn_mug_right_side_up --seeds 0,1 --iters 10 --group-size 8
      modal run modal_dev/app.py::train_grpo \\
        --run-name abc-multitask-v1 \\
        --tasks load_plates_into_dish_rack,inhand_transfer_item_to_other_side,hang_mug_on_mug_rack \\
        --seeds 0,1 --eval-every 2 --eval-seeds 2,3 --iters 10 --group-size 8
    """
    requested_timeout_s = max(60, int(max_hours * 3600))
    with local_budget_guard(
        "train_grpo",
        gpu=DEFAULT_GPU,
        cpu=TRAIN_GRPO_CPU,
        memory_mb=TRAIN_GRPO_MEM_MB,
        requested_timeout_seconds=requested_timeout_s,
        volume=outputs_vol,
    ) as plan:
        handle = _run_train_grpo.spawn(
            run_name=run_name,
            task=task,
            tasks=tasks,
            seeds=seeds,
            iters=iters,
            group_size=group_size,
            num_stations=num_stations,
            max_chunks=max_chunks,
            training_seconds=training_seconds,
            eval_max_chunks=eval_max_chunks,
            seed_stride=seed_stride,
            lr=lr,
            kl_beta=kl_beta,
            clip_eps=clip_eps,
            ppo_epochs=ppo_epochs,
            window_turns=window_turns,
            reward_mode=reward_mode,
            progress_weight=progress_weight,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            action_temperature=action_temperature,
            text_temperature=text_temperature,
            route_temperature=route_temperature,
            eval_every=eval_every,
            eval_seeds=eval_seeds,
            resume=resume,
            stop_on_success=stop_on_success,
            force_opening_reasoning=force_opening_reasoning,
            base_checkpoint=base_checkpoint,
            max_context_tokens=max_context_tokens,
            mem_fraction=mem_fraction,
            success_hold_chunks=success_hold_chunks,
            budget_run_id=plan.run_id,
            budget_timeout_seconds=plan.timeout_seconds,
        )
        res = _await_call_with_budget_cancel(
            handle, timeout_seconds=plan.timeout_seconds, job="train_grpo"
        )
    print("\n=== GRPO Training Summary ===")
    print(json.dumps(res, indent=2))

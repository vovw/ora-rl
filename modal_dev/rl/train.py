"""End-to-end iterative on-policy GRPO + LoRA RL orchestrator for Ora-BF16 on 1x H100.

Runs inside `envs/rl/.venv` and alternates clean subprocesses per iteration so
SGLang and PyTorch each own 100% of the 80GB H100 VRAM with zero fragmentation:
  1. Rollout phase (`envs/sglang/.venv -m modal_dev.rl.rollout`):
     Collects G on-policy episodes per seed with captured BF16 visual features &
     exact protocol logprobs, then shuts down SGLang + ABC-Sim stations.
  2. GRPO LoRA update phase (`envs/rl/.venv -m modal_dev.rl.grpo`):
     Computes group-normalized advantages, runs zero-extra-VRAM `disable_adapter()`
     reference logprobs + windowed clipped GRPO + Schulman k3 KL update, saves
     LoRA adapter to `/vol/outputs/rl/<run_name>/iter-XXXX/adapter/`, and merges
     into `/tmp/rl_active_ckpt` (preserving all Ora sidecars) for the next rollout.
  3. Optional periodic SIM-preset evaluation + JSONL (and optional W&B) metric logging.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_sglang_python() -> str:
    env_py = os.environ.get("SGLANG_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    for candidate in (
        Path("/opt/ora-build/envs/sglang/.venv/bin/python"),
        REPO_ROOT / "envs/sglang/.venv/bin/python",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _find_latest_adapter(run_dir: Path) -> tuple[int, Path] | None:
    """Return `(iter_idx, adapter_dir)` for the latest saved iteration in `run_dir`."""
    best: tuple[int, Path] | None = None
    if not run_dir.is_dir():
        return None
    for entry in sorted(run_dir.glob("iter-*")):
        adapter_dir = entry / "adapter"
        if not (adapter_dir / "adapter_config.json").is_file():
            continue
        try:
            idx = int(entry.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if best is None or idx > best[0]:
            best = (idx, adapter_dir)
    return best


def _run_subprocess(cmd: list[str], *, env: dict[str, str], label: str) -> float:
    print(f"[train] ({label}) $ {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    return time.monotonic() - t0


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def resolve_tasks(tasks: str = "", task: str = "") -> list[str]:
    """Parse comma-separated `--tasks` (with `--task` as single-task alias)."""
    raw = tasks.strip() if tasks and tasks.strip() else task.strip()
    parsed = [part.strip() for part in raw.split(",") if part.strip()]
    unique = list(dict.fromkeys(parsed))
    if not unique:
        raise ValueError("At least one ABC-Sim task must be specified via --tasks or --task")
    return unique


def _build_rollout_cmd(
    *,
    sglang_python: str,
    checkpoint: Path,
    tasks: Sequence[str] | str,
    seeds: str,
    group_size: int,
    num_stations: int,
    max_chunks: int,
    out_dir: Path,
    action_temperature: float,
    action_top_k: int,
    text_temperature: float,
    text_top_k: int,
    route_temperature: float,
    route_top_k: int,
    max_context_tokens: int,
    max_text_tokens: int,
    mem_fraction: float,
    force_opening_reasoning: bool,
    stop_on_success: bool,
    seed_offset: int,
    success_hold_chunks: int | None = None,
) -> list[str]:
    task_list = resolve_tasks(tasks) if isinstance(tasks, str) else list(dict.fromkeys(t.strip() for t in tasks if t.strip()))
    if not task_list:
        raise ValueError("tasks must contain at least one task name")
    task_flag = ["--tasks", ",".join(task_list)] if len(task_list) > 1 else ["--task", task_list[0]]
    cmd = [
        sglang_python,
        "-m",
        "modal_dev.rl.rollout",
        "--checkpoint",
        str(checkpoint),
        *task_flag,
        "--seeds",
        seeds,
        "--group-size",
        str(group_size),
        "--num-stations",
        str(num_stations),
        "--max-chunks",
        str(max_chunks),
        "--out-dir",
        str(out_dir),
        "--action-temperature",
        str(action_temperature),
        "--action-top-k",
        str(action_top_k),
        "--text-temperature",
        str(text_temperature),
        "--text-top-k",
        str(text_top_k),
        "--route-temperature",
        str(route_temperature),
        "--route-top-k",
        str(route_top_k),
        "--max-context-tokens",
        str(max_context_tokens),
        "--max-text-tokens",
        str(max_text_tokens),
        "--mem-fraction",
        str(mem_fraction),
        "--seed-offset",
        str(seed_offset),
    ]
    if success_hold_chunks is not None:
        cmd.extend(["--success-hold-chunks", str(success_hold_chunks)])
    cmd.append("--force-opening-reasoning" if force_opening_reasoning else "--no-force-opening-reasoning")
    cmd.append("--stop-on-success" if stop_on_success else "--no-stop-on-success")
    return cmd


def _build_eval_rollout_cmd(
    args: argparse.Namespace,
    *,
    sglang_python: str,
    checkpoint: Path,
    tasks: Sequence[str],
    eval_seeds: str,
    eval_dir: Path,
    iteration: int,
) -> list[str]:
    """Build periodic evaluation rollout command matching official `ora/playground/presets.py` SIM decode."""
    return _build_rollout_cmd(
        sglang_python=sglang_python,
        checkpoint=checkpoint,
        tasks=tasks,
        seeds=eval_seeds,
        group_size=1,
        num_stations=args.num_stations,
        max_chunks=getattr(args, "eval_max_chunks", 0) or args.max_chunks,
        out_dir=eval_dir,
        action_temperature=args.eval_action_temperature,
        action_top_k=args.eval_action_top_k,
        text_temperature=args.eval_text_temperature,
        text_top_k=args.eval_text_top_k,
        route_temperature=args.eval_route_temperature,
        route_top_k=args.eval_route_top_k,
        max_context_tokens=args.max_context_tokens,
        max_text_tokens=args.max_text_tokens,
        mem_fraction=args.mem_fraction,
        force_opening_reasoning=args.force_opening_reasoning,
        stop_on_success=False,
        seed_offset=900_000_000 + iteration * 10_000_000,
    )


def _merge_adapter_subprocess(
    *,
    rl_python: str,
    base_checkpoint: Path,
    adapter_dir: Path,
    merge_out_dir: Path,
    env: dict[str, str],
) -> None:
    """Merge an existing saved LoRA adapter into BF16 checkpoint for `--resume`."""
    cmd = [
        rl_python,
        "-m",
        "modal_dev.rl.grpo",
        "--merge-only",
        "--base-checkpoint",
        str(base_checkpoint),
        "--adapter-in",
        str(adapter_dir),
        "--merge-out-dir",
        str(merge_out_dir),
    ]
    _run_subprocess(cmd, env=env, label="resume-merge")


def _commit_modal_outputs_best_effort() -> None:
    if os.environ.get("ORA_MODAL_COMMIT_PER_ITER", "0") != "1":
        return
    try:
        from modal_dev.config import outputs_vol

        outputs_vol.commit()
        print("[train] Committed ora-outputs volume.", flush=True)
    except Exception as exc:
        print(f"[train] Note: volume commit skipped ({exc})", flush=True)


def run_training_loop(
    args: argparse.Namespace,
    *,
    on_iter_complete: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute the full iterative GRPO + LoRA RL loop."""
    run_dir = Path(args.output_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    active_ckpt_dir = Path(args.active_ckpt_dir)
    tmp_root = Path(args.tmp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)

    base_checkpoint = Path(args.base_checkpoint)
    if not (base_checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Base BF16 checkpoint not found at {base_checkpoint}")

    task_list = resolve_tasks(getattr(args, "tasks", ""), getattr(args, "task", ""))
    sglang_python = args.sglang_python or _default_sglang_python()
    rl_python = sys.executable

    child_env = {
        **os.environ,
        "PYTHONPATH": f"{REPO_ROOT}:{os.environ.get('PYTHONPATH', '')}",
    }
    child_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # Optional W&B logging when WANDB_API_KEY is present.
    wandb_run = None
    if not args.no_wandb and os.environ.get("WANDB_API_KEY", "").strip():
        try:
            import wandb  # type: ignore[import-not-found]

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.run_name,
                config=vars(args),
                resume="allow" if args.resume else None,
            )
            print(f"[train] W&B logging enabled: project={args.wandb_project} run={args.run_name}", flush=True)
        except Exception as exc:
            print(f"[train] WARNING: W&B init failed ({exc}); continuing with JSONL only.", flush=True)

    start_iter = 0
    latest_adapter_dir: Path | None = None
    active_ckpt: Path = base_checkpoint

    if args.resume:
        found = _find_latest_adapter(run_dir)
        if task_list in (["yam_two_bottles"], ["yam_roll_marker"], ["yam_uncap_sort"], ["yam_cube_stack"], ["yam_sponge"]) and (found is None or not (found[1] / "optimizer.pt").is_file()):
            raise RuntimeError("Cannot resume YAM without a saved adapter and AdamW state")
        if found is not None:
            last_idx, latest_adapter_dir = found
            start_iter = last_idx + 1
            print(
                f"[train] Resuming run {args.run_name!r} from iter {start_iter} "
                f"(adapter: {latest_adapter_dir})",
                flush=True,
            )
            _merge_adapter_subprocess(
                rl_python=rl_python,
                base_checkpoint=base_checkpoint,
                adapter_dir=latest_adapter_dir,
                merge_out_dir=active_ckpt_dir,
                env=child_env,
            )
            active_ckpt = active_ckpt_dir

    history: list[dict[str, Any]] = []
    training_elapsed = 0.0
    longest_iteration = 0.0
    loop_start = time.monotonic()
    longest_eval = 0.0
    try:
        for it in range(start_iter, int(args.iters)):
            iter_t0 = time.monotonic()
            iter_tag = f"iter-{it:04d}"
            iter_dir = run_dir / iter_tag
            iter_dir.mkdir(parents=True, exist_ok=True)
            if task_list in (["yam_two_bottles"], ["yam_roll_marker"], ["yam_uncap_sort"], ["yam_cube_stack"], ["yam_sponge"]):
                child_env["ORA_BOTTLE_TRACES"] = str(iter_dir / "traces")
            rollout_dir = tmp_root / f"{args.run_name}_{iter_tag}_rollouts"
            if rollout_dir.exists():
                shutil.rmtree(rollout_dir)
            rollout_dir.mkdir(parents=True, exist_ok=True)

            print(
                f"\n==================== {args.run_name} | {iter_tag} / {args.iters} ====================",
                flush=True,
            )

            # 1. On-policy SGLang + ABC-Sim rollout collection (subprocess releases 100% VRAM on exit).
            train_seeds = args.seeds
            if getattr(args, "seed_pool", ""):
                pool = [int(v) for v in args.seed_pool.split(",")]
                width = len(args.seeds.split(","))
                if len(set(pool)) != len(pool) or len(pool) < width:
                    raise ValueError("Seed pool needs at least one batch of distinct seeds")
                train_seeds = ",".join(str(pool[(it * width + j) % len(pool)]) for j in range(width))
            elif args.seed_stride:
                train_seeds = ",".join(str(int(seed) + it * args.seed_stride)
                                       for seed in args.seeds.split(","))
            rollout_cmd = _build_rollout_cmd(
                sglang_python=sglang_python,
                checkpoint=active_ckpt,
                tasks=task_list,
                seeds=train_seeds,
                group_size=args.group_size,
                num_stations=args.num_stations,
                max_chunks=args.max_chunks,
                out_dir=rollout_dir,
                action_temperature=args.action_temperature,
                action_top_k=args.action_top_k,
                text_temperature=args.text_temperature,
                text_top_k=args.text_top_k,
                route_temperature=args.route_temperature,
                route_top_k=args.route_top_k,
                max_context_tokens=args.max_context_tokens,
                max_text_tokens=args.max_text_tokens,
                mem_fraction=args.mem_fraction,
                force_opening_reasoning=args.force_opening_reasoning,
                stop_on_success=args.stop_on_success,
                seed_offset=it * 10_000_000,
                success_hold_chunks=args.success_hold_chunks,
            )
            rollout_wall_s = _run_subprocess(rollout_cmd, env=child_env, label=f"{iter_tag}:rollout")

            batch_summary_src = rollout_dir / "batch_summary.json"
            rollout_summary: dict[str, Any] = {}
            if batch_summary_src.is_file():
                shutil.copy2(batch_summary_src, iter_dir / "rollout_summary.json")
                rollout_summary = json.loads(batch_summary_src.read_text())
                compact_rollout = {
                    k: rollout_summary[k]
                    for k in ("num_episodes", "num_success", "success_rate", "mean_reward", "mean_chunks", "wall_seconds", "per_task")
                    if k in rollout_summary
                }
                print(
                    f"[train] {iter_tag} rollout summary: {json.dumps(compact_rollout, sort_keys=True)}",
                    flush=True,
                )

            # 2. PyTorch GRPO + LoRA update + BF16 merge (subprocess releases 100% VRAM on exit).
            save_adapter_dir = iter_dir / "adapter"
            grpo_metrics_path = iter_dir / "grpo_metrics.json"
            grpo_cmd = [
                rl_python,
                "-m",
                "modal_dev.rl.grpo",
                "--base-checkpoint",
                str(base_checkpoint),
                "--rollout-dir",
                str(rollout_dir),
                "--save-adapter-dir",
                str(save_adapter_dir),
                "--merge-out-dir",
                str(active_ckpt_dir),
                "--metrics-out",
                str(grpo_metrics_path),
                "--lr",
                str(args.lr),
                "--weight-decay",
                str(args.weight_decay),
                "--max-grad-norm",
                str(args.max_grad_norm),
                "--clip-eps",
                str(args.clip_eps),
                "--kl-beta",
                str(args.kl_beta),
                "--ppo-epochs",
                str(args.ppo_epochs),
                "--window-turns",
                str(args.window_turns),
                "--reward-mode",
                str(args.reward_mode),
                "--progress-weight",
                str(args.progress_weight),
                "--lora-r",
                str(args.lora_r),
                "--lora-alpha",
                str(args.lora_alpha),
                "--lora-dropout",
                str(args.lora_dropout),
            ]
            if latest_adapter_dir is not None:
                grpo_cmd.extend(["--adapter-in", str(latest_adapter_dir)])
                opt_path = latest_adapter_dir / "optimizer.pt"
                if opt_path.is_file():
                    grpo_cmd.extend(["--optimizer-in", str(opt_path)])

            grpo_wall_s = _run_subprocess(grpo_cmd, env=child_env, label=f"{iter_tag}:grpo")
            grpo_metrics = json.loads(grpo_metrics_path.read_text()) if grpo_metrics_path.is_file() else {}

            latest_adapter_dir = save_adapter_dir
            if not grpo_metrics.get("skipped_update", False) and (active_ckpt_dir / "config.json").is_file():
                active_ckpt = active_ckpt_dir

            # Clean up bulky visual-feature rollout batch from /tmp unless requested to keep.
            if not args.keep_rollouts and rollout_dir.exists():
                shutil.rmtree(rollout_dir, ignore_errors=True)

            # Budget training separately from held-out evaluation. Avoid starting a
            # further rollout when the longest completed iteration would not fit.
            duration = time.monotonic() - iter_t0
            training_elapsed += duration
            longest_iteration = max(longest_iteration, duration)
            last_by_time = bool(args.training_seconds and
                                training_elapsed + longest_iteration * 1.05 >= args.training_seconds)
            if task_list in (["yam_two_bottles"], ["yam_roll_marker"], ["yam_uncap_sort"], ["yam_cube_stack"], ["yam_sponge"]) and args.training_seconds:
                # The YAM run uses a single wall budget for training, exports and evaluation.
                # Reserve one final evaluation, and another if this iteration is due for one.
                reserve = max(300., longest_eval * 1.15) if args.eval_every > 0 else 0.
                due = args.eval_every > 0 and (it + 1) % args.eval_every == 0
                remaining = args.training_seconds - (time.monotonic() - loop_start)
                last_by_time = remaining < longest_iteration * 1.08 + reserve * (1 + int(due))
                print(f"[train] YAM remaining {remaining:.0f}s, longest iteration {longest_iteration:.0f}s, "
                      f"eval reserve {reserve:.0f}s, final={last_by_time}", flush=True)
            # 3. Optional periodic SIM-preset evaluation on active_ckpt.
            eval_summary: dict[str, Any] | None = None
            if args.eval_every > 0 and ((it + 1) % args.eval_every == 0 or (it + 1) == int(args.iters) or last_by_time):
                eval_dir = tmp_root / f"{args.run_name}_{iter_tag}_eval"
                if eval_dir.exists():
                    shutil.rmtree(eval_dir)
                eval_dir.mkdir(parents=True, exist_ok=True)
                eval_seeds = args.eval_seeds or args.seeds
                eval_cmd = _build_eval_rollout_cmd(
                    args,
                    sglang_python=sglang_python,
                    checkpoint=active_ckpt,
                    tasks=task_list,
                    eval_seeds=eval_seeds,
                    eval_dir=eval_dir,
                    iteration=it,
                )
                eval_wall_s = _run_subprocess(eval_cmd, env=child_env, label=f"{iter_tag}:eval")
                longest_eval = max(longest_eval, eval_wall_s)
                eval_src = eval_dir / "batch_summary.json"
                if eval_src.is_file():
                    eval_summary = json.loads(eval_src.read_text())
                    eval_summary["eval_wall_s"] = round(eval_wall_s, 2)
                    (iter_dir / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2) + "\n")
                shutil.rmtree(eval_dir, ignore_errors=True)

            iter_wall_s = round(time.monotonic() - iter_t0, 2)
            per_task = grpo_metrics.get("per_task") or rollout_summary.get("per_task") or {}
            record: dict[str, Any] = {
                "iter": it,
                "training_seconds": round(training_elapsed, 2),
                "task": task_list[0] if len(task_list) == 1 else ",".join(task_list),
                "tasks": list(task_list),
                "seeds": train_seeds,
                "max_context_tokens": args.max_context_tokens,
                "peak_context_tokens": rollout_summary.get("peak_context_tokens"),
                "reference_s": round(sum(t["seconds"] for t in grpo_metrics.get("episode_timings", [])
                                         if t["phase"] == "reference"), 3),
                "backward_s": round(sum(t["seconds"] for t in grpo_metrics.get("episode_timings", [])
                                        if t["phase"].startswith("backward")), 3),
                "mean_reward": grpo_metrics.get("mean_reward", 0.0),
                "success_rate": grpo_metrics.get("success_rate", 0.0),
                "mean_chunks": grpo_metrics.get("mean_chunks", 0.0),
                "per_task": per_task,
                "policy_loss": grpo_metrics.get("policy_loss", 0.0),
                "kl": grpo_metrics.get("kl", 0.0),
                "approx_kl": grpo_metrics.get("approx_kl", 0.0),
                "clip_frac": grpo_metrics.get("clip_frac", 0.0),
                "ratio_mean": grpo_metrics.get("ratio_mean", 1.0),
                "mean_abs_logprob_diff": grpo_metrics.get("mean_abs_logprob_diff", 0.0),
                "grad_norm": grpo_metrics.get("grad_norm", 0.0),
                "optimizer_steps": grpo_metrics.get("optimizer_steps", 0),
                "changed_tensors": grpo_metrics.get("changed_tensors", 0),
                "zero_var_groups": grpo_metrics.get("zero_var_groups", 0),
                "active_groups": grpo_metrics.get("active_groups", 0),
                "active_episodes": grpo_metrics.get("active_episodes", 0),
                "active_tokens": grpo_metrics.get("active_tokens", 0),
                "skipped_update": grpo_metrics.get("skipped_update", False),
                "peak_vram_gb": grpo_metrics.get("peak_vram_gb", 0.0),
                "rollout_wall_s": round(rollout_wall_s, 2),
                "grpo_wall_s": round(grpo_wall_s, 2),
                "wall_s": iter_wall_s,
                "adapter_dir": str(save_adapter_dir),
            }
            if eval_summary is not None:
                record["eval_success_rate"] = eval_summary.get("success_rate")
                record["eval_mean_reward"] = eval_summary.get("mean_reward")
                if eval_summary.get("per_task") is not None:
                    record["eval_per_task"] = eval_summary["per_task"]

            _append_jsonl(metrics_path, record)
            history.append(record)
            print(f"[train] {iter_tag} summary: {json.dumps(record)}", flush=True)

            if wandb_run is not None:
                try:
                    wb_payload = {k: v for k, v in record.items() if isinstance(v, (int, float, bool))}
                    for tname, tstats in (per_task or {}).items():
                        if isinstance(tstats, dict):
                            if "success_rate" in tstats:
                                wb_payload[f"task/{tname}/success_rate"] = tstats["success_rate"]
                            if "mean_reward" in tstats:
                                wb_payload[f"task/{tname}/mean_reward"] = tstats["mean_reward"]
                    if eval_summary and isinstance(eval_summary.get("per_task"), dict):
                        for tname, tstats in eval_summary["per_task"].items():
                            if isinstance(tstats, dict) and "success_rate" in tstats:
                                wb_payload[f"eval/task/{tname}/success_rate"] = tstats["success_rate"]
                    wandb_run.log(wb_payload, step=it)
                except Exception:
                    pass

            if on_iter_complete is not None:
                on_iter_complete(it, record)
            else:
                _commit_modal_outputs_best_effort()
            if last_by_time:
                print("[train] Insufficient time for another complete iteration.", flush=True)
                break
    finally:
        if wandb_run is not None:
            try:
                wandb_run.finish()
            except Exception:
                pass

    return {
        "run_name": args.run_name,
        "run_dir": str(run_dir),
        "metrics_jsonl": str(metrics_path),
        "latest_adapter_dir": str(latest_adapter_dir) if latest_adapter_dir else None,
        "active_checkpoint": str(active_ckpt),
        "iterations_completed": len(history),
        "last_iter": history[-1] if history else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Iterative on-policy GRPO + LoRA training for Ora-BF16.")
    parser.add_argument("--run-name", type=str, required=True, help="Run name under /vol/outputs/rl/<run-name>.")
    parser.add_argument("--tasks", type=str, default="", help="Comma-separated ABC-Sim tasks for multi-task GRPO.")
    parser.add_argument("--task", type=str, default="turn_mug_right_side_up", help="Single ABC-Sim task alias.")
    parser.add_argument("--seeds", type=str, default="0,1", help="Comma-separated training seeds (e.g. '0,1' or '0-3').")
    parser.add_argument("--seed-pool", default="", help="Cycle over this ordered seed list using the batch width of --seeds.")
    parser.add_argument("--seed-stride", type=int, default=0,
                        help="Offset comma-separated train seeds by this amount each iteration.")
    parser.add_argument("--eval-max-chunks", type=int, default=0,
                        help="Optional independent held-out episode horizon.")
    parser.add_argument("--training-seconds", type=int, default=0,
                        help="Target wall time for complete training iterations, excluding evaluation.")
    parser.add_argument("--iters", type=int, default=10, help="Total GRPO iterations.")
    parser.add_argument("--group-size", type=int, default=8, help="Rollouts per seed (GRPO group size G).")
    parser.add_argument("--num-stations", type=int, default=4, help="Concurrent ABC-Sim station workers.")
    parser.add_argument("--max-chunks", type=int, default=250, help="Max action chunks per episode.")
    parser.add_argument("--base-checkpoint", type=Path, default=Path("/vol/models/policy"))
    parser.add_argument("--output-root", type=Path, default=Path("/vol/outputs/rl"))
    parser.add_argument("--active-ckpt-dir", type=Path, default=Path("/tmp/rl_active_ckpt"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/ora_rl_batches"))
    parser.add_argument("--sglang-python", type=str, default="", help="Path to SGLang venv python.")
    # Rollout sampling hyperparameters
    parser.add_argument("--action-temperature", type=float, default=0.6)
    parser.add_argument("--action-top-k", type=int, default=-1)
    parser.add_argument("--text-temperature", type=float, default=0.2)
    parser.add_argument("--text-top-k", type=int, default=-1)
    parser.add_argument("--route-temperature", type=float, default=0.6)
    parser.add_argument("--route-top-k", type=int, default=-1)
    parser.add_argument("--max-context-tokens", type=int, default=65536)
    parser.add_argument("--max-text-tokens", type=int, default=512)
    parser.add_argument("--mem-fraction", type=float, default=0.78)
    parser.add_argument(
        "--force-opening-reasoning",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--stop-on-success", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--success-hold-chunks",
        type=int,
        default=5,
        help="Consecutive success=True chunks required before --stop-on-success triggers.",
    )
    # Periodic eval decode defaults (matching official ora/playground/presets.py SIM)
    parser.add_argument("--eval-action-temperature", type=float, default=0.05)
    parser.add_argument("--eval-action-top-k", type=int, default=25)
    parser.add_argument("--eval-text-temperature", type=float, default=0.0)
    parser.add_argument("--eval-text-top-k", type=int, default=10)
    parser.add_argument("--eval-route-temperature", type=float, default=0.0)
    parser.add_argument("--eval-route-top-k", type=int, default=-1)
    # GRPO + LoRA hyperparameters
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--window-turns", type=int, default=1)
    parser.add_argument("--reward-mode", choices=("shaped", "binary", "raw"), default="shaped")
    parser.add_argument("--progress-weight", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    # Eval, resume, logging
    parser.add_argument("--eval-every", type=int, default=0, help="Run SIM-preset eval every N iters (0 disables).")
    parser.add_argument("--eval-seeds", type=str, default="", help="Comma-separated eval seeds (defaults to --seeds).")
    parser.add_argument("--resume", action="store_true", help="Resume from latest saved adapter in run dir.")
    parser.add_argument("--keep-rollouts", action="store_true", help="Keep per-iter .pt rollout batches in tmp-dir.")
    parser.add_argument("--wandb-project", type=str, default="ora-rl-grpo")
    parser.add_argument("--no-wandb", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_training_loop(args)
    print("\n=== GRPO Training Complete ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

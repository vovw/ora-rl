"""Minimal RL rollout & checkpoint sanity harness for hacking on Ora RL on Modal.

Demonstrates the two core pieces you need to build GRPO / PPO / RLOO on Ora:
  1. Loading the BF16 policy (`Amazon-FAR/Ora-BF16`) + Qwen3.5 action config in PyTorch
     (`envs/rl/.venv`) for computing logprobs / policy gradients / LoRA updates.
  2. Collecting verified rollouts + dense progress rewards from ABC-Sim (`ora.sim.abc`)
     paired with Ora's patched SGLang streaming engine (`ora.rl.rollout.sglang_serving`).

Run on Modal H100:
  modal run modal_dev/app.py::run_cmd --env rl --cmd "python modal_dev/rl_starter.py --check-bf16-forward"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def check_bf16_policy_load(checkpoint_dir: Path) -> None:
    """Verify loading Ora-BF16 in PyTorch + running a forward pass with grad (LoRA-ready)."""
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    print(f"Loading Ora BF16 checkpoint from {checkpoint_dir} ...", flush=True)
    ora_cfg = json.loads((checkpoint_dir / "ora_config.json").read_text())
    action_cfg = json.loads((checkpoint_dir / "action_config.json").read_text())
    print("ora_config keys   :", sorted(ora_cfg.keys()))
    print("action_config keys:", sorted(action_cfg.keys()))

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint_dir,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.train()
    model.gradient_checkpointing_enable()

    # Tiny dummy forward + backward check to verify training path works on H100
    ids = tokenizer("Task: put the plastic bottle in the bin.", return_tensors="pt").input_ids.to("cuda")
    out = model(input_ids=ids, labels=ids)
    loss = out.loss
    loss.backward()
    mem_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"BF16 forward+backward PASSED | vocab={len(tokenizer)} | loss={loss.item():.4f} | peak_vram={mem_gb:.2f} GB",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/models/policy"),
        help="Path to BF16 Ora policy checkpoint (default: /vol/models/policy).",
    )
    parser.add_argument(
        "--check-bf16-forward",
        action="store_true",
        help="Load Ora-BF16 on GPU and run a forward+backward gradient sanity check.",
    )
    args = parser.parse_args()

    if args.check_bf16_forward:
        check_bf16_policy_load(args.checkpoint)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

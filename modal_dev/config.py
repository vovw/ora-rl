"""Shared configuration, persistent volumes, and GPU selection for Modal dev."""

from __future__ import annotations

import os
from pathlib import Path

import modal

from modal_dev.budget import (
    BUDGET_ENV_VAR,
    BUDGET_LEDGER_ENV_VAR,
    BUDGET_VOLUME_LEDGER_PATH,
    BUDGET_VOLUME_REL_PATH,
    DEFAULT_BUDGET_USD,
    LOCAL_BUDGET_LEDGER_FILENAME,
    LOCAL_BUDGET_LEDGER_PATH,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

APP_NAME = os.environ.get("ORA_MODAL_APP", "ora-rl-dev")

# Default to Hopper H100 (80GB). Override anytime, e.g.:
#   ORA_MODAL_GPU=H200 modal run ...
#   ORA_MODAL_GPU=H100:2 modal run ...
#   ORA_MODAL_GPU=B200 modal run ...
DEFAULT_GPU = os.environ.get("ORA_MODAL_GPU", "H100")

# Pinned simulation submodule matching ora/playground/suites/abc_crank.json and .gitmodules.
ABC_RIGOR_REPO = "https://github.com/Tonghe-Zhang/abc-rigor.git"
ABC_RIGOR_COMMIT = "254140d84269579b9fda112be17b36b846449931"

# Container paths
WORKSPACE_DIR = "/workspace"
OPT_BUILD_DIR = "/opt/ora-build"
OPT_ABC_RIGOR_DIR = f"{OPT_BUILD_DIR}/ora/external/abc-rigor"
OPT_SGLANG_VENV = f"{OPT_BUILD_DIR}/envs/sglang/.venv"
OPT_ABC_SIM_VENV = f"{OPT_BUILD_DIR}/envs/abc-sim/.venv"
OPT_RL_VENV = f"{OPT_BUILD_DIR}/envs/rl/.venv"

# Persistent volume mount points
MODELS_MOUNT = "/vol/models"
SIM_ASSETS_MOUNT = "/vol/sim-assets"
CACHE_MOUNT = "/vol/cache"
OUTPUTS_MOUNT = "/vol/outputs"

# Spend-limit guardrail constants (re-exported from modal_dev.budget)
__all__ = [
    "APP_NAME",
    "DEFAULT_GPU",
    "ABC_RIGOR_REPO",
    "ABC_RIGOR_COMMIT",
    "REPO_ROOT",
    "WORKSPACE_DIR",
    "OPT_BUILD_DIR",
    "OPT_ABC_RIGOR_DIR",
    "OPT_SGLANG_VENV",
    "OPT_ABC_SIM_VENV",
    "OPT_RL_VENV",
    "MODELS_MOUNT",
    "SIM_ASSETS_MOUNT",
    "CACHE_MOUNT",
    "OUTPUTS_MOUNT",
    "DEFAULT_BUDGET_USD",
    "BUDGET_ENV_VAR",
    "BUDGET_LEDGER_ENV_VAR",
    "BUDGET_VOLUME_REL_PATH",
    "BUDGET_VOLUME_LEDGER_PATH",
    "LOCAL_BUDGET_LEDGER_FILENAME",
    "LOCAL_BUDGET_LEDGER_PATH",
    "models_vol",
    "sim_assets_vol",
    "cache_vol",
    "outputs_vol",
    "VOLUMES",
    "configured_secrets",
    "LOCAL_DIR_IGNORE",
]

# Persistent Modal Volumes (created on first use)
models_vol = modal.Volume.from_name(
    os.environ.get("ORA_MODAL_MODELS_VOL", "ora-models"),
    create_if_missing=True,
)
sim_assets_vol = modal.Volume.from_name(
    os.environ.get("ORA_MODAL_SIM_ASSETS_VOL", "ora-sim-assets"),
    create_if_missing=True,
)
cache_vol = modal.Volume.from_name(
    os.environ.get("ORA_MODAL_CACHE_VOL", "ora-cache"),
    create_if_missing=True,
)
outputs_vol = modal.Volume.from_name(
    os.environ.get("ORA_MODAL_OUTPUTS_VOL", "ora-outputs"),
    create_if_missing=True,
)

VOLUMES: dict[str, modal.Volume] = {
    MODELS_MOUNT: models_vol,
    SIM_ASSETS_MOUNT: sim_assets_vol,
    CACHE_MOUNT: cache_vol,
    OUTPUTS_MOUNT: outputs_vol,
}


def configured_secrets() -> list[modal.Secret]:
    """Optionally attach Modal Secrets named via ORA_MODAL_SECRETS (comma-separated).

    Example:
        ORA_MODAL_SECRETS=huggingface-secret,wandb-secret modal run ...
    """
    raw = os.environ.get("ORA_MODAL_SECRETS", "").strip()
    if not raw:
        return []
    return [modal.Secret.from_name(name.strip()) for name in raw.split(",") if name.strip()]


# Files excluded when syncing the local repo into /workspace at container start.
LOCAL_DIR_IGNORE: list[str] = [
    "playground.env",  # Local station USB assignments and machine-specific settings.
    ".real2sim.local",  # Local SSH target and camera serials.
    ".git",
    ".git/**",
    ".cache",
    ".cache/**",
    ".venv",
    ".venv/**",
    ".uv-python",
    ".uv-python/**",
    "logs",
    "logs/**",
    "outputs",
    "outputs/**",
    "envs/**/.venv",
    "envs/**/.venv/**",
    "ora/external/abc-rigor",
    "ora/external/abc-rigor/**",
    "**/__pycache__",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/*.pyo",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "*.egg-info",
    ".DS_Store",
    ".modal_spend_ledger.json",
    ".modal_spend_ledger.json.lock",
    ".modal_spend_ledger.json.tmp*",
]

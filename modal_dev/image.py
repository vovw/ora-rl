"""Modal container images for Ora RL development, SGLang serving, and ABC MuJoCo sim."""

from __future__ import annotations

import modal

from modal_dev.config import (
    ABC_RIGOR_COMMIT,
    ABC_RIGOR_REPO,
    CACHE_MOUNT,
    LOCAL_DIR_IGNORE,
    MODELS_MOUNT,
    OPT_ABC_RIGOR_DIR,
    OPT_ABC_SIM_VENV,
    OPT_BUILD_DIR,
    OPT_RL_VENV,
    OPT_SGLANG_VENV,
    OUTPUTS_MOUNT,
    REPO_ROOT,
    SIM_ASSETS_MOUNT,
    WORKSPACE_DIR,
)

CUDA_BASE_IMAGE = "nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04"
UV_VERSION = "0.13.12"

# Common container environment variables baked into the image.
# Note: /vol/cache/* cache-dir vars (UV_CACHE_DIR, HF_HOME, TRITON_CACHE_DIR, etc.)
# are exported at runtime by bootstrap_workspace() and /etc/profile.d/ora-modal.sh
# rather than image ENV, so Modal's builder/container init never creates files under
# /vol/cache before the ora-cache Volume is mounted.
CONTAINER_ENV: dict[str, str] = {
    "CUDA_HOME": "/usr/local/cuda",
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
    "TMPDIR": "/tmp",
    "MODELS_DIR": MODELS_MOUNT,
    "ABC_MJB_CACHE": "/tmp/abc-mjb",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONPATH": WORKSPACE_DIR,
    "ONE_MODEL_ROOT": WORKSPACE_DIR,
    "SGLANG_PYTHON": f"{OPT_SGLANG_VENV}/bin/python",
    "ABC_SIM_PYTHON": f"{OPT_ABC_SIM_VENV}/bin/python",
    "ORA_RL_PYTHON": f"{OPT_RL_VENV}/bin/python",
}

_SHELL_PROFILE = f"""# Ora Modal RL dev helpers
export PATH="/root/.local/bin:/usr/local/cuda/bin:{OPT_RL_VENV}/bin:$PATH"
export PYTHONPATH="{WORKSPACE_DIR}:{OPT_ABC_RIGOR_DIR}:${{PYTHONPATH:-}}"
export HF_HOME="{CACHE_MOUNT}/hf"
export HUGGINGFACE_HUB_CACHE="{CACHE_MOUNT}/hf/hub"
export UV_CACHE_DIR="{CACHE_MOUNT}/uv"
export TRITON_CACHE_DIR="{CACHE_MOUNT}/triton"
export TORCHINDUCTOR_CACHE_DIR="{CACHE_MOUNT}/torchinductor"
export FLASHINFER_WORKSPACE_BASE="{CACHE_MOUNT}/flashinfer"
export ABC_SIM_CACHE_DIR="{CACHE_MOUNT}/abc_sim"
alias sglang-py="{OPT_SGLANG_VENV}/bin/python"
alias sim-py="{OPT_ABC_SIM_VENV}/bin/python"
alias rl-py="{OPT_RL_VENV}/bin/python"
if [ -d "{WORKSPACE_DIR}" ]; then
  cd "{WORKSPACE_DIR}"
  if [ -f "{WORKSPACE_DIR}/modal_dev/runtime.py" ]; then
    "{OPT_RL_VENV}/bin/python" -c "from modal_dev.runtime import bootstrap_workspace; bootstrap_workspace()" 2>/dev/null || true
  fi
fi
"""


def build_base_image() -> modal.Image:
    """Build the cached CUDA 13.0 + SGLang (patched) + ABC-Sim + RL trainer image.

    All heavy dependencies are installed into /opt/ora-build from pinned lockfiles so
    local edits to Python code in ora/, serving/, or modal_dev/ never invalidate the
    image cache.
    """
    image = (
        modal.Image.from_registry(CUDA_BASE_IMAGE, add_python="3.12")
        .entrypoint([])
        .run_commands(
            "apt-get update -o Acquire::Retries=3 && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "
            "-o Acquire::Retries=3 "
            "gcc g++ git tmux ffmpeg curl ca-certificates "
            "libegl1 libegl-mesa0 libgl1 libgles2 libopengl0 libglib2.0-0 "
            "libvulkan1 libglvnd0 mesa-utils "
            "htop vim-tiny ripgrep jq procps iproute2 ninja-build && "
            "rm -rf /var/lib/apt/lists/*",
        )
        .env({"CUDA_HOME": "/usr/local/cuda", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
        .run_commands(
            f"command -v uv >/dev/null 2>&1 || ("
            f"curl -fsSL https://astral.sh/uv/{UV_VERSION}/install.sh | sh && "
            "ln -sf /root/.local/bin/uv /usr/local/bin/uv && "
            "ln -sf /root/.local/bin/uvx /usr/local/bin/uvx)",
            # Ensure NVIDIA EGL ICD vendor config is visible to MuJoCo/libglvnd.
            "mkdir -p /usr/share/glvnd/egl_vendor.d",
            'printf \'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\\n\' '
            "> /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
            # Clone pinned abc-rigor submodule checkout into /opt/ora-build.
            f"mkdir -p {OPT_BUILD_DIR}/ora/external",
            f"git clone --filter=blob:none --no-checkout {ABC_RIGOR_REPO} {OPT_ABC_RIGOR_DIR}",
            f"git -C {OPT_ABC_RIGOR_DIR} checkout {ABC_RIGOR_COMMIT}",
        )
        # Stage only lockfiles, patch manifests, and local wheel dependencies (copy=True for caching).
        .add_local_file(
            REPO_ROOT / "envs/sglang/pyproject.toml",
            f"{OPT_BUILD_DIR}/envs/sglang/pyproject.toml",
            copy=True,
        )
        .add_local_file(
            REPO_ROOT / "envs/sglang/uv.lock",
            f"{OPT_BUILD_DIR}/envs/sglang/uv.lock",
            copy=True,
        )
        .add_local_file(
            REPO_ROOT / "envs/sglang/apply_patch.py",
            f"{OPT_BUILD_DIR}/envs/sglang/apply_patch.py",
            copy=True,
        )
        .add_local_dir(
            REPO_ROOT / "envs/sglang/patches",
            f"{OPT_BUILD_DIR}/envs/sglang/patches",
            copy=True,
        )
        .add_local_file(
            REPO_ROOT / "envs/abc-sim/pyproject.toml",
            f"{OPT_BUILD_DIR}/envs/abc-sim/pyproject.toml",
            copy=True,
        )
        .add_local_file(
            REPO_ROOT / "envs/abc-sim/uv.lock",
            f"{OPT_BUILD_DIR}/envs/abc-sim/uv.lock",
            copy=True,
        )
        .add_local_dir(
            REPO_ROOT / "scripts/visualization/wheels",
            f"{OPT_BUILD_DIR}/scripts/visualization/wheels",
            copy=True,
        )
        # 1) Build isolated SGLang serving venv + apply verified streaming/eviction patch.
        .run_commands(
            f"UV_CACHE_DIR=/tmp/uv-build-cache uv sync --project {OPT_BUILD_DIR}/envs/sglang "
            "--python 3.12 --frozen --extra playground --group dev",
            f"{OPT_SGLANG_VENV}/bin/python {OPT_BUILD_DIR}/envs/sglang/apply_patch.py",
            f"{OPT_SGLANG_VENV}/bin/python -c \"import sglang, torch, transformers; "
            "print('sglang:', sglang.__version__, 'torch:', torch.__version__, 'transformers:', transformers.__version__)\"",
        )
        # 2) Build isolated ABC-Sim (MuJoCo + abc_sim + mink + viser) venv.
        .run_commands(
            f"UV_CACHE_DIR=/tmp/uv-build-cache uv sync --project {OPT_BUILD_DIR}/envs/abc-sim "
            "--python 3.12 --frozen --group dev",
            f"{OPT_ABC_SIM_VENV}/bin/python -c \"import mujoco, abc_sim, mink; "
            "print('mujoco:', mujoco.__version__)\"",
        )
        # 3) Build dedicated RL training & experimentation venv aligned with SGLang's PyTorch/Transformers.
        .run_commands(
            f"mkdir -p {OPT_BUILD_DIR}/envs/rl",
            f"UV_CACHE_DIR=/tmp/uv-build-cache uv venv --python 3.12 {OPT_RL_VENV}",
            f"UV_CACHE_DIR=/tmp/uv-build-cache uv pip install --python {OPT_RL_VENV}/bin/python "
            "--extra-index-url https://download.pytorch.org/whl/cu130 "
            "--index-strategy unsafe-best-match "
            "torch==2.14.1+cu130 torchvision==0.29.1+cu130 transformers==5.19.0 "
            "tokenizers safetensors huggingface_hub>=1.5 "
            "numpy scipy pillow pydantic>=2.12 fastapi uvicorn websockets msgpack "
            "peft accelerate wandb einops datasets tensorboard "
            "pytest pytest-asyncio httpx ruff ipython rich tyro tqdm",
            "rm -rf /tmp/uv-build-cache",
            f"{OPT_RL_VENV}/bin/python -c \"import torch, transformers, peft, wandb; "
            "print('rl env ready: torch', torch.__version__, 'transformers', transformers.__version__)\"",
        )
        # Shell profile for ergonomic `modal shell` / Sandbox interactive sessions.
        .run_commands(
            f"cat <<'EOF' > /etc/profile.d/ora-modal.sh\n{_SHELL_PROFILE}EOF",
            "chmod +x /etc/profile.d/ora-modal.sh",
            'grep -q "ora-modal.sh" /root/.bashrc || echo "source /etc/profile.d/ora-modal.sh" >> /root/.bashrc',
        )
        # 4) Incremental RL speed + CPU MuJoCo renderer layer (sits AFTER cached venvs):
        #    - libosmesa6 + libgl1-mesa-dri: CPU MuJoCo rendering (eliminates gVisor Xid 109)
        #    - flash-linear-attention (--no-deps): fast Triton GDN kernels for Qwen3.5 GRPO
        .run_commands(
            "apt-get update -o Acquire::Retries=3 && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "
            "-o Acquire::Retries=3 libosmesa6 libgl1-mesa-dri && "
            "rm -rf /var/lib/apt/lists/*",
            f"MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES='' "
            f"{OPT_ABC_SIM_VENV}/bin/python -c "
            "\"import mujoco; "
            "m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\\\"sphere\\\" size=\\\".1\\\"/></worldbody></mujoco>'); "
            "d=mujoco.MjData(m); r=mujoco.Renderer(m, 64, 64); r.update_scene(d); "
            "img=r.render(); assert img.shape == (64, 64, 3); print('OSMESA OK:', img.shape)\"",
            f"UV_CACHE_DIR=/tmp/uv-build-cache uv pip install --python {OPT_RL_VENV}/bin/python "
            "--no-deps flash-linear-attention fla-core",
            "rm -rf /tmp/uv-build-cache",
            f"{OPT_RL_VENV}/bin/python -c "
            "\"import torch, transformers, fla; "
            "from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule; "
            "assert torch.__version__.startswith('2.14.1') and transformers.__version__ == '5.19.0'; "
            "print('FLA OK:', getattr(fla, '__version__', 'installed'), torch.__version__, transformers.__version__)\"",
        )
        # Ensure all volume mountpoints are absent/clean so Modal can mount Volumes cleanly.
        .run_commands(
            f"rm -rf {MODELS_MOUNT} {SIM_ASSETS_MOUNT} {CACHE_MOUNT} {OUTPUTS_MOUNT} /vol",
        )
        # Apply runtime env vars AFTER all build commands (cache-dir vars live in bootstrap_workspace / ora-modal.sh).
        .env(CONTAINER_ENV)
    )
    return image


def build_dev_image() -> modal.Image:
    """Dev image with the local repository mounted dynamically at /workspace (fast sync)."""
    return build_base_image().add_local_dir(
        REPO_ROOT,
        remote_path=WORKSPACE_DIR,
        copy=False,
        ignore=LOCAL_DIR_IGNORE,
    )


dev_image = build_dev_image()

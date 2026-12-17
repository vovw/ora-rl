"""Container runtime bootstrap, volume symlinking, and process helpers for Modal."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

try:
    from modal_dev.config import (
        CACHE_MOUNT,
        MODELS_MOUNT,
        OPT_ABC_RIGOR_DIR,
        OPT_ABC_SIM_VENV,
        OPT_RL_VENV,
        OPT_SGLANG_VENV,
        OUTPUTS_MOUNT,
        SIM_ASSETS_MOUNT,
        WORKSPACE_DIR,
    )
except ModuleNotFoundError:
    # Allow running inside container venvs (e.g. OPT_RL_VENV) where `modal` is not installed.
    WORKSPACE_DIR = "/workspace"
    _OPT_BUILD_DIR = "/opt/ora-build"
    OPT_ABC_RIGOR_DIR = f"{_OPT_BUILD_DIR}/ora/external/abc-rigor"
    OPT_SGLANG_VENV = f"{_OPT_BUILD_DIR}/envs/sglang/.venv"
    OPT_ABC_SIM_VENV = f"{_OPT_BUILD_DIR}/envs/abc-sim/.venv"
    OPT_RL_VENV = f"{_OPT_BUILD_DIR}/envs/rl/.venv"
    MODELS_MOUNT = "/vol/models"
    SIM_ASSETS_MOUNT = "/vol/sim-assets"
    CACHE_MOUNT = "/vol/cache"
    OUTPUTS_MOUNT = "/vol/outputs"


def _ensure_symlink(link_path: Path, target: Path) -> None:
    """Create or replace link_path -> target safely."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve(strict=False) == target.resolve(strict=False):
            return
        link_path.unlink()
    elif link_path.exists():
        if link_path.is_dir():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    link_path.symlink_to(target)


def _wire_abc_rigor_assets() -> None:
    """Link abc-rigor's asset extraction directories onto the persistent SIM_ASSETS_MOUNT volume."""
    abc_rigor = Path(OPT_ABC_RIGOR_DIR)
    manifest_path = abc_rigor / "abc_sim" / "models" / "assets_manifest.json"
    vol_root = Path(SIM_ASSETS_MOUNT)
    vol_root.mkdir(parents=True, exist_ok=True)

    # Always back abc_sim/models/assets onto the persistent volume so prepare.py markers & meshes persist.
    extract_dirs: set[str] = {"abc_sim/models/assets"}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for entry in manifest.get("packages", []):
            rel = entry.get("extract_dir")
            if rel:
                extract_dirs.add(rel.rstrip("/"))

    # Link only top-most directories (avoid nested symlinks when subdirs live under abc_sim/models/assets).
    sorted_dirs = sorted(extract_dirs, key=lambda p: len(Path(p).parts))
    linked: list[Path] = []
    for rel in sorted_dirs:
        rel_path = Path(rel)
        if any(parent in linked for parent in rel_path.parents):
            continue
        linked.append(rel_path)
        target = vol_root / rel_path
        target.mkdir(parents=True, exist_ok=True)
        local_dir = abc_rigor / rel_path
        # Preserve any git-tracked files if the image directory already has non-symlink content.
        if local_dir.exists() and not local_dir.is_symlink():
            for item in local_dir.iterdir():
                dest = target / item.name
                if not dest.exists():
                    if item.is_dir():
                        shutil.copytree(item, dest, symlinks=True)
                    else:
                        shutil.copy2(item, dest)
        _ensure_symlink(local_dir, target)


def bootstrap_workspace(*, build_mjshare: bool = False) -> Path:
    """Wire container venvs, pinned abc-rigor submodule, and persistent Modal volumes into /workspace."""
    ws = Path(WORKSPACE_DIR)
    ws.mkdir(parents=True, exist_ok=True)

    for mount in (MODELS_MOUNT, SIM_ASSETS_MOUNT, CACHE_MOUNT, OUTPUTS_MOUNT):
        Path(mount).mkdir(parents=True, exist_ok=True)

    # Export persistent cache paths at runtime (after Modal has mounted /vol/cache).
    for env_key, env_val in (
        ("MODELS_DIR", MODELS_MOUNT),
        ("HF_HOME", f"{CACHE_MOUNT}/hf"),
        ("HUGGINGFACE_HUB_CACHE", f"{CACHE_MOUNT}/hf/hub"),
        ("UV_CACHE_DIR", f"{CACHE_MOUNT}/uv"),
        ("TRITON_CACHE_DIR", f"{CACHE_MOUNT}/triton"),
        ("TORCHINDUCTOR_CACHE_DIR", f"{CACHE_MOUNT}/torchinductor"),
        ("FLASHINFER_WORKSPACE_BASE", f"{CACHE_MOUNT}/flashinfer"),
        ("ABC_SIM_CACHE_DIR", f"{CACHE_MOUNT}/abc_sim"),
    ):
        os.environ.setdefault(env_key, env_val)

    # Subdirectories inside cache/outputs volumes.
    for sub in (
        f"{CACHE_MOUNT}/hf",
        f"{CACHE_MOUNT}/uv",
        f"{CACHE_MOUNT}/triton",
        f"{CACHE_MOUNT}/torchinductor",
        f"{CACHE_MOUNT}/flashinfer",
        f"{CACHE_MOUNT}/abc_sim",
        f"{CACHE_MOUNT}/dflash2-sglang",
        f"{OUTPUTS_MOUNT}/logs",
        f"{OUTPUTS_MOUNT}/evals",
        f"{OUTPUTS_MOUNT}/rl",
        "/tmp/abc-mjb",
    ):
        Path(sub).mkdir(parents=True, exist_ok=True)

    _wire_abc_rigor_assets()

    # Wire pre-built venvs and pinned submodule into /workspace so upstream scripts work unchanged.
    _ensure_symlink(ws / "envs" / "sglang" / ".venv", Path(OPT_SGLANG_VENV))
    _ensure_symlink(ws / "envs" / "abc-sim" / ".venv", Path(OPT_ABC_SIM_VENV))
    _ensure_symlink(ws / "envs" / "rl" / ".venv", Path(OPT_RL_VENV))
    _ensure_symlink(ws / "ora" / "external" / "abc-rigor", Path(OPT_ABC_RIGOR_DIR))

    # Wire cache/model/output directories to persistent volumes.
    _ensure_symlink(ws / ".cache" / "models", Path(MODELS_MOUNT))
    _ensure_symlink(ws / ".cache" / "dflash2-sglang", Path(CACHE_MOUNT) / "dflash2-sglang")
    _ensure_symlink(ws / "outputs", Path(OUTPUTS_MOUNT))
    _ensure_symlink(ws / "logs", Path(OUTPUTS_MOUNT) / "logs")

    os.chdir(ws)

    if build_mjshare:
        subprocess.run(
            [
                f"{OPT_ABC_SIM_VENV}/bin/python",
                "-c",
                "import sys; sys.path.insert(0, '/workspace/ora/playground/stations'); "
                "import scene_cache; print('mjshare:', scene_cache._share()._name)",
            ],
            cwd=ws,
            env={**os.environ, "PYTHONPATH": f"{ws}:{OPT_ABC_RIGOR_DIR}"},
            check=True,
        )

    return ws


def wait_for_tcp(host: str, port: int, *, timeout_s: float = 600.0, proc: subprocess.Popen | None = None, name: str = "service") -> None:
    """Wait until a local TCP port accepts connections or raise if the process exits."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited early with code {proc.returncode}")
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(1.0)
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for {name} on {host}:{port}")


def wait_for_log_marker(
    log_path: Path,
    marker: str,
    *,
    timeout_s: float = 600.0,
    proc: subprocess.Popen | None = None,
    name: str = "service",
    fail_patterns: tuple[tuple[str, int], ...] = (),
) -> None:
    """Wait until log_path contains marker, or raise immediately on early exit or fatal log patterns."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"{name} exited early (code {proc.returncode}). Tail:\n{tail}")
        if log_path.exists():
            text = log_path.read_text(errors="replace")
            if marker in text:
                return
            for pattern, min_count in fail_patterns:
                if text.count(pattern) >= min_count:
                    tail = text[-4000:]
                    raise RuntimeError(
                        f"{name} hit fatal log pattern {pattern!r} ({text.count(pattern)}x). Tail:\n{tail}"
                    )
        time.sleep(0.5)
    tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for {marker!r} in {log_path}. Tail:\n{tail}")


def resolve_checkpoint_dir(precision: str, checkpoint: str | None = None) -> Path:
    """Resolve a policy checkpoint directory from an explicit path or precision name."""
    if checkpoint:
        path = Path(checkpoint)
        if not path.is_absolute():
            path = Path(MODELS_MOUNT) / path
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    name = {"bf16": "policy", "fp8": "policy-fp8", "mixed": "policy-nvfp4"}[precision]
    path = Path(MODELS_MOUNT) / name
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint {path} not found. Run `modal run modal_dev/app.py::setup_volumes` first."
        )
    return path


def resolve_drafter_dir(precision: str, drafter: str | None = "auto") -> Path | None:
    """Resolve optional DFlash2 drafter directory (or None if disabled)."""
    if drafter in (None, "", "none"):
        return None
    if drafter != "auto":
        path = Path(drafter)
        return path if path.is_absolute() else Path(MODELS_MOUNT) / path
    name = {"bf16": "dflash2", "fp8": "dflash2-fp8", "mixed": "dflash2-nvfp4"}[precision]
    path = Path(MODELS_MOUNT) / name
    return path if path.exists() else None


def prepare_sglang_drafter(ckpt_dir: Path, drafter_dir: Path) -> Path:
    """Convert a DFlash2 drafter into SGLang's serving layout inside the cache volume."""
    import hashlib

    cache_dir = Path(CACHE_MOUNT) / "dflash2-sglang"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_input = (
        f"{drafter_dir.resolve()}|"
        f"{(drafter_dir / 'config.json').read_bytes().hex()[:64]}|"
        f"{(ckpt_dir / 'tokenizer.json').stat().st_size}"
    )
    key = hashlib.sha256(key_input.encode()).hexdigest()[:24]
    dst = cache_dir / key
    if dst.is_dir() and (dst / "config.json").is_file():
        return dst
    tmp = cache_dir / f".tmp-{key}-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    subprocess.run(
        [
            f"{OPT_SGLANG_VENV}/bin/python",
            f"{WORKSPACE_DIR}/scripts/export/dflash2_to_sglang.py",
            "--src",
            str(drafter_dir.resolve()),
            "--dst",
            str(tmp),
            "--target-tokenizer",
            str(ckpt_dir.resolve()),
        ],
        cwd=WORKSPACE_DIR,
        check=True,
    )
    try:
        tmp.rename(dst)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return dst


def build_station_env(
    *,
    ws: Path,
    abc_rigor: str,
    gpu_index: int = 0,
    gl_backend: str | None = None,
) -> dict[str, str]:
    """Build a sanitized environment for headless ABC-Sim station subprocesses.

    Defaults to CPU OSMesa rendering (`ORA_STATION_GL=osmesa`, `CUDA_VISIBLE_DEVICES=""`)
    so stations never open concurrent GPU contexts alongside SGLang under Modal gVisor
    (eliminating `NVRM: Xid 109 CTX SWITCH TIMEOUT`). Override with `ORA_STATION_GL=egl`
    for hardware NVIDIA EGL or `ORA_STATION_GL=mesa_egl` for Mesa software EGL.
    """
    env = os.environ.copy()
    for key in list(env):
        if key in ("VIRTUAL_ENV", "LD_PRELOAD", "MASTER_ADDR", "HOST_IP", "TP_SOCKET_IFNAME") or key.startswith(
            ("SGLANG_", "NCCL_", "GLOO_")
        ):
            env.pop(key, None)
    env["PATH"] = f"{OPT_ABC_SIM_VENV}/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{ws}:{abc_rigor}"

    mode = (gl_backend or os.environ.get("ORA_STATION_GL") or "osmesa").strip().lower()
    if mode == "osmesa":
        env["MUJOCO_GL"] = "osmesa"
        env["PYOPENGL_PLATFORM"] = "osmesa"
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif mode == "mesa_egl":
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env["GALLIUM_DRIVER"] = "llvmpipe"
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
        env["ABC_GL_ROBUST"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif mode == "egl":
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        if gpu_index != 0 or not env.get("CUDA_VISIBLE_DEVICES"):
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    else:
        raise ValueError(f"Unsupported ORA_STATION_GL={mode!r}; expected 'osmesa', 'mesa_egl', or 'egl'")
    return env


@contextmanager
def managed_sglang_and_stations(
    *,
    precision: str = "fp8",
    checkpoint: str | None = None,
    drafter: str | None = "none",
    num_stations: int = 1,
    max_clients: int = 4,
    max_context_tokens: int = 131_072,
    max_text_tokens: int = 2048,
    model_port: int = 18371,
    station_base_port: int = 8800,
    gpu_index: int = 0,
    task: str = "put_plastic_bottles_in_bin",
    deterministic: bool = False,
    log_dir: Path | None = None,
) -> Iterator[dict]:
    """Start a local SGLang policy server and N headless ABC-Sim stations, tearing them down on exit."""
    ws = Path(WORKSPACE_DIR)
    log_root = log_dir or Path("/tmp/ora-modal-logs")
    log_root.mkdir(parents=True, exist_ok=True)

    ckpt_dir = resolve_checkpoint_dir(precision, checkpoint)
    drafter_dir = resolve_drafter_dir(precision, drafter)

    serve_args: list[str] = [
        "--max-clients",
        str(max_clients),
        "--max-context-tokens",
        str(max_context_tokens),
        "--max-text-tokens",
        str(max_text_tokens),
        "--prefill-graph",
        "breakable",
        "--engine-json",
        '{"enable_mixed_chunk":true}',
    ]
    if precision == "fp8":
        serve_args.extend(["--quantization", "fp8"])
    if deterministic:
        serve_args.append("--deterministic")
    if drafter_dir is not None:
        sdraft = prepare_sglang_drafter(ckpt_dir, drafter_dir)
        serve_args.extend(["--dflash", str(sdraft)])

    model_log = log_root / "sglang.log"
    model_env = {
        **os.environ,
        "PLAYGROUND_PRECISION": precision,
        "OMNI_VISION_PREENCODE": "0",
        "OMNI_GDN_PREFILL_GRAPH": "0",
        "DFLASH_GUARD_V2": "0",
        "DFLASH_LIGHT_ACCEPT": "1",
        "DFLASH_ACTION_SKIP": "1",
        "SGLANG_PYTHON": f"{OPT_SGLANG_VENV}/bin/python",
        "ONE_MODEL_ROOT": str(ws),
    }

    procs: list[subprocess.Popen] = []
    files = []
    station_fail_patterns = (
        ("OpenGL error 0x507", 3),
        ("GL_CONTEXT_LOST", 1),
        ("EGL_BAD_CONTEXT", 3),
    )
    try:
        # 1) Start headless ABC-Sim stations sequentially FIRST (defaulting to CPU OSMesa via
        #    ORA_STATION_GL=osmesa so stations hold zero GPU contexts alongside SGLang).
        station_ports: list[int] = []
        station_logs: list[Path] = []
        base_s_env = build_station_env(ws=ws, abc_rigor=OPT_ABC_RIGOR_DIR, gpu_index=gpu_index)
        station_gl = base_s_env["MUJOCO_GL"]
        print(f"Starting {num_stations} ABC-Sim station(s) sequentially (MUJOCO_GL={station_gl})...", flush=True)
        for idx in range(num_stations):
            sport = station_base_port + 2 * idx
            slog = log_root / f"station-{idx}.log"
            sf = slog.open("w")
            files.append(sf)
            s_proc = subprocess.Popen(
                [
                    f"{OPT_ABC_SIM_VENV}/bin/python",
                    f"{ws}/ora/playground/station_server.py",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(sport),
                    "--no-view",
                    "--variant",
                    "abc_crank",
                    "--adapter",
                    "abc_da",
                    "--task",
                    task,
                    "--seed",
                    "0",
                    "--preset",
                    "abc-sim",
                ],
                cwd=ws,
                env=base_s_env,
                stdout=sf,
                stderr=subprocess.STDOUT,
            )
            procs.append(s_proc)
            station_ports.append(sport)
            station_logs.append(slog)
            wait_for_log_marker(
                slog,
                "STATION_READY",
                timeout_s=90,
                proc=s_proc,
                name=f"station-{idx}",
                fail_patterns=station_fail_patterns,
            )
            wait_for_tcp("127.0.0.1", sport, timeout_s=30, proc=s_proc, name=f"station-{idx}")
            print(f"  station {idx + 1}/{num_stations} ready on 127.0.0.1:{sport}", flush=True)
            if idx + 1 < num_stations:
                time.sleep(0.25 if station_gl == "osmesa" else 1.0)

        # 2) Start SGLang server AFTER all EGL stations have stabilized.
        mf = model_log.open("w")
        files.append(mf)
        model_proc = subprocess.Popen(
            [
                "bash",
                f"{ws}/serving/sglang/run.sh",
                str(ckpt_dir),
                str(gpu_index),
                str(model_port),
                *serve_args,
            ],
            cwd=ws,
            env=model_env,
            stdout=mf,
            stderr=subprocess.STDOUT,
        )
        procs.append(model_proc)

        print(f"Waiting for SGLang server on 127.0.0.1:{model_port} ({ckpt_dir.name})...", flush=True)
        wait_for_tcp("127.0.0.1", model_port, timeout_s=900, proc=model_proc, name="sglang-server")
        print("SGLang + ABC-Sim stations ready.", flush=True)

        yield {
            "model_port": model_port,
            "station_ports": station_ports,
            "checkpoint": str(ckpt_dir),
            "model_log": str(model_log),
            "station_logs": [str(p) for p in station_logs],
        }
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic() + 10.0
        for p in reversed(procs):
            remaining = max(0.1, deadline - time.monotonic())
            try:
                p.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in files:
            try:
                f.close()
            except Exception:
                pass


ORA_MODEL_RELEASES: dict[str, tuple[str, str]] = {
    "policy": ("Amazon-FAR/Ora-BF16", "0404873d4c50c5784e58eefa00f7404ef1327ede"),
    "policy-fp8": ("Amazon-FAR/Ora-FP8", "b3d1b2342126510d9a3092fcfd36ddba076657a0"),
    "policy-nvfp4": ("Amazon-FAR/Ora-NVFP4", "2b2e3f359d4da1245b486caa65a4469ea95b987a"),
    "dflash2": ("Amazon-FAR/Ora-DFlash2-BF16", "c6093237dc28a9eba33b3731d270683caa3272bf"),
    "dflash2-fp8": ("Amazon-FAR/Ora-DFlash2-FP8", "71eee99d708c03499b4411cee4b014279a484f5e"),
    "dflash2-nvfp4": ("Amazon-FAR/Ora-DFlash2-NVFP4", "b7c1272e7ac5a827d26fe4ad2cdf52bdefe8b095"),
}


def _load_release_pins() -> dict[str, tuple[str, str]]:
    """Load RELEASE pins from scripts/playground_models.py when available, else fallback."""
    import importlib.util

    candidates = (
        Path(WORKSPACE_DIR) / "scripts" / "playground_models.py",
        Path(__file__).resolve().parent.parent / "scripts" / "playground_models.py",
    )
    for script_path in candidates:
        if not script_path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("_ora_playground_models", script_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                release = getattr(mod, "RELEASE", None)
                if isinstance(release, dict) and release:
                    return {str(k): (str(v[0]), str(v[1])) for k, v in release.items()}
        except Exception as exc:
            print(f"[install-models] Warning: could not load RELEASE from {script_path}: {exc}", flush=True)
    return dict(ORA_MODEL_RELEASES)


def _has_model_weights(model_dir: Path) -> bool:
    return any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))


def _is_model_complete(model_dir: Path) -> bool:
    return (
        model_dir.is_dir()
        and (model_dir / "config.json").is_file()
        and (model_dir / ".ora_revision.json").is_file()
        and _has_model_weights(model_dir)
    )


def _resolve_hf_revision(api, repo_id: str, pinned_sha: str) -> tuple[str, bool]:
    """Try pinned_sha first; on 404/RevisionNotFoundError fall back to main's HEAD SHA."""
    from huggingface_hub.errors import HfHubHTTPError, RevisionNotFoundError

    try:
        info = api.model_info(repo_id, revision=pinned_sha)
        return info.sha or pinned_sha, False
    except RevisionNotFoundError:
        pass
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status != 404:
            raise

    info = api.model_info(repo_id, revision="main")
    resolved_sha = info.sha or "main"
    print(
        f"[install-models] Pinned revision {repo_id}@{pinned_sha} not found (404); "
        f"falling back to main -> {resolved_sha}",
        flush=True,
    )
    return resolved_sha, True


def install_ora_models(
    models_dir: Path,
    components: list[str],
    *,
    force: bool = False,
) -> dict[str, dict[str, object]]:
    """Download Ora checkpoints directly into models_dir/<component> (Modal Volume FUSE-safe).

    Tries each component's pinned HF commit SHA first and falls back cleanly to `main`
    if the pinned revision returns 404. Uses `snapshot_download(..., local_dir=dest)` so
    no cross-directory hardlinks are required and sharded safetensors are handled cleanly.
    """
    from huggingface_hub import HfApi, snapshot_download

    pins = _load_release_pins()
    unknown = [c for c in components if c not in pins]
    if unknown:
        raise ValueError(f"Unknown component(s): {unknown}. Valid choices: {sorted(pins)}")

    models_root = Path(models_dir)
    models_root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    installed: dict[str, dict[str, object]] = {}

    for name in dict.fromkeys(components):
        repo_id, pinned_sha = pins[name]
        dest = models_root / name

        if not force and _is_model_complete(dest):
            receipt = json.loads((dest / ".ora_revision.json").read_text())
            print(
                f"[install-models] Skipping {name} (already complete at {dest}, "
                f"revision={receipt.get('resolved_sha', 'unknown')})",
                flush=True,
            )
            installed[name] = {**receipt, "skipped": True}
            continue

        if dest.is_symlink():
            dest.unlink()
        dest.mkdir(parents=True, exist_ok=True)

        resolved_sha, used_fallback = _resolve_hf_revision(api, repo_id, pinned_sha)
        print(
            f"[install-models] Downloading {name} ({repo_id}@{resolved_sha}) -> {dest} ...",
            flush=True,
        )
        snapshot_download(
            repo_id=repo_id,
            revision=resolved_sha,
            local_dir=str(dest),
        )

        if not (dest / "config.json").is_file() or not _has_model_weights(dest):
            raise RuntimeError(
                f"Downloaded {name} ({repo_id}@{resolved_sha}) into {dest}, "
                "but config.json or model weights are missing."
            )

        receipt = {
            "component": name,
            "repo_id": repo_id,
            "pinned_sha": pinned_sha,
            "resolved_sha": resolved_sha,
            "fallback_to_main": used_fallback,
        }
        tmp_receipt = dest / f".ora_revision.json.tmp.{os.getpid()}"
        tmp_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        os.replace(tmp_receipt, dest / ".ora_revision.json")
        installed[name] = {**receipt, "skipped": False}
        print(f"[install-models] Ready: {name} ({repo_id}@{resolved_sha})", flush=True)

    return installed


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Modal container runtime utilities for Ora RL.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inst = subparsers.add_parser(
        "install-models",
        help="Download Ora HF checkpoints directly into a Modal Volume directory.",
    )
    inst.add_argument("--models-dir", required=True, type=Path)
    inst.add_argument("--components", nargs="+", required=True)
    inst.add_argument("--force", action="store_true", help="Re-download even if receipt exists.")

    args = parser.parse_args()
    if args.command == "install-models":
        res = install_ora_models(args.models_dir, args.components, force=args.force)
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    _cli()

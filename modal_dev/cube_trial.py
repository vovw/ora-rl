"""Base Ora prompt trials on a 24 GB GPU. No external policy port."""

import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import modal

from modal_dev.budget import clamp_decorator_timeout, container_budget_guard, local_budget_guard
from modal_dev.config import OPT_ABC_SIM_VENV, OPT_SGLANG_VENV, VOLUMES, outputs_vol
from modal_dev.image import dev_image
from modal_dev.runtime import bootstrap_workspace

app = modal.App("ora-cube-24gb")
GPU = ["L4", "A10"]
LIMIT = 5000
COST = dict(gpu=["L4", "A10G"], cpu=4, memory_mb=32768)


@app.function(
    image=dev_image,
    gpu=GPU,
    cpu=4,
    memory=32768,
    volumes=VOLUMES,
    timeout=clamp_decorator_timeout(LIMIT, **COST),
    retries=0,
    scaledown_window=2,
)
def trial(run_id: str, seconds: int, episodes: int):

    with container_budget_guard(
        "cube_24gb", run_id=run_id, timeout_seconds=seconds, outputs_vol=outputs_vol, **COST
    ) as plan:
        deadline = time.time() + plan.timeout_seconds - 55
        ws = bootstrap_workspace(build_mjshare=False)
        ckpt = Path("/vol/models/policy")
        revision = json.loads((ckpt / ".ora_revision.json").read_text())
        assert revision["repo_id"] == "Amazon-FAR/Ora-BF16"
        print(revision, flush=True)
        out = Path("/vol/outputs/evals") / run_id
        out.mkdir(parents=True, exist_ok=True)

        def gpu():
            return subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"], text=True
            ).strip()

        print("GPU", gpu(), flush=True)
        simenv = dict(
            os.environ,
            MUJOCO_GL="osmesa",
            PYOPENGL_PLATFORM="osmesa",
            CUDA_VISIBLE_DEVICES="",
            OPENBLAS_NUM_THREADS="1",
            PYTHONPATH=str(ws),
        )
        serverenv = dict(
            os.environ,
            ONE_MODEL_ROOT=str(ws),
            SGLANG_PYTHON=f"{OPT_SGLANG_VENV}/bin/python",
            OMNI_ATTENTION_BACKEND="flashinfer",
            OMNI_GDN_PREFILL_GRAPH="0",
            OMNI_VISION_PREENCODE="0",
        )
        log = out / "server.log"
        with log.open("w") as f:
            server = subprocess.Popen(
                [
                    "bash",
                    "serving/sglang/run.sh",
                    str(ckpt),
                    "0",
                    "18371",
                    "--quantization",
                    "fp8",
                    "--max-clients",
                    "1",
                    "--max-context-tokens",
                    "65536",
                    "--prefill-graph",
                    "off",
                ],
                cwd=ws,
                env=serverenv,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            while server.poll() is None and time.time() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", 18371), timeout=1):
                        break
                except OSError:
                    time.sleep(2)
            else:
                raise RuntimeError("SGLang did not start")
            print("Ready", gpu(), flush=True)
            records = []
            for index in range(episodes):
                if time.time() >= deadline:
                    break
                ep = out if episodes == 1 else out / f"ep-{index + 1:02d}"
                prompt = [] if episodes == 1 else ["--episode", str(index + 1)]
                print(f"Episode {index + 1}/{episodes}", flush=True)
                subprocess.run(
                    [
                        f"{OPT_ABC_SIM_VENV}/bin/python",
                        "-u",
                        "-m",
                        "scripts.real2sim.cube_inference",
                        str(ep),
                        str(deadline),
                        *prompt,
                    ],
                    env=simenv,
                    cwd=ws,
                    check=True,
                )
                result = json.loads((ep / "result.json").read_text())
                result.update(model=revision, precision="fp8", gpu=gpu(), run_id=run_id, episode=index + 1)
                (ep / "result.json").write_text(json.dumps(result, indent=2))
                records.append((result, (ep / "trace.npz").read_bytes()))
                outputs_vol.commit()
            return records
        except Exception:
            print(log.read_text(errors="replace")[-4500:], flush=True)
            raise
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
            outputs_vol.commit()


@app.local_entrypoint()
def main(episodes: int = 1):
    if episodes not in (1, 5, 10):
        raise ValueError("Choose 1, 5 or 10 episodes")
    limit = {1: 720, 5: 2800, 10: LIMIT}[episodes]
    with local_budget_guard("cube_24gb", requested_timeout_seconds=limit, volume=outputs_vol, **COST) as plan:
        handle = trial.spawn(plan.run_id, plan.timeout_seconds, episodes)
        try:
            records = handle.get(timeout=plan.timeout_seconds + 30)
        except BaseException:
            handle.cancel(terminate_containers=True)
            raise
        root = Path("outputs/cube-stack") / plan.run_id
        for result, trace in records:
            out = root if episodes == 1 else root / f"ep-{result['episode']:02d}"
            out.mkdir(exist_ok=True, parents=True)
            (out / "result.json").write_text(json.dumps(result, indent=2))
            (out / "trace.npz").write_bytes(trace)
            print(out, result["reward"], result["stop"])
        if len(records) != episodes:
            print(f"Wall limit reached after {len(records)}/{episodes} trials")

"""Manage dedicated simulation-only SGLang processes via an authenticated SSH tunnel."""

import datetime
import json
import os
import shlex
import socket
import subprocess as sp
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from scripts.real2sim.rig_config import ssh_host

from scripts.abc_bottle_eval import CONTEXTS, MODELS, report

HOST = ssh_host()
# One server at a time. EOF of the SSH channel also stops this server on disconnect.
REMOTE = """
import os, select, signal, subprocess, sys, time
os.chdir(os.path.expanduser('~/Ora'))
ckpt,port,context=sys.argv[1:]
env=dict(os.environ, OMNI_ATTENTION_BACKEND='flashinfer',ONE_MODEL_ROOT=os.getcwd())
env.pop('SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN', None)
cmd=['bash','serving/sglang/run.sh',os.path.abspath(ckpt),'0',port,
     '--quantization','fp8','--max-clients','1','--max-context-tokens',context,
     '--prefill-graph','off','--no-adaptive-action-temperature','--no-prevent-repeated-action-turns']
for cam in ('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb'):
    cmd.extend(['--camera',cam+'=450x600'])
if int(context)>65536:
    cmd.extend(['--mem-fraction','0.88'])
proc=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,start_new_session=True)
try:
    while proc.poll() is None:
        if select.select([sys.stdin],[],[],1)[0]:
            break
finally:
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
"""
PREFLIGHT = """
import os,socket,json,subprocess,sys
from pathlib import Path
os.chdir(os.path.expanduser('~/Ora'))
port=int(sys.argv[1])
with socket.socket() as sock:
    sock.bind(('127.0.0.1',port))
paths={}
for name,dirs in [('base',['ora-fp8-main','policy-fp8']),('grpo',['bottle4-grpo-854daccd'])]:
    for d in dirs:
        p=Path('.cache/models')/d
        if (p/'config.json').is_file() and any(p.glob('*.safetensors')):
            paths[name]=str(p)
            break
    if name not in paths: sys.exit('Missing '+name+' checkpoint under ~/Ora/.cache/models')
free=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits']))
if free < 17500: sys.exit('Only %d MiB free. Stop any other Ora server first.'%free)
print(json.dumps(paths))
"""


@contextmanager
def tunnel():
    with tempfile.TemporaryDirectory() as temp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        ssh = ["ssh", "-S", temp + "/control"]
        sp.run(
            ssh
            + [
                "-M",
                "-fN",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=20",
                "-L",
                f"127.0.0.1:{port}:127.0.0.1:{port}",
                HOST,
            ],
            check=True,
        )
        try:
            yield ssh + ["-T", "-o", "BatchMode=yes", HOST], port
        finally:
            sp.run(ssh + ["-O", "exit", HOST], check=False)


@contextmanager
def launch(ssh, port, ckpt, context, log):
    cmd = shlex.join(["python3", "-u", "-c", REMOTE, ckpt, str(port), str(context)])
    with log.open("wb") as f:
        proc = sp.Popen(ssh + [cmd], stdin=sp.PIPE, stdout=f, stderr=sp.STDOUT)
        try:
            for i in range(600):
                if proc.poll() is not None:
                    print(log.read_text(errors="replace")[-2500:])
                    raise RuntimeError(f"Server failed to start. See {log}")
                if "OMNI_READY" in log.read_text(errors="replace").splitlines():
                    break
                time.sleep(1)
            else:
                raise TimeoutError(log)
            yield
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=35)
            except sp.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)


def main():
    root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("outputs") / datetime.datetime.now().strftime("abc-four-%Y%m%d-%H%M%S")
    )
    root.mkdir(parents=True, exist_ok=True)
    print(f"Results and resume directory: {root.resolve()}", flush=True)
    env = dict(
        os.environ,
        PYTHONPATH=f"{Path.cwd()}:{Path.cwd()}/ora/external/abc-rigor",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        ABC_GL_ROBUST="0",
        OPENBLAS_NUM_THREADS="1",
    )
    with tunnel() as (ssh, port):
        paths = json.loads(sp.check_output(ssh + [shlex.join(["python3", "-c", PREFLIGHT, str(port)])]))
        print("Checkpoints", paths, flush=True)
        for ctx, context in CONTEXTS.items():
            for model in MODELS:
                name = f"{model}-{ctx}"
                directory = root / name
                if (directory / "status.json").is_file() and json.loads((directory / "status.json").read_text())[
                    "completed"
                ] == 10:
                    print("Already completed", name)
                    continue
                if directory.exists():
                    directory.rename(root / f"partial-{name}-{time.time_ns()}")
                print(f"Starting {name}, {context} logical tokens", flush=True)
                with launch(ssh, port, paths[model], context, root / (name + ".log")):
                    sp.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "scripts.abc_bottle_eval",
                            "--model",
                            model,
                            "--context",
                            ctx,
                            "--out",
                            str(root),
                            "--url",
                            f"ws://127.0.0.1:{port}",
                            "--checkpoint",
                            paths[model],
                        ],
                        env=env,
                        check=True,
                    )
                time.sleep(3)
    report(root)


if __name__ == "__main__":
    main()

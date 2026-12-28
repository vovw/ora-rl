"""Run the timed, three-visible SpongeRL suite on RunPod and persist each iteration."""
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

root = Path(os.environ["SPONGE_RUN"])
volume = Path("/workspace/sponge-rl/runs") / root.name


def save(name, items):
    target = volume / (name + ".tar")
    with tarfile.open(target, "w|") as out:
        for item in items:
            if item.exists():
                out.add(item, arcname=item.name)
    (volume / (name + ".complete")).write_text(str(target.stat().st_size))


def watch():
    import wandb

    config = json.loads((root / "config.json").read_text())
    run = wandb.init(project="ora-sponge-grpo", name=root.name, mode="offline",
                     dir=str(root), config=config, save_code=False)
    (root / "wandb-ready").write_text(run.id)
    logged = set()
    steps = 0
    while True:
        finished = (root / "done").exists()
        for file in sorted(root.glob("iter-*/live/*.json")):
            if file in logged:
                continue
            row = json.loads(file.read_text())
            if row["status"] == "running":
                continue
            run.log({"rollout/" + key: value for key, value in row.items() if isinstance(value, (int, float))}
                    | {"rollout/batch": 1 + int(file.parents[1].name.split("-")[1])})
            logged.add(file)
        if (root / "metrics.jsonl").exists():
            for line in (root / "metrics.jsonl").read_text().splitlines():
                if line in logged:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                steps += record["optimizer_steps"]
                run.log({"train/" + k: v for k, v in record.items() if isinstance(v, (int, float))}
                        | {"train/total_gradient_steps": steps})
                logged.add(line)
        if finished:
            break
        time.sleep(4)
    run.finish()


def train_run():
    from modal_dev.rl.train import build_parser, run_training_loop

    assert os.environ["ORA_SPONGE_TIMED"] == "1"
    scenes = json.loads(Path(os.environ["ORA_SPONGE_STARTS"]).read_text())["scenes"]
    pool = json.loads(Path(os.environ.get("ORA_SPONGE_POOL", "ora_sim/ora_sponge_scene/training/three-visible.json")).read_text())
    assert len(pool) == 38 and len({r["seed"] for r in pool}) == 38
    for row in pool:
        seed = row["seed"]
        scene = scenes[seed // 2 + 50 * (seed % 2)]
        assert scene["scene"] == row["scene"]
        assert sum(160 <= x < 1120 and 180 <= y < 720 for x, y in scene["pixels"]) == 3
    random.Random(42).shuffle(pool)
    seeds = [str(r["seed"]) for r in pool]
    options = [
        "--task", "yam_sponge", "--run-name", root.name, "--iters", "100", "--training-seconds", "14340",
        "--seeds", ",".join(seeds[:4]), "--seed-pool", ",".join(seeds), "--group-size", "2",
        "--num-stations", "4", "--max-chunks", "360", "--max-context-tokens", "65536",
        "--mem-fraction", "0.70", "--reward-mode", "raw", "--no-wandb",  # separate offline process
        "--base-checkpoint", os.environ["SPONGE_BASE"], "--output-root", str(root.parent),
        "--tmp-dir", "/opt/ora-batches", "--active-ckpt-dir", "/dev/shm/ora-active",
    ]
    args = build_parser().parse_args(options)
    config = dict(options=options, pool=pool, start=time.time(), budget=14400, timed=True,
                  base=os.environ["SPONGE_MODEL"], deadlines=[15, 30, 45, 60], logging="wandb offline")
    (root / "config.json").write_text(json.dumps(config))
    shutil.copyfile(root / "config.json", volume / "config.json")
    logger = subprocess.Popen(["/opt/sponge-wb/bin/python", __file__, "watch"],
                              env={k:v for k,v in os.environ.items() if k != "PYTHONPATH"})

    def persist(i, record):
        name = f"iter-{i:04d}"
        save(name, [root / name, root / "metrics.jsonl", root / "config.json", root / "wandb"])
        print("[persist]", name, "saved", flush=True)
        if logger.poll() is not None:
            raise RuntimeError("Offline W&B process exited")

    try:
        for _ in range(60):
            if (root / "wandb-ready").exists():
                break
            if logger.poll() is not None:
                raise RuntimeError("Offline W&B failed")
            time.sleep(1)
        else:
            raise TimeoutError("Offline W&B initialization")
        run_training_loop(args, on_iter_complete=persist)
    finally:
        (root / "done").touch()
        logger.wait(timeout=45)


if __name__ == "__main__":
    if sys.argv[1:] == ["watch"]:
        watch()
    elif sys.argv[1:] == ["archive"]:
        save("monitor", [root / f for f in ("config.json", "metrics.jsonl", "train.log", "wandb", "gpu.csv", "exit")])
    elif sys.argv[1:] == ["start"]:
        train_run()

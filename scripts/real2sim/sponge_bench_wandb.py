"""Mirror completed local SpongeBench trials to W&B. Never touches the policy bridge."""

import json
import os
import time
import uuid
from pathlib import Path

import wandb

folder = Path(os.environ.get("SPONGEBENCH_OUT", Path(__file__).resolve().parents[2] / "outputs/spongebench-30-v1"))
rerun = "SPONGEBENCH_OUT" in os.environ


def read(path):
    return json.loads(path.read_text())


def run():
    manifest = read(folder / "scenes.json")
    run_file = folder / "wandb_id"
    if not run_file.exists():
        run_file.write_text(uuid.uuid4().hex[:12])
    cfg = dict(
        suite=manifest["version"],
        prompt=manifest["prompt"],
        seeds=[r["seed"] for r in manifest["scenes"]],
        context=manifest["context"],
        time_limit=manifest["seconds"],
        temperatures=manifest["temperatures"],
        manifest_sha256=(folder / "scenes.sha256").read_text().split()[0],
    )
    with wandb.init(
        entity="gadatirth45-sra",
        project="ora-sponge-grpo",
        job_type="evaluation",
        name=folder.name if rerun else "SpongeBench-30 v1 · Base vs Update 6",
        dir=str(folder),
        config=cfg,
        id=run_file.read_text().strip(),
        resume="allow",
        save_code=False,
    ) as wb:
        print(wb.url, flush=True)
        (folder / "wandb_url").write_text(wb.url)
        for i, model in enumerate(["update6"] if rerun else ["base", "update6"]):
            for row in manifest["scenes"]:
                idx = i * 30 + row["episode"]
                if idx <= wb.step:
                    continue
                file = folder / model / f"ep-{row['episode']}" / "result.json"
                while not file.exists():
                    time.sleep(5)
                r = read(file)
                assert r["layout"] == row and r["model"] == model
                data = {
                    model + "/" + k: r[k]
                    for k in (
                        "count",
                        "success",
                        "strict_success",
                        "placement_rate",
                        "sim_seconds",
                        "wall_seconds",
                        "temporal_reward",
                        "box_touch_ticks",
                        "both_hands_ticks",
                        "arm_stop",
                        "completion_s",
                    )
                    if r[k] is not None
                }
                data.update({"episode": row["episode"], "suite": row["suite"], "seed": row["seed"], "model": model})
                while read(folder / "summary.json")[model]["all"]["n"] < row["episode"]:
                    time.sleep(1)
                stats = read(folder / "summary.json")[model]["all"]
                data.update({model + "/running_" + k: v for k, v in stats.items() if v is not None})
                wb.log(data, step=idx - 1)
                print(idx, model, row["id"], flush=True)
        for model in ["base", "update6"]:
            for key, stats in read(folder / "summary.json")[model]["suites"].items():
                wb.summary[f"{model}/suite_{key}"] = stats
        wb.summary["paired"] = read(folder / "summary.json")["paired"]
        wb.save(str(folder / "paired.csv"), base_path=str(folder), policy="now")
        wb.save(str(folder / "summary.json"), base_path=str(folder), policy="now")


if __name__ == "__main__":
    run()

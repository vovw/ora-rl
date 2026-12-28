"""Export only numerical smoke-test telemetry for the LAN viewer, no raw logs."""

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

logs = Path("/root/ora-logs")
run = Path("/opt/ora-runs/smoke")
iteration = run / "iter-0000"
summary = json.loads((iteration / "rollout_summary.json").read_text())
gpu = []
for row in csv.reader((logs / "gpu.csv").open()):
    if len(row) != 4:
        continue
    t = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
    gpu.append([round(t, 2), round(float(row[1]) / 1024, 2), int(row[2]), round(float(row[3]))])
episodes = []
for ep in sorted(summary["episodes"], key=lambda e: e["ep_idx"]):
    episodes.append([ep["reward"], ep["num_chunks"], ep["elapsed_seconds"], ep["num_policy_tokens"]])
events = {}
for row in csv.DictReader((logs / "progress.csv").open()):
    events.setdefault(row["trace"], []).append([float(row["sim_seconds"]), float(row["reward"])])
series = [events[ep["metrics"]["trace"]] for ep in sorted(summary["episodes"], key=lambda e: e["ep_idx"])]
exitfile = logs / "smoke.exit"
end = exitfile.stat().st_mtime if exitfile.exists() else time.time()
status = ("Finished" if exitfile.read_text().strip() == "0" else "Failed") if exitfile.exists() else "GRPO update"
metrics = {}
if (run / "metrics.jsonl").is_file():
    metrics = {
        k: v
        for k, v in json.loads((run / "metrics.jsonl").read_text().splitlines()[-1]).items()
        if isinstance(v, (int, float))
    }
print(
    json.dumps(
        dict(
            episodes=episodes,
            series=series,
            rollout=summary["wall_seconds"],
            gpu=gpu,
            status=status,
            metrics=metrics,
            time=end,
            update_start=(iteration / "rollout_summary.json").stat().st_mtime,
        ),
        allow_nan=False,
    )
)

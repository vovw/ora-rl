"""Export numerical run status and top previews. Never publish raw logs, credentials or weights."""
import base64
import csv
import json
import re
import time
from pathlib import Path


def export(run):
    cfg = json.loads((run / "config.json").read_text())
    status = run / "exit"
    now = status.stat().st_mtime if status.exists() else time.time()
    log = (run / "train.log").read_text(errors="replace")
    gpu = [r for r in csv.reader((run / "gpu.csv").open()) if len(r) == 4 and r[1].strip().isdigit()]
    records = {}
    if (run / "metrics.jsonl").exists():
        for line in (run / "metrics.jsonl").read_text().splitlines():
            rec = json.loads(line)
            records[rec["iter"]] = {k:v for k,v in rec.items() if isinstance(v,(float,int))}
    batches = []
    frames = {}
    pool = cfg["pool"]
    for folder in sorted(run.glob("iter-*")):
        i = int(folder.name.split("-")[1])
        rows = []
        summary = folder / "rollout_summary.json"
        segment = log.split(f"| {folder.name} /")[-1].split(f"| iter-{i+1:04d} /")[0]
        for attempt in range(2):
            for j in range(4):
                layout = pool[(i*4+j)%len(pool)]
                seed = layout["seed"]
                name = f"{seed}-{attempt}"
                source = folder / "live" / (name+".json")
                row = dict(scene=layout["scene"], seed=seed, attempt=attempt, status="queued")
                if source.exists():
                    row.update(json.loads(source.read_text()))
                    row.pop("trace",None)
                    image = source.with_suffix(".jpg")
                    if image.exists():
                        key = f"{i}-{name}"
                        row["image"] = key
                        if i not in records or i == len(records)-1:
                            frames[key] = base64.b64encode(image.read_bytes()).decode()
                rows.append(row)
        phase = "Collecting" if any(r["status"]!="queued" for r in rows) else "Starting stations and policy"
        if summary.exists():
            phase = "GRPO preparation"
            phases = re.findall(r"\[grpo\] ((?:reference|backward epoch \d+) \d+/\d+)",segment)
            if phases:
                phase = phases[-1] + " complete"
            if "[grpo] Optimizer step" in segment:
                phase = "Saving weights"
        if i in records:
            phase = "Skipped · no gradient" if records[i]["skipped_update"] else "Updated"
        batches.append(dict(index=i, phase=phase, episodes=rows, record=records.get(i),
                            update_elapsed=round(now-summary.stat().st_mtime) if summary.exists() else None))
    state = "Running"
    if status.exists():
        state = {"0":"Completed","124":"Time cap"}.get(status.read_text().strip(),"Stopped · check run")
    return dict(start=cfg["start"], now=now, budget=cfg["budget"], state=state,
                steps=max(sum(r.get("optimizer_steps",0) for r in records.values()),log.count("[grpo] Optimizer step ")),
                wandb=(run/"wandb-ready").is_file(), batches=batches, frames=frames,
                vram=round(float(gpu[-1][1])/1024,1) if gpu else 0,
                peak=round(max((float(r[1]) for r in gpu),default=0)/1024,1),
                util=int(gpu[-1][2]) if gpu else 0)


if __name__ == "__main__":
    print(json.dumps(export(Path.cwd()), allow_nan=False))

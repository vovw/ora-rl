"""Publish local, read-only replays for a YAM Modal job. Run with the Modal CLI Python."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import modal


def download_iteration(run, tag, root, evaluated, updated):
    volume = modal.Volume.from_name("ora-outputs")
    folder = root / tag
    (folder / "traces").mkdir(parents=True, exist_ok=True)

    def fetch(name):
        path = folder / name
        if not path.exists():
            data = b"".join(volume.read_file(f"rl/{run}/{tag}/{name}"))
            temp = path.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(path)
        return path

    if updated:
        fetch("grpo_metrics.json")
    for stage in ["rollout", "eval"] if evaluated else ["rollout"]:
        episodes = json.loads(fetch(f"{stage}_summary.json").read_text())["episodes"]
        for ep in episodes:
            if trace := ep["metrics"].get("trace"):
                fetch("traces/" + Path(trace).name)
    subprocess.run(["envs/abc-sim/.venv/bin/python", "-m", "scripts.real2sim.grpo_viewer", str(folder)], check=True)
    if updated:
        (folder / ".complete").touch()


def publish(root, text):
    rows = {}
    status = "Initializing"
    for line in text.splitlines():
        phase = re.search(r"\(iter-(\d+):(rollout|eval|grpo)\)", line)
        if phase:
            label = dict(rollout="Collecting rollouts", eval="Evaluating", grpo="Updating LoRA")[phase[2]]
            status = f"Batch {int(phase[1]) + 1} · {label}"
        match = re.search(r"\[train\] (iter-\d+) (?:rollout )?summary: (\{.*\})", line)
        if match:
            rows[match[1]] = json.loads(match[2])
    finished = "App completed." in text or "GRPO Training Complete" in text
    if finished:
        status = "Finished"
    elif "Stopping app - uncaught" in text or "Traceback (most recent call last)" in text:
        status = "Check Modal logs"
    if "local entrypoint in detached mode" in text and "iter-0006:" not in text and status == "Initializing":
        status = "Starting trainer"
    links = []
    pending = []
    for tag, row in rows.items():
        batch = int(tag.split("-")[1]) + 1
        ready = (root / tag / "index.html").exists()
        updated = "skipped_update" in row
        video = f'<a href="{tag}/">Watch videos</a>' if ready else "Preparing videos"
        if not ready or (updated and not (root / tag / ".complete").exists()):
            pending.append((tag, "eval_mean_reward" in row, updated))
        ev = f"{row['eval_success_rate']:.0%}" if "eval_success_rate" in row else "—"
        grad = str(row.get("grad_norm", "—"))
        links.append(
            f"<tr><td>{batch}</td><td>{row['mean_reward']:.3f}</td><td>{row['success_rate']:.0%}</td>"
            f"<td>{grad}</td><td>{ev}</td><td>{video}</td></tr>"
        )
    if not links:
        links.append('<tr><td colspan="6">Results will appear after the first eight rollouts.</td></tr>')
    url = re.search(r"https://modal.com/apps/[\w/-]+", text)
    link = f'<a href="{url[0]}">Modal logs ↗</a>' if url else ""
    refresh = "" if finished and not pending else '<meta http-equiv="refresh" content="30">'
    description = (
        "Batches 1–6 used eight attempts each. From Batch 7, each update uses four 30-second attempts."
        if "--resume" in text or "Resuming run" in text
        else "Each batch uses eight 30-second attempts."
    )
    page = f"""<!doctype html><html lang=en><meta charset=utf-8>{refresh}
<meta name=viewport content="width=device-width,initial-scale=1"><title>Ora · YAM training</title>
<style>body{{background:#101418;color:#edf3ff;font:16px/1.6 system-ui;max-width:1040px;margin:6vh auto;padding:0 20px}}
a,strong{{color:#80e6ce}}small,p{{color:#b0c1d2}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:12px;border-bottom:1px solid #33404c}}div{{overflow:auto}}h1{{margin-bottom:2px}}</style>
<small>ORA / YAM · H100 · 32K · {link}</small><h1>Two-bottle GRPO</h1>
<p>Stand both bottles upright in the cardboard box, one at a time.</p>
<strong>{status}</strong><div><table><thead><tr><th>Batch</th><th>Mean reward</th><th>Success</th>
<th>Gradient norm</th><th>Eval success</th><th>Replays</th></tr></thead>
<tbody>{"".join(links)}</tbody></table></div>
<p>{description} Each batch uses a new scene.
Evaluation runs for up to 45 seconds on seeds 101 and 102. Success requires both bottles to stay upright
in the box for one second after release. Reward includes partial progress.</p></html>"""
    temp = root / "index.tmp"
    temp.write_text(page)
    temp.replace(root / "index.html")
    return finished, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=str)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    run = args.run
    if not re.fullmatch(r"yam2-grpo-[0-9-]+", run):
        parser.error("Expected a timestamped YAM training run")
    root = Path("outputs/home-fit/episode1") / run
    root.mkdir(parents=True, exist_ok=True)
    log = args.log or Path("logs/grpo") / (run + ".log")
    while True:
        finished, pending = publish(root, log.read_text(errors="replace"))
        if finished and not pending:
            return
        for tag, evaluated, updated in pending:
            try:
                download_iteration(run, tag, root, evaluated, updated)
            except Exception as exc:
                print("Retrying", tag, exc, flush=True)
        if pending:
            publish(root, log.read_text(errors="replace"))
        time.sleep(30)


if __name__ == "__main__":
    main()

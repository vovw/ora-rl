"""Follow the Modal cube_trial log and render committed episodes on the local viewer."""
import argparse
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from scripts.real2sim.cube_prompts import PROMPTS


def download(ep):
    ep.mkdir(exist_ok=True)
    for name in ("trace.npz", "result.json"):
        dest = ep / name
        if dest.exists():
            continue
        temp = dest.with_suffix(".part")
        temp.unlink(missing_ok=True)
        subprocess.run(["modal", "volume", "get", "ora-outputs",
                        f"/evals/{ep.parent.name}/{ep.name}/{name}", str(temp)], check=True, timeout=60)
        temp.replace(dest)
    subprocess.run([sys.executable, "-m", "scripts.real2sim.cube_review", str(ep)], check=True)


def page(root, log, done, count):
    rows, results, pending = [], [], []
    parts = re.split(r"(?m)^Episode \d+/\d+", log)
    for i, prompt in enumerate(PROMPTS[:count], 1):
        ep = root / f"ep-{i:02}"
        info = parts[i] if i < len(parts) else ""
        stats = re.findall(r"Chunk (\d+) sim ([\d.]+)s reward ([\d.]+)", info)
        if (ep / "index.html").is_file():
            r = json.loads((ep / "result.json").read_text())
            results.append(r)
            status = f'<a href="{ep.name}/">Watch replay</a> · {r["sim_seconds"]:.1f}s · {html.escape(r["stop"])}'
            reward = r["reward"]
        else:
            status, reward = "Waiting", None
            if stats:
                _, seconds, val = stats[-1]
                status, reward = f"Running · {seconds}s", float(val)
            if "'task': 'yam_cube_stack'" in info or (ep / "trace.npz").exists():
                pending.append(ep)
                status = "Preparing replay"
            elif done:
                status = "Stopped"
        score = "—" if reward is None else f"{reward:.3f}"
        rows.append(f"<tr><td>{i:02}</td><td>{html.escape(prompt)}</td><td>{score}</td><td>{status}</td></tr>")
    refresh = '' if done and not pending else '<meta http-equiv="refresh" content="15">'
    tot = len(results)
    summary = f"{tot}/{count} replays · {sum(x['success'] for x in results)} successful"
    if tot:
        summary += f" · Mean reward {sum(x['reward'] for x in results) / tot:.3f}"
        for group in ("alphabet", "position"):
            subset = [r for r in results if r.get("goal", "alphabet") == group]
            if subset:
                summary += f"<br>{group.title()} · {sum(r['success'] for r in subset)}/{len(subset)} successes · mean reward {sum(r['reward'] for r in subset)/len(subset):.3f}"
    elif not done and len(parts) == 1:
        summary += " · Starting Ora"
    page_text = f"""<!doctype html><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Ora · Cube stacking</title>
<style>body{{background:#101919;color:#eff6f3;font:16px/1.5 system-ui;max-width:1050px;margin:4% auto;padding:0 3%}}
table{{border-collapse:collapse}}td,th{{padding:13px 8px;text-align:left;border-bottom:1px solid #385050}}
td:last-child{{min-width:130px}}a,h2{{color:#93e7c3}}small{{color:#b7c7c7}}</style>
<small>BASE ORA / FP8 · MODAL · 65,536 TOKENS</small><h1>Cube stacking</h1>
<h2>{summary}</h2><p>Episodes 2, 6 and 9 use only positions (middle → left → right from bottom to top). The other seven target A → F → T. Same scene and seed, fresh context for each prompt.
Up to 45 simulated seconds per attempt. Scores include partial progress.</p>
<table><tr><th>#</th><th>Prompt</th><th>Reward</th><th>Status</th></tr>{''.join(rows)}</table>"""
    tmp = root / "index.part"
    tmp.write_text(page_text)
    tmp.replace(root / "index.html")
    return pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--episodes", type=int, default=10, choices=(5, 10))
    a = parser.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    while True:
        log = a.log.read_text(errors="replace")
        done = "App completed." in log or a.log.with_suffix(".status").exists()
        queue = page(a.root, log, done, a.episodes)
        if queue:
            try:
                download(queue[0])
                continue
            except subprocess.SubprocessError as exc:
                print(exc, flush=True)
        elif done:
            break
        time.sleep(12)

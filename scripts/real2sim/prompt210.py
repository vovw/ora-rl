"""Seven matched batches of base Ora inference on the V5 Tropicana station."""

import argparse
import asyncio
import csv
import html
import io
import json
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from websockets.exceptions import WebSocketException

from scripts.real2sim.bottle_sweep import (
    PRESETS,
    SCORES,
    GuardedTropicanaSweep,
    StreamingPolicyClient,
    ZonedTropicanaSweep,
    atomic,
    episode,
    publish,
)

PROMPTS = (
    (
        "Put the two juice bottles upright in the box. Left hand to the left half, right hand to the"
        " right half. Move one hand at a time."
    ),
    (
        "Pick up both Tropicana juice bottles and place them upright inside the cardboard box, one at a"
        " time. Use the left arm for the left bottle and the right arm for the right bottle. Keep each"
        " bottle upright while transporting it. Place them gently side by side without disturbing the"
        " other bottle. Fully release each bottle and withdraw the gripper before proceeding to the"
        " next. Avoid crossing arms or knocking over the bottles."
    ),
    (
        "Pack both juice bottles upright in the cardboard box. Work with one arm at a time and keep the"
        " other arm still. The left hand handles the left bottle and the right hand handles the right"
        " bottle. Keep each bottle vertical until it rests on the bottom. Release it gently and pull the"
        " hand clear before switching arms. Keep the arms on their own sides."
    ),
    (
        "Stand both Tropicana bottles side by side inside the cardboard box. Use the hand on the same"
        " side as each bottle and keep the arms apart. Carry one bottle at a time upright. Wait until"
        " the box supports it before letting go. Withdraw the gripper without tipping the bottle. Leave"
        " the first bottle standing as you place the second."
    ),
    (
        "Start with the right arm. Place the right juice bottle upright inside the cardboard box on the"
        " right. Release it and move the right hand clear. Then use the left arm to stand the left"
        " bottle beside it on the left. Keep both bottles upright during transport, keep the arms apart"
        " and withdraw gently after releasing each bottle."
    ),
    (
        "Start with the left arm. Place the left juice bottle upright inside the cardboard box on the"
        " left. Release it and move the left hand clear. Then use the right arm to stand the right"
        " bottle beside it on the right. Keep both bottles upright during transport, keep the arms apart"
        " and withdraw gently after releasing each bottle."
    ),
    (
        "Finish with both Tropicana juice bottles standing freely inside the cardboard box and both"
        " grippers clear. Move one bottle at a time, using the left arm for the left bottle and the"
        " right arm for the right bottle. Keep the bottles upright and the arms on their own sides. Set"
        " each bottle down gently, release fully and withdraw without disturbing either bottle or moving"
        " the box."
    ),
)
SEEDS = range(2000, 2030)
ROOT = Path("outputs/tropicana50/prompts210")
URL = "ws://127.0.0.1:18227"
RANK = ("mean_shaped", "success_rate", "mean_sparse", "mean_penalized")


def save(path, data):
    atomic(path, json.dumps(data, indent=2, allow_nan=False).encode())


def table(path, rows):
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic(path, buf.getvalue().encode())


def summarize(batch, prompt, rows):
    n = len(rows)
    stops = Counter(r["stop"] for r in rows)
    wins = sum(r["success"] for r in rows)
    return dict(
        batch=batch,
        prompt=prompt,
        completed=n,
        wins=wins,
        success_rate=wins / n if n else None,
        **{"mean_" + k: round(sum(r[k] for r in rows) / n, 10) if n else None for k in SCORES},
        zone_stops=stops["placement_zone"],
        clearance_stops=stops["arm_clearance"],
        wall_s=round(sum(r["wall"] for r in rows), 2),
    )


def report(root, batches, all_rows, status, active):
    finished = [b for b in batches if b["completed"] == len(SEEDS)]
    winner = None
    if finished:
        winner = max(finished, key=lambda b: tuple(b[k] for k in RANK))
        final = len(finished) == len(PROMPTS)
        best = dict(**winner, final=final, rank_by=RANK, folder=f"batch-{winner['batch']:02d}")
        save(root / "best.json", best)
        atomic(root / "best_prompt.txt", (winner["prompt"] + "\n").encode())
        if final:
            # Preserve a self-contained winning batch alongside all seven original batches.
            dest = root / "best_batch"
            if not dest.exists():
                shutil.copytree(root / best["folder"], root / ".winning", dirs_exist_ok=True)
                (root / ".winning").rename(dest)
            save(dest / "selection.json", best)
    table(root / "scores.csv", all_rows)
    table(root / "leaderboard.csv", batches)
    save(
        root / "summary.json",
        dict(
            status=status,
            active=active,
            total=len(PROMPTS) * len(SEEDS),
            completed=len(all_rows),
            batches=batches,
            best=winner,
            rank_by=RANK,
        ),
    )


async def connect():
    async with asyncio.timeout(20):
        async with StreamingPolicyClient(URL, robot_id="sim-bottles") as client:
            if [client.hello[k] for k in ("state_dim", "action_dim", "action_horizon", "max_context_tokens")] != [
                20,
                20,
                5,
                65536,
            ]:
                raise RuntimeError("Unexpected Ora policy dimensions or context")


class ClearanceOnlySweep(GuardedTropicanaSweep):
    """Preserve V5 starting layouts while allowing centerline crossings."""

    separate_sides = True


async def run(clearance_only=False):
    station = ClearanceOnlySweep if clearance_only else ZonedTropicanaSweep
    root = ROOT.with_name("prompts210-v6") if clearance_only else ROOT
    root.mkdir(parents=True, exist_ok=True)
    assert len(set(PROMPTS)) == 7
    layout = json.loads((root.parent / "v5/layouts.json").read_text())[: len(SEEDS)]
    cfg = dict(
        prompts=list(PROMPTS),
        seeds=list(SEEDS),
        station="Tropicana V6" if clearance_only else "Tropicana V5",
        policy_seed=42,
        model="ora-fp8-main",
        context_tokens=65536,
        fresh_session=True,
        sampling=PRESETS["real"]["decode"],
        max_chunks=270,
        clearance_m=station.clearance,
        rank_by=list(RANK),
        layouts=layout,
    )
    if clearance_only:
        cfg.update(placement_zone=False)
    if (root / "config.json").exists() and json.loads((root / "config.json").read_text()) != cfg:
        raise RuntimeError("Configuration changed. Use a new output folder.")
    save(root / "config.json", cfg)
    batches = [summarize(i, p, []) for i, p in enumerate(PROMPTS, 1)]
    all_rows = []
    template = Path(__file__).with_name("bottle_sweep.html").read_text()
    st = station(SimpleNamespace(seed=SEEDS.start, task=None))
    active = 1
    try:
        for active, prompt in enumerate(PROMPTS, 1):
            out = root / f"batch-{active:02d}"
            out.mkdir(exist_ok=True)
            args = SimpleNamespace(out=out, url=URL, seeds=SEEDS, zoned=not clearance_only, guarded=clearance_only)
            st.prompt = prompt
            save(out / "config.json", dict(cfg, prompts=[prompt], batch=active, prompt=prompt))
            page = (
                template.replace("100 LAYOUTS", f"PROMPT {active} · 30 LAYOUTS")
                .replace("all 100 starting", "all 30 starting")
                .replace("0 / 100 saved", "0 / 30 saved")
                .replace('max="100"', 'max="30"')
            )
            page = page.replace("Stand both bottles upright in the cardboard box, one at a time.", html.escape(prompt))
            page = page.replace("<main>", '<a href="../">All prompts</a><main>')
            atomic(out / "index.html", page.encode())
            shutil.copyfile(root / "layouts.jpg", out / "layouts.jpg")
            rows = []
            for seed in SEEDS:
                folder = out / str(seed)
                folder.mkdir(exist_ok=True)
                result = folder / "result.json"
                if result.exists() and all(
                    (folder / f).is_file() and (folder / f).stat().st_size for f in ["rollout.mp4", "trace.npz"]
                ):
                    row = json.loads(result.read_text())
                    assert row["seed"] == seed
                else:
                    report(root, batches, all_rows, "Running", active)
                    for attempt in range(1, 61):
                        st.reset(seed, None)
                        assert dict(seed=seed, **st.layout) == layout[seed - SEEDS.start]
                        st.check_distance(st.sim.data)
                        try:
                            if not rows or attempt > 1:
                                await connect()
                            row = await episode(args, st, rows, folder)
                            break
                        except (OSError, WebSocketException) as exc:
                            if not isinstance(exc, (ConnectionError, TimeoutError, WebSocketException)):
                                raise
                            status = f"Retry {attempt} · {type(exc).__name__}"
                            print(status, seed)
                            publish(args, rows, status, seed=seed)
                            report(root, batches, all_rows, status, active)
                            if attempt == 60:
                                raise
                            await asyncio.sleep(min(60, 5 * attempt))
                rows.append(row)
                all_rows.append(dict(batch=active, prompt=prompt, **row))
                table(out / "scores.csv", rows)
                batches[active - 1] = summarize(active, prompt, rows)
                publish(args, rows, "Complete" if len(rows) == len(SEEDS) else "Saved")
                report(root, batches, all_rows, "Running", active)
                print(
                    f"Saved {len(all_rows)}/210 | batch {active} seed {seed} {row['stop']} "
                    f"shaped {row['shaped']} mean {batches[active - 1]['mean_shaped']:.4f}"
                )
            print("Completed batch", batches[active - 1])
        report(root, batches, all_rows, "Complete", active)
        print((root / "best.json").read_text())
    except BaseException as exc:
        report(root, batches, all_rows, "Stopped " + type(exc).__name__, active)
        raise
    finally:
        st.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clearance-only", action="store_true")
    asyncio.run(run(parser.parse_args().clearance_only))

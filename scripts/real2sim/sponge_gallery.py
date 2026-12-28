"""Build read-only SpongeRL gallery metadata and a scaled spawn chart from saved poses."""

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
PUB = OUT / "sponge-gallery"
BATCHES = [
    ("fixed60", "sponge-fixed-51-60-20261226", "Fixed box + recovery"),
    ("stable50", "sponge-stable-41-50-20261226", "Stabilized · new starts"),
    ("stable", "sponge-stable-31-35-20261226", "Stabilized · matched"),
    ("recovery", "sponge-boxfix-progress-20261226", "Revised recovery"),
    ("boxfix", "sponge-boxfix-20261226", "Initial recovery"),
    ("batch40", "sponge-ora-31-40-20261226", "Original · 31–40"),
    ("randomized", "sponge-ora-20-20261226", "Original · 11–30"),
    ("inference", "sponge-ora-10-20261225", "Original · 1–10"),
    ("hardware", "sponge", "Hardware commands"),
]
COLORS = ["#137c74", "#235bc1", "#9b3fa8", "#c03b20"]


def chart(layouts, starts):
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1080" viewBox="0 0 1600 1080">
    <rect width="1600" height="1080" fill="#f4f6f4"/>
    <style>text{font-family:Arial,sans-serif;fill:#19353a;font-size:21px}.h{font-size:39px;font-weight:bold}.sub{font-size:19px}.label{font-size:22px;font-weight:bold}.tiny{font-size:17px}</style>
    <text x="50" y="59" class="h">SpongeRL  /  Ball and box spawn locations</text>
    <text x="50" y="99">Top view · far edge above, arms below ·
    60 distinct starts, grouped by measured layout · all distances in mm</text>"""
    ]
    for i, c in enumerate(COLORS):
        x = 50 + i * 140
        parts.append(
            f'<rect x="{x}" y="129" width="24" height="24" '
            f'fill="{c}" fill-opacity=".13" stroke="{c}" stroke-width="3"/>'
            f'<text x="{x + 36}" y="149">Ball {i + 1}</text>'
        )
    parts.append("""<rect x="644" y="129" width="36" height="24" fill="#edcca0" stroke="#9b5a20" stroke-width="2"/>
    <text x="692" y="149">Box footprint</text>
    <circle cx="934" cy="141" r="5" fill="#19353a"/><text x="950" y="149">Recorded start</text>
    <path d="M1190 141h66m-66 -7v14m66 -14v14" stroke="#19353a" stroke-width="3"/>
    <text x="1315" y="149">100 mm</text>""")
    for k, layout in enumerate(layouts):
        tx = 40 + (k % 2) * 770
        ty = 184 + (k // 2) * 284
        parts.append(f'<g transform="translate({tx},{ty})"><rect width="750" height="266" rx="13" fill="white"/>')
        bx, by, yaw = layout["box_xy_yaw"]
        parts.append(
            f'<text class="label" x="20" y="31">Layout {k + 1}</text>'
            f'<text x="165" y="30" class="sub">'
            f"Box center ({bx * 1000:.0f}, {by * 1000:.0f}) · yaw {math.degrees(yaw):+.1f}°</text>"
        )
        parts.append('<rect x="15" y="43" width="720" height="210" fill="#eef3f1"/>')
        parts.append('<g transform="translate(375,604) scale(.66)">')
        for y in range(-400, 401, 100):
            parts.append(f'<path d="M{y} -850V-532" stroke="#d9e4df"/>')
        for x in [600, 700, 800]:
            parts.append(f'<path d="M-545 -{x}h1090" stroke="#d9e4df"/>')
        parts.append(
            f'<g transform="translate({-by * 1000},{-bx * 1000}) rotate({-math.degrees(yaw)})">'
            f'<rect x="-90" y="-126.5" width="180" height="253" fill="#edcca0" stroke="#955820" stroke-width="3"/>'
            f'<path d="M-10 0h20M0 -10v20" stroke="#955820" stroke-width="2"/></g>'
        )
        for i, (x, y) in enumerate(layout["balls_xy"]):
            c = COLORS[i]
            hi = min(802, x * 1000 + 32)
            parts.append(
                f'<rect x="{-1000 * y - 32}" y="{-hi}" width="64" height="{hi - 1000 * x + 32}" '
                f'fill="{c}" fill-opacity=".11" stroke="{c}" stroke-width="3"/>'
            )
            for seed, coords in starts.items():
                if seed % 5 == k:
                    px, py = coords[i]
                    parts.append(
                        f'<circle cx="{-1000 * py}" cy="{-1000 * px}" r="4.2" '
                        f'fill="{c}" stroke="white" stroke-width=".7">'
                        f"<title>Seed {seed} · Ball {i + 1}</title></circle>"
                    )
        parts.append("</g></g>")
    parts.append("""<g transform="translate(810,752)"><rect width="750" height="266" rx="13" fill="#dfece7"/>
    <text x="25" y="38" class="label">Reading the rectangles</text>
    <text x="25" y="79">Colored outlines show ball center limits, not ball size.</text>
    <text x="25" y="111">Each center varies ±32 mm per axis, capped at X = 802.</text>
    <text x="25" y="143">Starts that touch another object are rejected.</text>
    <text x="25" y="175">Brown outlines show the 253 × 180 mm box at reset.</text>
    <text x="25" y="207">X increases toward the far edge. Y increases to the left.</text>
    <text x="25" y="239">Layout = (seed modulo 5) + 1. Each panel shows 12 starts.</text></g>
    <text x="42" y="1057" class="tiny">Workspace detail · MuJoCo world coordinates · 69 mm ball diameter ·
    repeated tests on the same seed counted once</text></svg>""")
    return "".join(parts)


def build():
    PUB.mkdir(exist_ok=True)
    layouts = json.loads((ROOT / "ora_sim/ora_sponge_scene/starts.json").read_text())
    rows = []
    starts = {}
    for group, name, label in BATCHES:
        folder = OUT / name
        link = PUB / group
        if not link.exists():
            link.symlink_to(folder, target_is_directory=True)
        results = json.loads((folder / "results.json").read_text())
        for r in results:
            ep = r["episode"]
            seed = r["seed"]
            path = folder / f"ep-{ep}"
            assert all((path / f"{cam}.mp4").is_file() for cam in ["cameras", "top", "left_wrist", "right_wrist"])
            with np.load(path / "trace.npz") as a:
                q = a["qpos"][0]
            xy = q[23:].reshape(4, 7)[:, :2]
            layout = layouts[seed % 5]
            np.testing.assert_allclose(q[:2], layout["box_xy_yaw"][:2], atol=1e-7)
            assert np.max(abs(xy - layout["balls_xy"])) <= 0.0320001 and xy[:, 0].max() <= 0.802001
            if seed in starts:
                np.testing.assert_allclose(xy, starts[seed], atol=1e-7)
            starts[seed] = xy.tolist()
            rows.append(
                dict(
                    group=group,
                    label=label,
                    ep=ep,
                    seed=seed,
                    score=r["reward"],
                    count=r.get("count", r.get("final")),
                    stop=r.get("stop", "replay"),
                    seconds=round(r["frames"] / 30, 1),
                    retries=len(r.get("recoveries", [])),
                    contacts=r.get("box_touch_ticks"),
                )
            )
    assert set(starts) == set(range(60))
    (PUB / "spawn.svg").write_text(chart(layouts, starts))
    with (PUB / "spawn.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["seed", "layout", "box_x_mm", "box_y_mm", "yaw_deg"]
            + [f"ball_{i}_{axis}_mm" for i in range(1, 5) for axis in "xy"]
        )
        for seed, xy in sorted(starts.items()):
            x, y, yaw = layouts[seed % 5]["box_xy_yaw"]
            w.writerow(
                [
                    seed,
                    seed % 5 + 1,
                    round(x * 1000, 2),
                    round(y * 1000, 2),
                    round(math.degrees(yaw), 3),
                    *np.round(np.ravel(xy) * 1000, 2),
                ]
            )
    payload = dict(
        rows=rows,
        starts=starts,
        layouts=[dict(box=layout["box_xy_yaw"], balls=layout["balls_xy"]) for layout in layouts],
    )
    html = Path(__file__).with_name("sponge_gallery.html").read_text()
    (PUB / "index.html").write_text(html.replace("__DATA__", json.dumps(payload)))
    print(len(rows), "recordings", len(starts), "starts")


if __name__ == "__main__":
    build()

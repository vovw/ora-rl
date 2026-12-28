"""Combine saved SpongeRL renders into a 50/50 visibility review, one scene per seed."""

import csv
import json
import random
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs"


def build():
    out = ROOT / "sponge-mixed-starts"
    out.mkdir(exist_ok=True)
    folders = {"full": ROOT / "sponge-crop-starts", "original": ROOT / "sponge-marked-starts"}
    data = {k: json.loads((p / "scenes.json").read_text()) for k, p in folders.items()}
    assert data["full"]["marks"] == data["original"]["marks"]
    records = {k: {r["seed"]: r for r in d["scenes"]} for k, d in data.items()}
    assert records["full"].keys() == records["original"].keys() == set(range(100))
    eligible = [seed for seed, r in records["original"].items() if r["crop_centers"] < 4]
    selected = set(random.Random(42).sample(sorted(eligible), 50))
    rows = []
    files = []
    with (out / "coordinates.csv").open("w") as f:
        writer = csv.writer(f)
        for group, seeds in [("full", set(range(100)) - selected), ("original", selected)]:
            folder = folders[group]
            with (folder / "coordinates.csv").open() as source:
                header, *coords = list(csv.reader(source))
            if not rows:
                writer.writerow(header[:14] + ["group", "source_scene", "min_ball_edge_clearance_px"])
            lookup = {int(c[1]): c for c in coords}
            for seed in sorted(seeds):
                original = records[group][seed]
                index = len(rows) + 1
                r = dict(original, scene=index, source_scene=original["scene"], group=group)
                count = sum(160 <= x < 1120 and 180 <= y < 720 for x, y in r["pixels"])
                assert count == r["crop_centers"]
                if group == "full":
                    assert count == 4 and min(r["crop_gaps_px"]) >= 10
                else:
                    assert count < 4
                rows.append(r)
                writer.writerow(
                    [index, *lookup[seed][1:14], group, original["scene"], min(r.get("crop_gaps_px", [""]))]
                )
                dest = out / f"scene-{index:03d}"
                dest.mkdir(exist_ok=True)
                for view in ("full", "top", "left", "right", "thumb"):
                    name = view + ".jpg"
                    shutil.copyfile(folder / f"scene-{original['scene']:03d}" / name, dest / name)
                    if view != "thumb":
                        files.append(dest / name)
    payload = json.dumps(dict(marks=data["full"]["marks"], scenes=rows), indent=2)
    (out / "scenes.json").write_text(payload)
    template = Path(__file__).with_name("sponge_starts.html").read_text()
    (out / "index.html").write_text(template.replace("/*SCENE_DATA*/null", payload.replace("<", r"\u003c")))
    with zipfile.ZipFile(out / "starts.zip", "w") as z:
        for path in [out / "scenes.json", out / "coordinates.csv", *files]:
            z.write(path, path.relative_to(out))


if __name__ == "__main__":
    build()

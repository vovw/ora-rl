"""Build local, synchronized Batch 23 replays from Karma LeRobot v3 recordings."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

out = Path("outputs/home-fit/hardware")
out.mkdir(exist_ok=True, parents=True)
views = ["top", "left_wrist", "right_wrist"]


def encode(folder):
    manifest = json.loads((folder / "openpi_control_rollouts.json").read_text())
    labels = {e["episode_index"]: e for e in manifest["episodes"] if e["saved"]}
    rows = sorted([r for f in folder.glob("meta/episodes/*/*.parquet")
                   for r in pq.read_table(f).to_pylist()], key=lambda r: r["episode_index"])
    if not rows:
        return []
    stamp = folder.name.split("b23-")[1]
    fps = manifest["fps"]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "2"]
    for view in views:
        src, = folder.glob(f"videos/observation.images.{view}/*/*.mp4")
        cmd.extend(["-threads", "2", "-i", str(src)])
    layout = ("[1:v]scale=424:240[l];[2:v]scale=424:240[r];[l][r]vstack[w];"
              "[0:v][w]hstack")
    for title, x, y in [("OVERHEAD", 16, 16), ("LEFT WRIST", 862, 16), ("RIGHT WRIST", 862, 256)]:
        layout += (f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
                   f"text='{title}':x={x}:y={y}:fontsize=14:fontcolor=white:box=1:boxborderw=6:boxcolor=black@0.65")
    cmd.extend(["-filter_complex", layout, "-an", "-c:v", "libx264", "-threads", "3", "-preset",
                "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-bf", "0", "-sc_threshold", "0"])
    cuts = [r["dataset_from_index"] for r in rows[1:]]
    if cuts:
        cmd.extend(["-force_key_frames", "expr:" + "+".join(f"eq(n,{n})" for n in cuts),
                    "-segment_frames", ",".join(map(str, cuts))])
    else:
        cmd.extend(["-segment_time", "99999"])
    cmd.extend(["-f", "segment", "-reset_timestamps", "1", "-segment_format_options",
                "movflags=+faststart", str(out / (stamp + "-%02d.mp4"))])
    clips = []
    for i, r in enumerate(rows):
        assert i == r["episode_index"]
        for view in views:
            key = "videos/observation.images." + view
            assert round(r[key + "/from_timestamp"] * fps) == r["dataset_from_index"]
            assert round(r[key + "/to_timestamp"] * fps) == r["dataset_to_index"]
        e = labels.get(i, {})
        clips.append(dict(file=f"{stamp}-{i:02}.mp4", session=stamp, episode=i+1, frames=r["length"],
                          seconds=r["length"]/fps, prompt=r["tasks"][0], success=e.get("success"),
                          interrupted=e.get("aborted"), speed=manifest["speed"]))
    if not all((out / x["file"]).exists() for x in clips):
        subprocess.run(cmd, check=True)
    for x in clips:
        path = out / x["file"]
        count = subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=nb_frames",
                                         "-of","csv=p=0",str(path)])
        assert int(count) == x["frames"], (path, count, x["frames"])
    print(stamp, len(clips), "verified", flush=True)
    return clips


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        clips = [x for group in pool.map(encode, sorted(Path.home().glob("karma/rollouts/ora-grpo-b23-*"))) for x in group]
    (out / "episodes.json").write_text(json.dumps(clips, indent=2))
    template = Path(__file__).with_suffix(".html")
    if template.exists():
        (out / "index.html").write_text(template.read_text())

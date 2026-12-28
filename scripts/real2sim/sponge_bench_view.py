"""Read-only LAN viewer for SpongeBench-30. Only benchmark exports are served."""

import json
import os
from pathlib import Path

from aiohttp import web

HERE = Path(__file__).resolve()
ROOT = Path(os.environ.get("SPONGEBENCH_OUT", HERE.parents[2] / "outputs/spongebench-30-v1"))
SCENES = json.loads((ROOT / "scenes.json").read_text())["scenes"]
IDS = {r["id"] for r in SCENES}


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


async def index(req):
    page = HERE.with_suffix(".html").read_text()
    if ROOT.name == "spongebench-30-v2-fixed":
        page = page.replace("&nbsp; V1", "&nbsp; V2 · ANCHORED BOX · HARDWARE TIMING")
    elif ROOT.name == "spongebench-30-v2":
        page = page.replace("&nbsp; V1", "&nbsp; V2 · MOVABLE BOX · HARDWARE TIMING")
    if ROOT.parent.name == "traced":
        page = page.replace("three camera views at 6 Hz", "three camera views per request with recorded hardware delays")
        page = page.replace("<script>", "<script>const hasTraces=true;</script><script>", 1)
    return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-store"})


async def replays(req):
    return web.FileResponse(HERE.with_name("sponge_bench_replays.html"))


async def data(req):
    details = {}
    for key in ("base", "update6"):
        folder = ROOT / key
        results = {r["id"]: r for r in read(folder / "results.json")}
        progress = read(folder / "pending/progress.json")
        live = progress.get("layout", {}).get("id")
        if live and live not in results and progress["stop"] == "running":
            results[live] = progress
        details[key] = results
    return web.json_response(
        dict(rows=SCENES, results=details, stats=read(ROOT / "summary.json")), headers={"Cache-Control": "no-store"}
    )


async def file(req):
    path = req.path[1:]
    if path not in ("summary.json", "paired.csv", "scenes.json", "scenes.sha256", "starts.zip"):
        name = req.match_info["name"]
        if name not in IDS:
            raise web.HTTPNotFound()
    if not (ROOT / path).is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(ROOT / path, headers={"Cache-Control": "no-cache"})


app = web.Application()
app.router.add_get("/", index)
app.router.add_get("/replays", replays)
app.router.add_get("/data", data)
for filename in ("summary.json", "paired.csv", "scenes.json", "scenes.sha256", "starts.zip"):
    app.router.add_get("/" + filename, file)
app.router.add_get(r"/starts/{name:[A-H][1-6]}-{view:top|full|left|right}.jpg", file)
app.router.add_get(r"/{model:base|update6}/{name:[A-H][1-6]}.mp4", file)
app.router.add_get(r"/{model:base|update6}/{name:[A-H][1-6]}.jsonl", file)
app.router.add_get(r"/{model:base|update6}/{name:[A-H][1-6]}.part.jpg", file)
if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("SPONGEBENCH_PORT", "8089")))

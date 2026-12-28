"""Limited, versioned editor for spawn regions on the five raw D435 starting frames."""

import json
import secrets
import time
from pathlib import Path

from aiohttp import web


def valid_region(region):
    if not isinstance(region, dict) or set(region) != {"kind", "points"}:
        return False
    if region["kind"] not in ("balls", "left", "right", "box", "exclude"):
        return False
    points = region["points"]
    if not isinstance(points, list) or len(points) != 4:
        return False
    for p in points:
        if not isinstance(p, list) or len(p) != 2 or not all(type(v) is int for v in p):
            return False
        if not (0 <= p[0] < 1280 and 0 <= p[1] < 720):
            return False
    turns = []
    for i, (x, y) in enumerate(points):
        a, b = points[(i + 1) % 4]
        c, d = points[(i + 2) % 4]
        turns.append((a - x) * (d - y) - (b - y) * (c - x))
    return min(turns) > 0 or max(turns) < 0


def register(app, folder):
    keypath = folder / ".editor-key"
    if not keypath.is_file():
        return
    key = keypath.read_text().strip()
    if len(key) < 24:
        raise ValueError("Invalid editor key")
    storage = folder / "annotations"
    storage.mkdir(exist_ok=True, mode=0o700)

    async def page(request):
        return web.FileResponse(Path(__file__).with_suffix(".html"), headers={"Cache-Control": "no-store"})

    async def data(request):
        if not secrets.compare_digest(request.headers.get("X-Marker-Key", "").encode(), key.encode()):
            raise web.HTTPForbidden()
        episode = int(request.match_info["episode"])
        out = storage / f"ep-{episode}.json"
        if request.method == "POST":
            if request.content_type != "application/json":
                raise web.HTTPUnsupportedMediaType()
            try:
                content = await request.json()
            except (ValueError, UnicodeError):
                raise web.HTTPBadRequest() from None
            regions = content.get("regions") if isinstance(content, dict) else None
            if not isinstance(regions, list) or len(regions) > 24 or not all(map(valid_region, regions)):
                raise web.HTTPBadRequest()
            payload = dict(
                episode=episode,
                image=f"hardware/ep-{episode}/full-real.jpg",
                size=[1280, 720],
                coordinates="D435 raw pixels, origin top left, x right, y down",
                regions=regions,
            )
            if out.exists():
                (storage / f"ep-{episode}-{time.time_ns()}.json").write_bytes(out.read_bytes())
            temp = out.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, indent=2))
            temp.replace(out)
        return web.json_response(
            json.loads(out.read_text()) if out.exists() else {"regions": []}, headers={"Cache-Control": "no-store"}
        )

    app.router.add_get("/mark/", page)
    app.router.add_get(r"/mark/data/{episode:[1-5]}", data)
    app.router.add_post(r"/mark/data/{episode:[1-5]}", data)

"""SpongeRL viewer with optional authenticated spawn annotation."""

import argparse
from pathlib import Path

from aiohttp import web

if __package__:
    from .sponge_mark import register
else:
    from sponge_mark import register


def serve(folder, host, port):
    async def page(request):
        return web.FileResponse(folder / "index.html", headers={"Cache-Control": "no-cache"})

    async def media(request):
        root = folder
        rel = request.path.lstrip("/")
        section, _, filename = rel.partition("/")
        if section in (
            "inference",
            "randomized",
            "batch40",
            "stable",
            "stable50",
            "boxfix",
            "recovery",
            "fixed60",
            "hardware",
            "starts",
            "grpo",
        ):
            root = (folder / section).resolve()
            rel = filename or "index.html"
        path = root / rel
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    app = web.Application()
    register(app, folder)
    app.router.add_get("/", page)
    app.router.add_get("/index.html", page)
    app.router.add_get("/results.json", media)
    app.router.add_get("/spawn.svg", media)
    app.router.add_get("/spawn.png", media)
    app.router.add_get("/spawn.csv", media)
    app.router.add_get(r"/{episode:ep-[1-5]}/{file:[a-z_-]+\.(?:jpg|mp4)}", media)
    for section in (
        "inference",
        "randomized",
        "batch40",
        "stable",
        "stable50",
        "boxfix",
        "recovery",
        "fixed60",
        "hardware",
    ):
        for filename in ("", "results.json", "summary.csv", "progress.json", "layouts.csv", "oscillation.html"):
            app.router.add_get(f"/{section}/{filename}", media)
        app.router.add_get("/" + section + r"/{episode:ep-[0-9]+}/{file:[a-z_-]+\.(?:jpg|mp4)}", media)
    app.router.add_get(r"/{trial:boxfix|recovery}/{episode:ep-[0-9]+}/result.json", media)
    for filename in ("", "scenes.json", "coordinates.csv", "starts.zip"):
        app.router.add_get("/starts/" + filename, media)
    app.router.add_get(r"/starts/{scene:scene-[0-9]+}/{view:full|top|left|right|thumb}.jpg", media)
    app.router.add_get("/grpo/", media)
    app.router.add_get("/grpo/metrics.json", media)
    web.run_app(app, host=host, port=port)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    serve(args.folder.resolve(), args.host, args.port)

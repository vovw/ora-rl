"""Download the pinned I2RT YAM Box model into the local asset cache."""

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "i2rt_assets.json").read_text())
CACHE = HERE.parents[1] / ".cache/i2rt" / MANIFEST["revision"]


def digest(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def fetch(item):
    path, sha = item
    target = CACHE / Path(path).name
    if target.exists() and digest(target.read_bytes()) == sha:
        return
    urls = [
        f"https://api.github.com/repos/i2rt-robotics/i2rt/git/blobs/{sha}",
        f"https://raw.githubusercontent.com/i2rt-robotics/i2rt/{MANIFEST['revision']}/{path}",
    ]
    for url in urls:
        try:
            with urlopen(url, timeout=30) as r:
                data = r.read()
            if "api.github" in url:
                data = base64.b64decode(json.loads(data)["content"])
            if digest(data) != sha:
                raise ValueError(f"Asset hash mismatch for {path}")
            target.write_bytes(data)
            print("Verified", target.name, flush=True)
            return
        except (OSError, ValueError) as err:
            print(target.name, err, flush=True)
    raise RuntimeError(f"Unable to fetch {path}")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, MANIFEST["files"].items()))

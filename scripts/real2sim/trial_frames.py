"""Extract the first recording row of each Karma demonstration."""

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from ora.robot.poses import BOTTLE_DEMO_Q
from scripts.real2sim.collect import BASE, VIEWS


def extract(root):
    out = BASE / "starts" / root.name
    out.mkdir(exist_ok=True, parents=True)
    rows = pq.read_table(root / "data").sort_by("index")
    episodes = pq.read_table(root / "meta/episodes").sort_by("episode_index").to_pylist()
    q = []
    files = {}
    for ep in episodes:
        i = ep["episode_index"]
        start = ep["dataset_from_index"]
        assert i == len(q) and rows["frame_index"][start].as_py() == 0
        q.append(rows["observation.state"][start].as_py())
        print(i + 1, np.round(np.degrees(np.array(q[-1]) - BOTTLE_DEMO_Q), 1), flush=True)
        for role, name in VIEWS.items():
            key = f"videos/observation.images.{role}"
            path = root / key / f"chunk-{ep[key + '/chunk_index']:03}" / f"file-{ep[key + '/file_index']:03}.mp4"
            files.setdefault(path, {})[round(ep[key + "/from_timestamp"] * 30)] = (i, name)
    np.save(out / "q.npy", q)
    for path, indices in files.items():
        with av.open(str(path)) as v:
            stream = v.streams.video[0]
            stream.thread_type = "AUTO"
            for idx, (i, name) in indices.items():
                v.seek(round(idx / 30 / stream.time_base), stream=stream)
                for f in v.decode(stream):
                    if round(f.time * 30) < idx:
                        continue
                    assert round(f.time * 30) == idx
                    img = f.to_ndarray(format="bgr24")
                    if name == "top":
                        cv2.imwrite(str(out / f"{i}-full.png"), img)
                    img = (
                        img[180:, 160:1120]
                        if name == "top"
                        else cv2.resize(img, (640, 360), interpolation=cv2.INTER_LINEAR)
                    )
                    assert cv2.imwrite(str(out / f"{i}-{name}.png"), img)
                    break
                else:
                    raise RuntimeError(path)


if __name__ == "__main__":
    extract(BASE / "trials" / "bottles-20261219-013619-059653-demo")

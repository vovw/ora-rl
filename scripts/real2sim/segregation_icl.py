"""Three recorded sorting trials in a single video, with Karma's approval gates."""
import argparse
import asyncio
import hashlib
import logging
from pathlib import Path
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
from human_demo import bridge as demo
from ora.playground.stations.yam_real import make_kinematics, RIGS
from ora.robot.poses import HOME_Q

CLIP_SHA = "494597519aac51b8d31ff27b8fbc3c694d8a1ac834825ad9df9dccc0c56ae67d"
TASK = ("Follow the three demonstrations. Sort only the loose items in the central workspace. "
        "Put black items in the black box and all other colors in the red box. "
        "Leave both boxes and the equipment at the edges of the table in place. "
        "Pick one item at a time. Check the current scene after each placement. "
        "Describe just the first pick and its destination before starting.")


def validate(client):
    h = client.hello
    if h.get("max_context_tokens", 0) < 32768:
        raise RuntimeError("Need at least 32K context")
    for field in ("chat_attachments_with_observation", "chat_video_sampling",
                  "chat_attachment_chunks", "decode_options_override"):
        if not h.get(field):
            raise RuntimeError(f"Missing Ora feature {field}")
    if (h["action_space_id"], h["action_start_offset_steps"], h["state_dim"], h["action_dim"],
        h["action_horizon"]) != ("xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor", 5, 20, 20, 5):
        raise RuntimeError("Unexpected YAM action protocol")
    if [tuple(s) for s in h["camera_shapes"]] != [(*s, 3) for s in demo.RENDERS]:
        raise RuntimeError("Camera shapes mismatch")


ROLL_TASK = ("The video shows three examples of the same task. Perform it once in the current scene. "
             "Use one gripper to stand the toilet paper roll on a flat end with the hole facing up. "
             "Release it. Use the other gripper to pick up the marker near one end, point the free end "
             "down into the hole, and release the marker inside. Leave the roll upright. "
             "Before starting, briefly describe the sequence and which arm you will use first.")


class SortingBridge(demo.Bridge):
    task = TASK
    clip_sha = CLIP_SHA

    def __init__(self, directory, output, url=demo.URL):
        super().__init__(directory, output, url)
        self._kinematics = make_kinematics(RIGS["yam_box"])
        self._kinematics.reset()

    async def prime(self, images, state, video):
        if hashlib.sha256(video["data"]).hexdigest() != self.clip_sha:
            raise ValueError("Unexpected three-shot video")
        client = demo.StreamingPolicyClient(self.url, robot_id="yam-hardware", jpeg=False, timeout_s=300)
        await client.__aenter__()
        self._session = client
        validate(client)
        await client.start("", sampling=demo.PRESETS["real"]["decode"],
                           camera_shapes=[list(x.shape) for x in images])
        small = client.hello["max_context_tokens"] < 65536
        video.update(max_fps=2.0 if small else 3.0, max_resolution=[384, 224] if small else [448, 256])
        reply = await client.chat(self.task, observation=demo.Observation(images, state), attachment=video)
        if not reply.strip():
            raise RuntimeError("Missing demonstration response")
        return reply


async def test(bridge):
    frames = []
    for name in ("top", "left_wrist", "right_wrist"):
        cap = cv2.VideoCapture(str(bridge.directory.parent / "demo-01" / (name + ".mp4")))
        ok, image = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(name)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    video = dict(kind="video", name="demo.mp4", data=(bridge.directory / "demo-01/top.mp4").read_bytes())
    try:
        reply = await bridge.prime(demo.model_images(frames), bridge._kinematics.encode(HOME_Q).astype(np.float32), video)
        print("Offline preview using recorded frames and nominal home state", reply, flush=True)
    finally:
        await bridge._close_session()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--roll-marker-sha")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(force=True, filename=args.output / "bridge.log", level=logging.INFO)
    async def probe():
        async with demo.StreamingPolicyClient(demo.URL) as client:
            validate(client)
            print("Ora context", client.hello["max_context_tokens"], flush=True)
    asyncio.run(probe())
    bridge = SortingBridge(args.directory, args.output)
    if args.roll_marker_sha:
        bridge.task = ROLL_TASK
        bridge.clip_sha = args.roll_marker_sha
    if args.test:
        return asyncio.run(test(bridge))
    with ThreadingHTTPServer(("127.0.0.1", 0), demo.handler(bridge)) as server:
        (args.output / "port").write_text(str(server.server_port))
        server.serve_forever()


if __name__ == "__main__":
    main()

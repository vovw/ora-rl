"""Local Karma endpoint for independent, text-only task prompts on the Ora websocket."""
import asyncio
import os
import numpy as np
from omni_yam.act_server import AsyncChunkServer, RENDERS, serve
from omni_yam.bridge import EMBODIMENT
from ora.playground.presets import PRESETS
from ora.playground.stations.yam_real import make_kinematics, RIGS
from ora.robot.client import StreamingPolicyClient

URL = os.environ.get("ORA_BASE_WS", "ws://127.0.0.1:18222")
SHAPES = [list(hw) + [3] for hw in RENDERS]


def validate(client):
    h = client.hello
    if (h["action_space_id"], h["action_start_offset_steps"], h["action_dim"],
        h["state_dim"], h["action_horizon"]) != (EMBODIMENT, 5, 20, 20, 5):
        raise RuntimeError("Unexpected YAM action protocol")
    if [list(s) for s in h["camera_shapes"]] != SHAPES or not h.get("decode_options_override"):
        raise RuntimeError("Unexpected vision or sampling configuration")


class BaseBridge(AsyncChunkServer):
    def __init__(self):
        super().__init__(self, embodiment_id=EMBODIMENT, horizon=5, start_offset_steps=5,
                         mount_height_m=None, kinematics=make_kinematics(RIGS["yam_box"]))

    def status(self):
        return {**super().status(), "video_icl": False, "norm_tag": "yam_dual_molmoact2"}

    async def open_session(self, context):
        client = StreamingPolicyClient(URL, robot_id="yam-hardware", jpeg=False, timeout_s=20)
        await client.__aenter__()
        try:
            validate(client)
            await client.start(context.prompt, sampling=PRESETS["real"]["decode"], camera_shapes=SHAPES)
        except BaseException:
            await client.__aexit__(None, None, None)
            raise
        return client

    async def _close_session(self):
        if self._session is not None:
            client, self._session = self._session, None
            await client.__aexit__(None, None, None)

    async def _decide(self, images, state):
        turn = await self._session.act(images, state, max_reasoning_turns=4)
        if turn.actions is None:
            return None
        if turn.actions.shape != (5, 20) or not np.isfinite(turn.actions).all():
            raise RuntimeError("Invalid action chunk")
        return turn.actions.astype(np.float64)


async def probe():
    async with StreamingPolicyClient(URL) as client:
        validate(client)
        print("Ora context", client.hello["max_context_tokens"], flush=True)


if __name__ == "__main__":
    asyncio.run(probe())
    bridge = BaseBridge()
    with serve(bridge, "127.0.0.1", 8213) as httpd:
        try:
            httpd.serve_forever()
        finally:
            bridge.close()

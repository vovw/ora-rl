"""YAM sponge task. Uses the same five-action collision preflight as uncap."""

import os

import cv2
import numpy as np

from ora.playground.stations.yam_uncap_sort import UncapStation
from scripts.real2sim.sponge import AnchoredSpongeSim, SpongeSim
from scripts.real2sim.sponge_reward import PROMPT, TASK, SpongeReward


class SpongeStation(UncapStation):
    name = "YAM four sponge balls"
    task_id = TASK
    scene = "ora_sponge_scene"
    simulation = SpongeSim
    scorer = SpongeReward
    credit_names = tuple(f"ball_{i + 1}_credit" for i in range(4))
    prompt = PROMPT

    def views(self):
        # All three raw views at 1280x720. Emulate the D405 lens before reducing resolution.
        if not hasattr(self, "raw_maps"):
            self.raw_maps = [cv2.resize(uv, (1280, 720), interpolation=cv2.INTER_LINEAR) * 2 + 0.5 for uv in self.maps]
        self.top.update_scene(self.sim.data, camera="top")
        images = [self.top.render()[180:720, 160:1120].copy()]
        for name, uv in zip(("left", "right"), self.raw_maps, strict=True):
            self.top.update_scene(self.sim.data, camera=name)
            raw = cv2.remap(self.top.render(), uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            images.append(cv2.resize(raw, (640, 360), interpolation=cv2.INTER_LINEAR))
        return images

    def karma_observation(self):
        top, left, right = self.views()
        return dict(
            top_cam=top,
            left_cam=left,
            right_cam=right,
            state=np.asarray(self.joints(), dtype=np.float32),
            instruction=self.prompt,
        )


class AnchoredSpongeStation(SpongeStation):
    simulation = AnchoredSpongeSim


def make(args):
    if getattr(args, "fixed_box", False) or os.environ.get("ORA_SPONGE_STARTS"):
        return AnchoredSpongeStation(args)
    return SpongeStation(args)

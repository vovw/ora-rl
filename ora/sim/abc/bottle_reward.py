"""Final, per-bottle dwell reward for ABC's four-bottle throw scene."""
import numpy as np

TASK = "throw_plastic_bottles_in_bin"


class BottleReward:
    def __init__(self, model):
        self.ids = np.array([model.body(f"bottle_{i}").id for i in range(1, 5)])
        self.bin_id = model.body("bin_container").id
        self.geom_body = model.geom_bodyid
        self.robot = np.array([model.body(i).name.startswith(("left_", "right_"))
                               for i in range(model.nbody)])
        self.since = np.full(4, np.inf)
        self.count = 0

    def step(self, data, metrics):
        # ABC's native upper bound includes each bottle's reach above the rim.
        # Use its footprint test but require the centre below the rim.
        if metrics["bottle_names"] != [f"bottle_{i}" for i in range(1, 5)]:
            raise ValueError("Expected the four-bottle throw scene in bottle index order")
        inside = np.array(metrics["bottle_in_bin_mask"], dtype=bool)
        if inside.any():
            up = data.xmat[self.bin_id].reshape(3, 3)[:, 2]
            height = (data.subtree_com[self.ids] - data.xpos[self.bin_id]) @ up
            inside &= height <= metrics["bin_top_z"]
            # Contacts may list the arm on either side of the pair.
            pairs = self.geom_body[data.contact.geom]
            touched = pairs[:, ::-1][self.robot[pairs]]
            inside &= ~np.isin(self.ids, touched)
        self.since[~inside] = np.inf
        self.since[inside] = np.minimum(self.since[inside], data.time)
        self.count = int(np.count_nonzero(data.time - self.since >= 0.5 - 1e-9))

    def metrics(self):
        return {"settled_bottles": self.count, "success": self.count == 4,
                "reward": (self.count + int(self.count == 4)) / 5}

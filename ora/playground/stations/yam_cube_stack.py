"""MuJoCo-only YAM station with guarded bimanual motion."""

from ora.playground.stations.yam_uncap_sort import UncapStation
from scripts.real2sim.cube_reward import PROMPT, TASK, CubeReward
from scripts.real2sim.cube_stack import CubeSim


class CubeStation(UncapStation):
    name = "YAM alphabetical cube stacking"
    task_id = TASK
    scene = "ora_cube_scene"
    simulation = CubeSim
    scorer = CubeReward
    credit_names = ("middle_credit", "top_credit")
    prompt = PROMPT


def make(args):
    return CubeStation(args)

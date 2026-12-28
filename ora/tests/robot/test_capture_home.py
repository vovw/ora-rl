"""Exercise the real SIGINT handler with no hardware imports."""

import json
import signal
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.real2sim import capture_home


def interrupt():
    signal.raise_signal(signal.SIGINT)


@pytest.mark.parametrize("case", ["normal", "early_second", "failed_zero", "camera_failure", "fault"])
def test_capture_home(monkeypatch, tmp_path, case):
    events = []
    reached = {"reached": True, "skipped_arms": []}

    def capture():
        events.append("capture")
        if case == "camera_failure":
            raise TimeoutError("no camera")
        return {"images": [np.zeros((2, 2, 3), dtype=np.uint8)] * 3, "q": np.zeros(14), "state": np.zeros(20)}

    def zero(tick):
        events.append("zero")
        if case in ("early_second", "failed_zero"):
            interrupt()
        events.append("zero finished")
        return {**reached, "reached": case != "failed_zero"}

    def sleep(seconds):
        if seconds == 0.05:
            events.append("interrupt")
            interrupt()

    station = SimpleNamespace(
        rig_name="yam_box",
        home=lambda tick: events.append("home") or reached,
        capture=capture,
        zero=zero,
        fault_state=lambda: {"faults": ["left"] if case == "fault" else [], "arms": ["left", "right"]},
        close=lambda: events.append("close"),
    )
    monkeypatch.setattr(capture_home, "time", SimpleNamespace(sleep=sleep))
    old = signal.getsignal(signal.SIGINT)
    assert capture_home.run(lambda: station, tmp_path) == int(case not in ("normal", "early_second"))
    assert signal.getsignal(signal.SIGINT) == old
    if case == "fault":
        assert events == ["interrupt", "interrupt", "close"]
        return
    assert events == ["home", "capture", "interrupt", "zero", "zero finished"] + (
        [] if case == "early_second" else ["interrupt"]
    ) + ["close"]
    if case != "camera_failure":
        assert sorted(p.name for p in tmp_path.glob("*.png")) == ["left.png", "right.png", "top.png"]
        assert len(json.loads((tmp_path / "pose.json").read_text())["q"]) == 14

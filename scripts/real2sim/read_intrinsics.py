"""Read factory RGB calibration for Ora's yam_box preset without starting streams or motors."""

import json
from pathlib import Path

from ora.playground.presets import PRESETS
from ora.robot.yam_hardware import CAMERA_ROLES, RIGS, with_devices


def model_frame(raw, pipeline):
    if pipeline["render"] != [raw["height"], raw["width"]]:
        raise ValueError("Unexpected aspect resize before the yam_box crop")
    x, y, w, h = pipeline["crop"] or (0, 0, raw["width"], raw["height"])
    width, height = round(w * pipeline["zoom"]), round(h * pipeline["zoom"])
    sx, sy = width / w, height / h
    # OpenCV linear sampling uses pixel centers at integer coordinates.
    return {
        "width": width,
        "height": height,
        "fx": raw["fx"] * sx,
        "fy": raw["fy"] * sy,
        "cx": (raw["cx"] - x + 0.5) * sx - 0.5,
        "cy": (raw["cy"] - y + 0.5) * sy - 0.5,
    }


def main():
    import pyrealsense2 as rs

    ctx = rs.context()
    rig = with_devices(RIGS["yam_box"])
    result = {}
    for role, serial, pipeline in zip(
        CAMERA_ROLES, rig.camera_serials, PRESETS["real"]["camera_pipeline"], strict=True
    ):
        cfg = rs.config()
        cfg.enable_device(serial)
        w, h, fps = rig.capture
        if role == "top" and rig.head_capture:
            w, h = rig.head_capture
        cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        pipe = rs.pipeline(ctx)
        profile = cfg.resolve(rs.pipeline_wrapper(pipe))
        dev = profile.get_device()
        if dev.get_info(rs.camera_info.serial_number) != serial:
            raise RuntimeError(f"Unexpected device for {role}")
        lens = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        raw = dict(width=lens.width, height=lens.height, fx=lens.fx, fy=lens.fy, cx=lens.ppx, cy=lens.ppy)
        result[role] = {
            "device": dev.get_info(rs.camera_info.name),
            "serial": serial,
            "fps": fps,
            "raw_rgb": raw,
            "pipeline": pipeline,
            "ora_rgb": model_frame(raw, pipeline),
            "distortion": str(lens.model),
            "coefficients": list(lens.coeffs),
        }
        print(role, result[role]["ora_rgb"])
    path = Path("outputs/real2sim/calibration/intrinsics.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

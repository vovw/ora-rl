"""Package the standalone MuJoCo scene and five local command replays."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package():
    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/sponge"
    dest = out / "SpongeRL.zip"
    files = [root / "LICENSE", root / "NOTICE", out / "results.json"]
    files.extend((root / "ora_sim/ora_sponge_scene").glob("*.json"))
    files.extend((root / "ora_sim/ora_sponge_scene/assets").glob("*.stl"))
    files.extend([root / "ora_sim/ora_sponge_scene/assets/LICENSE", root / "ora_sim/ora_sponge_scene/scene.xml"])
    files.extend(
        root / "scripts/real2sim" / f"{n}.py" for n in ("sponge", "sponge_replay", "sponge_reward", "bottle_sim")
    )
    files.extend(out / f"ep-{i}" / "trace.npz" for i in range(1, 6))
    with ZipFile(dest.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(root))
        z.write(root / "ora_sim/ora_sponge_scene/README.md", "README.md")
    dest.with_suffix(".tmp").replace(dest)
    return dest


if __name__ == "__main__":
    print(package())

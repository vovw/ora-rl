"""Merge a standard YAM LoRA into a new BF16 Ora checkpoint without changing the base."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


def merge(src, adapter, dst, device):
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    assert cfg["peft_type"] == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora")
    scale = cfg["lora_alpha"] / cfg["r"]
    weights = load_file(adapter / "adapter_model.safetensors", device=device)
    dst.mkdir()
    base = src / "model.safetensors"
    with base.open("rb") as inp:
        n = int.from_bytes(inp.read(8), "little")
        header = json.loads(inp.read(n))
    tmp = dst / "model.partial"
    shutil.copyfile(base, tmp)
    with tmp.open("r+b") as f:
        count = 0
        for name, a in weights.items():
            if not name.endswith(".lora_A.weight"):
                continue
            key = name.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
            item = header[key]
            assert item["dtype"] == "BF16"
            lo, hi = item["data_offsets"]
            offset = 8 + n + lo
            f.seek(offset)
            buf = bytearray(f.read(hi - lo))
            original = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(item["shape"])
            b = weights[name.replace(".lora_A.weight", ".lora_B.weight")]
            delta = (b.float() @ a.float()) * scale
            updated = original.to(device) + delta.bfloat16()
            assert torch.isfinite(updated).all()
            count += int(not torch.equal(updated, original.to(device)))
            original.copy_(updated)
            f.seek(offset)
            f.write(buf)
    print("Changed matrices", count, flush=True)
    assert count and len(weights) == 2 * sum(k.endswith(".lora_A.weight") for k in weights)
    for file in src.iterdir():
        if file.is_file() and file.suffix in {".json", ".pt", ".jinja", ".txt"}:
            shutil.copyfile(file, dst / file.name)
    tmp.rename(dst / "model.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ora", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    base_sha = "0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884"
    def matches(path):
        file = path / "model.safetensors"
        if not file.is_file() or file.stat().st_size != 18882890968:
            return False
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == base_sha

    for base in (args.ora / ".cache/models").glob("*"):
        if matches(base):
            break
    else:
        print("Fetching pinned Ora BF16 base", flush=True)
        base = Path(snapshot_download("Amazon-FAR/Ora-BF16", revision="88b958391af7f29bcbbd166727d104d45391b713"))
        assert matches(base)
    print("Merging into a separate copy of", base, flush=True)
    merge(base, args.adapter, args.destination, "cuda")

"""Show GRPO batch results and optionally cache Modal's episode records locally."""
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--sync", metavar="RUN", help="Download completed metrics from ora-outputs")
    args = parser.parse_args()
    batches = {}
    if args.sync:
        import modal

        volume = modal.Volume.from_name("ora-outputs")
        root = Path("outputs") / args.sync

        def fetch(name):
            path = root / name
            if not path.exists() or name == "metrics.jsonl":
                data = b"".join(volume.read_file(f"rl/{args.sync}/{name}"))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            return path.read_text()

        for line in fetch("metrics.jsonl").splitlines():
            row = json.loads(line)
            batches[row["iter"]] = row
            fetch(f"iter-{row['iter']:04d}/rollout_summary.json")
        print("Saved metrics and episode records in", root)
    pattern = re.compile(r"\[train\] iter-(\d+) (?:rollout )?summary: (\{.*\})")
    if args.log.exists():
        for line in args.log.read_text(errors="replace").splitlines():
            match = pattern.search(line)
            if match:
                idx = int(match[1])
                row = json.loads(match[2])
                if idx not in batches or "skipped_update" in row:
                    batches[idx] = row
    wins = total = updates = 0
    reward = 0.0
    print("Iter   Seeds   Reward  Success   Update     Loss    Grad    KL")
    for idx, row in sorted(batches.items()):
        n = sum(t["episodes"] for t in row["per_task"].values())
        k = sum(t["num_success"] for t in row["per_task"].values())
        total += n
        wins += k
        reward += n * row["mean_reward"]
        result = "pending"
        if "skipped_update" in row:
            if row["skipped_update"]:
                result = "skipped"
            else:
                updates += 1
                result = f"applied  {row['policy_loss']:7.4f}  {row['grad_norm']:6.3f}  {row['kl']:.5f}"
        print(f"{idx:4}  {row.get('seeds', '-'):>6}   {row['mean_reward']:.3f}    {k:2}/{n:<3}    {result}")
    if total:
        print(f"Training: {wins}/{total} successes ({wins/total:.1%}), mean reward {reward/total:.3f}, {updates} updates")
    else:
        print("No batch summaries found.")


if __name__ == "__main__":
    main()

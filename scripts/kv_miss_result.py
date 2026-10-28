#!/usr/bin/env python3
"""Optimal head count per model, task, and KV-cache miss probability, from the kv and no_kv aggregates.

    python scripts/kv_miss_result.py [--data-root results3] [--misses 0.5,0.3,0.2,0.15,0.1,0.05,0.01,0.0] > results3/result.txt

For miss probability p, every decoding step is independently a full recomputation (no_kv cost) with probability p and a
KV-cache hit (kv cost) otherwise, so the expected total cost is

    J_p(eta) = (1 - p) * mean_kv(eta) + p * mean_no_kv(eta)

where mean_kv and mean_no_kv are total_flops.mean of head{eta}_aggregates.json. eta* = argmin J_p(eta) / J_p(1);
reduction = 1 - J_p(eta*) / J_p(1) and speedup = J_p(1) / J_p(eta*). Only means are used here; the standard deviations are
computed by plot_kv_miss_32.py from the step logs.
"""
import argparse
import json
from pathlib import Path

MODELS = ["llama2_7b", "llama2_70b"]
TASKS = ["book", "code", "robot", "byte", "chat"]


def means(root: Path, model: str, task: str, mode: str, suffix: str) -> dict:
    """{eta: total_flops.mean} of one model, task, and mode."""
    out = {}
    for path in (root / task / f"configs__{model}{suffix}" / mode).glob("head*_aggregates.json"):
        data = json.load(open(path))
        out[int(data["setup"]["eta"])] = float(data["total_flops"]["mean"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("results3"))
    ap.add_argument("--misses", default="0.5,0.3,0.2,0.15,0.1,0.05,0.01,0.0", help="comma-separated miss probabilities")
    ap.add_argument("--run-suffix", default="_json_in285_out100")
    a = ap.parse_args()

    blocks = []
    for p in (float(v) for v in a.misses.split(",")):
        lines = []
        for model in MODELS:
            for task in TASKS:
                kv = means(a.data_root, model, task, "kv", a.run_suffix)
                no_kv = means(a.data_root, model, task, "no_kv", a.run_suffix)
                etas = sorted(kv)
                assert etas == sorted(no_kv) and etas[0] == 1, f"kv and no_kv must cover the same head counts from 1: {model}/{task}"
                j = {e: (1 - p) * kv[e] + p * no_kv[e] for e in etas}
                ratio = {e: j[e] / j[1] for e in etas}
                best = min(etas, key=lambda e: ratio[e])
                r = ratio[best]
                lines.append(f"[loaded] {model}/{task}: {len(etas)} heads, miss={p * 100:.1f}%")
                lines.append(f"[opt] variant={'mean_only':<11} model={model:<12} task={task.capitalize():<5} "
                             f"eta*={best:>2d}  criterion={'mean':<9} criterion/J(1)={r:.6f}  "
                             f"reduction={(1 - r) * 100:>7.2f}%  speedup={1 / r:.4f}x")
        blocks.append("\n".join(lines))
    print("\n\n\n\n".join(blocks))


if __name__ == "__main__":
    main()

"""
Run a base-only Monte-Carlo simulation.

Usage:
    python scripts/run_mc.py --config configs/custom.json
    python scripts/run_mc.py --config configs/custom.json \
        --override eta=6 n_trials=10000 use_kv_cache=true

Compatibility:
    base_use_kv_cache=true is also accepted and mapped to use_kv_cache.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from monte_carlo import SimConfig, build_runner


def _apply_overrides(d, overrides):
    for kv in overrides or []:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except Exception:
            pass
        d[k] = v


def _print_saved_files(out_dir):
    names = [
        "config.json",
        "summary.jsonl",
        "detailed_sample.json",
        "aggregates.json",
    ]
    for fn in names:
        fp = os.path.join(out_dir, fn)
        if os.path.exists(fp):
            print(f"  {fn:22s} ({os.path.getsize(fp) / 1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()

    cfg_path = args.config
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(ROOT, cfg_path)

    with open(cfg_path, encoding="utf-8") as f:
        cfg_dict = json.load(f)

    _apply_overrides(cfg_dict, args.override)

    sim_cfg = SimConfig(**{
        k: cfg_dict[k]
        for k in SimConfig.__dataclass_fields__
        if k in cfg_dict
    })

    print("[config]")
    for k, v in sim_cfg.to_dict().items():
        print(f"  {k}: {v}")
    print("  method: base_only")
    print()

    runner = build_runner(sim_cfg, root_dir=ROOT)
    print("[run]")
    runner.run(verbose=True)

    out_dir = sim_cfg.output_dir
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(ROOT, out_dir)

    print(f"\n[save] {out_dir}")
    runner.save(out_dir)
    _print_saved_files(out_dir)
    print("\n[done]")


if __name__ == "__main__":
    main()

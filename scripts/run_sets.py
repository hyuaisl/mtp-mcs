"""
Run a Monte-Carlo simulation.

Usage:
    python scripts/run_mc.py --config configs/custom.json
    python scripts/run_mc.py --config configs/custom.json \
                            --override eta=6 n_trials=10000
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


def main():
    ap = argparse.ArgumentParser()
    # ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()

    # cfg_path = args.config
    model_configs = ["configs/llama2_7b.json",
                    "configs/llama2_13b.json", 
                    "configs/llama2_70b.json", 
                    "configs/llama3_2_1b.json"
                ]
    
    for cfg_path in ["configs/book_custom.json", "configs/code_custom.json", "configs/chat_custom.json", "configs/byte_custom.json", "configs/robot_custom.json"]:
        if not os.path.isabs(cfg_path):
            cfg_path = os.path.join(ROOT, cfg_path)
        with open(cfg_path) as f:
            cfg_dict = json.load(f)
        _apply_overrides(cfg_dict, args.override)

        sim_cfg = SimConfig(**{k: cfg_dict[k]
                                for k in SimConfig.__dataclass_fields__
                                if k in cfg_dict})

        print("[config]")
        for k, v in sim_cfg.to_dict().items():
            print(f"  {k}: {v}")
        print()

        max_eta = sim_cfg.eta
        for model in model_configs:
            sim_cfg.model_config = model
            for head_num in range(1, max_eta+1):
                sim_cfg.eta = head_num
                sim_cfg.output_dir = "results2/" + sim_cfg.name + f"_{model}_in{sim_cfg.prompt_length}_out{sim_cfg.target_length}"
                runner = build_runner(sim_cfg, root_dir=ROOT)
                print("[run]")
                runner.run(verbose=True)

                out_dir = sim_cfg.output_dir
                if not os.path.isabs(out_dir):
                    out_dir = os.path.join(ROOT, out_dir)
                print(f"\n[save] {out_dir}")
                runner.save(out_dir, head_num)
            print("\n[done]")

if __name__ == "__main__":
    main()

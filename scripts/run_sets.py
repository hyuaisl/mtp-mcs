"""
Run a base-only sweep over task configs, model configs, head counts, and KV modes.

Default outputs:
    results/<task>/<model>_in<prompt>_out<target>/no_kv/headN_aggregates.json
    results/<task>/<model>_in<prompt>_out<target>/kv/headN_aggregates.json

Usage:
    python scripts/run_sets.py
    python scripts/run_sets.py --override n_trials=10000 
    python scripts/run_sets.py --modes no_kv
    python scripts/run_sets.py --modes kv
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from monte_carlo import SimConfig, build_runner


DEFAULT_MODEL_CONFIGS = [
    "configs/llama2_7b.json",
    "configs/llama2_13b.json",
    "configs/llama2_70b.json",
    "configs/llama3_2_1b.json",
]

DEFAULT_TASK_CONFIGS = [
    "configs/book_custom.json",
    "configs/code_custom.json",
    "configs/chat_custom.json",
    "configs/byte_custom.json",
    "configs/robot_custom.json",
]

MODE_TO_USE_KV = {
    "no_kv": False,
    "kv": True,
}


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


def _safe_name(path_or_name):
    text = str(path_or_name)
    for old, new in [
        ("/", "__"),
        ("\\", "__"),
        (".", "_"),
        (":", "_"),
    ]:
        text = text.replace(old, new)
    return text


def _load_cfg(cfg_path):
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(ROOT, cfg_path)
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument(
        "--modes",
        nargs="+",
        choices=sorted(MODE_TO_USE_KV),
        default=["no_kv", "kv"],
    )
    ap.add_argument("--task-configs", nargs="*", default=DEFAULT_TASK_CONFIGS)
    ap.add_argument("--model-configs", nargs="*", default=DEFAULT_MODEL_CONFIGS)
    ap.add_argument("--eta-start", type=int, default=1)
    ap.add_argument("--eta-end", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    for task_cfg_path in args.task_configs:
        cfg_dict = _load_cfg(task_cfg_path)
        _apply_overrides(cfg_dict, args.override)

        base_sim_cfg = SimConfig(**{
            k: cfg_dict[k]
            for k in SimConfig.__dataclass_fields__
            if k in cfg_dict
        })

        max_eta = int(base_sim_cfg.eta)

        eta_start = int(args.eta_start)
        eta_end = int(args.eta_end) if args.eta_end is not None else max_eta

        if eta_start < 1:
            raise ValueError(f"--eta-start must be >= 1, got {eta_start}")

        if eta_end > max_eta:
            raise ValueError(
                f"--eta-end={eta_end} is larger than config eta={max_eta}. "
                f"Set eta=100 in the task config or use --override eta=100."
            )

        if eta_start > eta_end:
            raise ValueError(f"--eta-start={eta_start} > --eta-end={eta_end}")
        print("=" * 80)
        print(f"[task config] {task_cfg_path}")
        print(f"[task] {base_sim_cfg.name}")
        print("=" * 80)

        for model in args.model_configs:
            for mode in args.modes:
                use_kv = MODE_TO_USE_KV[mode]

                for head_num in range(eta_start, eta_end + 1):
                    local = base_sim_cfg.to_dict()
                    local["model_config"] = model
                    local["eta"] = head_num
                    local["use_kv_cache"] = use_kv
                    local["base_use_kv_cache"] = None
                    local["new_use_kv_cache"] = None

                    model_name = _safe_name(model)
                    local["output_dir"] = os.path.join(
                        os.path.join(ROOT, "results3"),
                        f"{base_sim_cfg.name}", f"{model_name}_in{base_sim_cfg.prompt_length}_out{base_sim_cfg.target_length}",
                        mode,
                    )

                    sim_cfg = SimConfig(**{
                        k: local[k]
                        for k in SimConfig.__dataclass_fields__
                        if k in local
                    })

                    print(
                        f"[run] task={sim_cfg.name} model={model} "
                        f"mode={mode} eta={head_num} method=base_only"
                    )

                    runner = build_runner(sim_cfg, root_dir=ROOT)
                    runner.run(verbose=True)

                    out_dir = sim_cfg.output_dir
                    if not os.path.isabs(out_dir):
                        out_dir = os.path.join(ROOT, out_dir)

                    print(f"[save] {out_dir}")
                    runner.save(out_dir, eta=head_num)
                    print()

    print("[done]")


if __name__ == "__main__":
    main()

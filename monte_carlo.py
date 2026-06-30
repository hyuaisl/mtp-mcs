"""
Monte Carlo runner for target-length MTP state-machine simulation.

Base-only version:
  - measures only the baseline method
  - supports No-KV-cache / KV-cache FLOPs accounting through use_kv_cache
"""

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Any, Optional

import numpy as np

from flops import FlopsCounter, ModelConfig
from acceptance import build as build_acceptance
from state_machine import MTPStateMachine


COMPONENTS = ("total", "trunk", "heads", "unembedding", "compare")


@dataclass
class SimConfig:
    """simulation(custom) config JSON structure."""
    name: str
    model_config: str
    prompt_length: int
    target_length: int
    eta: int
    acceptance: Dict[str, Any]
    n_trials: int
    seed: int
    detailed_first_k: int
    output_dir: str
    use_coin_flips: bool = True

    # Preferred flag for this base-only version.
    use_kv_cache: bool = False

    # Compatibility with previous patched package / overrides.
    base_use_kv_cache: Optional[bool] = None
    new_use_kv_cache: Optional[bool] = None

    def __post_init__(self):
        if self.base_use_kv_cache is not None:
            self.use_kv_cache = bool(self.base_use_kv_cache)
        elif self.new_use_kv_cache is not None:
            self.use_kv_cache = bool(self.new_use_kv_cache)

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class MonteCarloRunner:
    def __init__(self, flops_counter, acceptance, sim_cfg: SimConfig):
        self.fc = flops_counter
        self.acc = acceptance
        self.cfg = sim_cfg

        self.summaries = []
        self.detailed = []
        self.elapsed = 0.0

    def run(self, verbose=True):
        rng = np.random.default_rng(self.cfg.seed)
        t0 = time.time()
        report_every = max(1, self.cfg.n_trials // 10)

        for i in range(self.cfg.n_trials):
            record = i < self.cfg.detailed_first_k
            sm = MTPStateMachine(
                flops_counter=self.fc,
                acceptance=self.acc,
                prompt_length=self.cfg.prompt_length,
                target_length=self.cfg.target_length,
                eta=self.cfg.eta,
                rng=rng,
                record_steps=record,
                use_coin_flips=self.cfg.use_coin_flips,
                use_kv_cache=self.cfg.use_kv_cache,
            )
            result = sm.run()
            self.summaries.append(result.summary_dict())
            if record:
                self.detailed.append(result.full_dict())

            if verbose and ((i + 1) % report_every == 0 or i + 1 == self.cfg.n_trials):
                print(f"  [{i + 1}/{self.cfg.n_trials}] trials done")

        self.elapsed = time.time() - t0
        if verbose:
            rate = self.cfg.n_trials / self.elapsed if self.elapsed > 0 else float("inf")
            print(f"  finished in {self.elapsed:.2f}s ({rate:.0f} trials/s)")

    def _stats(self, values):
        arr = np.array(values, dtype=np.float64)
        if arr.size == 0:
            return {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "p50": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "max": 0.0,
            }
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(arr.max()),
        }

    def _component_stats(self, method_key="base_method_flops"):
        return {
            comp: self._stats([s[method_key][comp] for s in self.summaries])
            for comp in COMPONENTS
        }

    def aggregates(self):
        if not self.summaries:
            raise RuntimeError("No trials found. Call run() before aggregates().")

        base_total = np.array(
            [s["base_method_flops"]["total"] for s in self.summaries],
            dtype=np.float64,
        )
        steps = np.array([s["outcome"]["n_steps"] for s in self.summaries])
        over = np.array([s["outcome"]["overshoot"] for s in self.summaries])

        accepted_verified = []
        for s in self.summaries:
            accepted_seq = s.get("accepted_per_step", [])
            phase_seq = s.get("phase_per_step", [])

            if phase_seq and len(phase_seq) == len(accepted_seq):
                accepted_verified.extend(
                    a for a, ph in zip(accepted_seq, phase_seq)
                    if ph in {"predict_and_verify", "autoregressive"}
                )
            else:
                accepted_verified.extend(a for a in accepted_seq if a >= 1)

        accepted_verified = (
            np.array(accepted_verified, dtype=np.int64)
            if accepted_verified
            else np.array([0], dtype=np.int64)
        )

        from acceptance import theoretical_moments, compute_pmf
        th = theoretical_moments(self.acc, self.cfg.eta)
        th_pmf = compute_pmf(self.acc, self.cfg.eta)

        emp_hist = np.array([
            int((accepted_verified == k).sum())
            for k in range(1, self.cfg.eta + 1)
        ])
        emp_pmf = emp_hist / emp_hist.sum() if emp_hist.sum() > 0 else emp_hist

        base_stats = self._component_stats("base_method_flops")

        return {
            "n_trials": self.cfg.n_trials,
            "seed": self.cfg.seed,
            "elapsed_sec": self.elapsed,
            "setup": {
                "model": self.fc.cfg.name,
                "acceptance": self.acc.name,
                "prompt_length": self.cfg.prompt_length,
                "target_length": self.cfg.target_length,
                "eta": self.cfg.eta,
                "use_kv_cache": self.cfg.use_kv_cache,
                "method": "base_only",
                "sampling": "sample_coin_flips" if self.cfg.use_coin_flips else "pmf_choice",
                "unit": "FLOPs",
            },

            "base_method_flops": base_stats,

            # Backward-compatible aliases for older plotting/analysis scripts.
            "total_flops": self._stats(base_total),
            "breakdown_mean": {
                "trunk": base_stats["trunk"]["mean"],
                "heads": base_stats["heads"]["mean"],
                "unembedding": base_stats["unembedding"]["mean"],
                "compare": base_stats["compare"]["mean"],
            },

            "n_steps": {
                "mean": float(steps.mean()),
                "std": float(steps.std()),
                "min": int(steps.min()),
                "max": int(steps.max()),
            },
            "overshoot": {
                "mean": float(over.mean()),
                "max": int(over.max()),
                "bound_eta_minus_1": self.cfg.eta - 1,
            },
            "accepted_per_step": {
                "mean_when_verified": float(accepted_verified.mean()),
                "var_when_verified": float(accepted_verified.var()),
                "histogram": {
                    int(k): int(emp_hist[k - 1])
                    for k in range(1, self.cfg.eta + 1)
                },
                "empirical_pmf": {
                    int(k): float(emp_pmf[k - 1])
                    for k in range(1, self.cfg.eta + 1)
                },
                "theoretical_pmf": {
                    int(k): float(th_pmf[k - 1])
                    for k in range(1, self.cfg.eta + 1)
                },
                "theoretical_moments": th,
            },
        }

    def save(self, output_dir, eta=None):
        os.makedirs(output_dir, exist_ok=True)

        prefix = "" if eta is None else f"head{eta}_"

        with open(os.path.join(output_dir, f"{prefix}config.json"), "w", encoding="utf-8") as f:
            json.dump(self.cfg.to_dict(), f, indent=2, ensure_ascii=False)

        with open(os.path.join(output_dir, f"{prefix}summary.jsonl"), "w", encoding="utf-8") as f:
            for s in self.summaries:
                f.write(json.dumps(s, separators=(",", ":"), ensure_ascii=False) + "\n")

        if self.detailed:
            with open(os.path.join(output_dir, f"{prefix}detailed_sample.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "note": f"first {len(self.detailed)} trials with full step-by-step logs",
                    "trials": self.detailed,
                }, f, indent=2, ensure_ascii=False)

        with open(os.path.join(output_dir, f"{prefix}aggregates.json"), "w", encoding="utf-8") as f:
            json.dump(self.aggregates(), f, indent=2, ensure_ascii=False)


def build_runner(sim_cfg, root_dir="."):
    model_path = sim_cfg.model_config
    if not os.path.isabs(model_path):
        model_path = os.path.join(root_dir, model_path)
    fc = FlopsCounter(ModelConfig.from_json(model_path))
    acc = build_acceptance(sim_cfg.acceptance)
    return MonteCarloRunner(fc, acc, sim_cfg)

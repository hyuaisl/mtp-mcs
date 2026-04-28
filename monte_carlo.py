"""
Monte Carlo runner.

state machine을 n_trials번 실행하고 결과를 JSON으로 저장.

출력 파일 (output_dir 아래):
  - config.json          : 사용한 설정 echo (재현 가능)
  - summary.jsonl        : trial마다 한 줄(요약)
  - detailed_sample.json : 처음 K개 trial의 step-by-step 상세 로그
  - aggregates.json      : 집계 통계 (mean, percentile, breakdown)

summary.jsonl은 JSON Lines라 10만 trial도 메모리 안 터진다.
detailed_sample.json은 처음 K개만 (너무 크면 디스크 낭비).
"""

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Any
import numpy as np

from flops import FlopsCounter, ModelConfig
from acceptance import build as build_acceptance
from state_machine import MTPStateMachine


@dataclass
class SimConfig:
    """simulation(custom) config JSON 구조."""
    name: str
    model_config: str          # 모델 config JSON 경로 (변수 2)
    prompt_length: int
    target_length: int
    eta: int                   # 변수 1
    acceptance: Dict[str, Any]
    n_trials: int
    seed: int
    detailed_first_k: int
    output_dir: str
    use_coin_flips: bool = True 

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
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
            record = (i < self.cfg.detailed_first_k)
            sm = MTPStateMachine(
                flops_counter=self.fc,
                acceptance=self.acc,
                prompt_length=self.cfg.prompt_length,
                target_length=self.cfg.target_length,
                eta=self.cfg.eta,
                rng=rng,
                record_steps=record,
                use_coin_flips=self.cfg.use_coin_flips,
            )
            result = sm.run()
            self.summaries.append(result.summary_dict())
            if record:
                self.detailed.append(result.full_dict())

            if verbose and ((i + 1) % report_every == 0 or i + 1 == self.cfg.n_trials):
                print(f"  [{i+1}/{self.cfg.n_trials}] trials done")

        self.elapsed = time.time() - t0
        if verbose:
            rate = self.cfg.n_trials / self.elapsed
            print(f"  finished in {self.elapsed:.2f}s ({rate:.0f} trials/s)")

    def aggregates(self):
        flops = np.array([s["outcome"]["total_flops"] for s in self.summaries],
                         dtype=np.float64)
        steps = np.array([s["outcome"]["n_steps"] for s in self.summaries])
        over = np.array([s["outcome"]["overshoot"] for s in self.summaries])

        # step 1의 accepted=1은 coin flip 없이 확정된 값이므로 acceptance 분포
        # 통계에서는 제외 (step 2부터만 집계).
        accepted_verified = []
        for s in self.summaries:
            if len(s["accepted_per_step"]) > 1:
                accepted_verified.extend(s["accepted_per_step"][1:])
        accepted_verified = (np.array(accepted_verified)
                             if accepted_verified else np.array([0]))

        # 이론 모멘트 (Lemma 5) — 경험값과 비교용
        from acceptance import theoretical_moments, compute_pmf
        th = theoretical_moments(self.acc, self.cfg.eta)
        th_pmf = compute_pmf(self.acc, self.cfg.eta)

        # 경험 PMF
        emp_hist = np.array([(accepted_verified == k).sum()
                             for k in range(1, self.cfg.eta + 1)])
        emp_pmf = emp_hist / emp_hist.sum() if emp_hist.sum() > 0 else emp_hist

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
            },
            "total_flops": {
                "mean": float(flops.mean()),
                "std": float(flops.std()),
                "min": float(flops.min()),
                "p50": float(np.percentile(flops, 50)),
                "p95": float(np.percentile(flops, 95)),
                "p99": float(np.percentile(flops, 99)),
                "max": float(flops.max()),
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
            "breakdown_mean": {
                "trunk": float(np.mean([s["breakdown"]["trunk"] for s in self.summaries])),
                "heads": float(np.mean([s["breakdown"]["heads"] for s in self.summaries])),
                "unembedding": float(np.mean([s["breakdown"]["unembedding"] for s in self.summaries])),
                "compare": float(np.mean([s["breakdown"]["compare"] for s in self.summaries])),
            },
        }

    def save(self, output_dir, eta):
        os.makedirs(output_dir, exist_ok=True)

        with open(os.path.join(output_dir, f"head{eta}_config.json"), "w") as f:
            json.dump(self.cfg.to_dict(), f, indent=2)

        with open(os.path.join(output_dir, f"head{eta}_summary.jsonl"), "w") as f:
            for s in self.summaries:
                f.write(json.dumps(s, separators=(",", ":")) + "\n")

        # with open(os.path.join(output_dir, "detailed_sample.json"), "w") as f:
        #     json.dump({
        #         "note": f"first {len(self.detailed)} trials with full step-by-step logs",
        #         "trials": self.detailed,
        #     }, f, indent=2)

        with open(os.path.join(output_dir, f"head{eta}_aggregates.json"), "w") as f:
            json.dump(self.aggregates(), f, indent=2)


def build_runner(sim_cfg, root_dir="."):
    model_path = sim_cfg.model_config
    if not os.path.isabs(model_path):
        model_path = os.path.join(root_dir, model_path)
    fc = FlopsCounter(ModelConfig.from_json(model_path))
    acc = build_acceptance(sim_cfg.acceptance)
    return MonteCarloRunner(fc, acc, sim_cfg)

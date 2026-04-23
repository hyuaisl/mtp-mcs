"""
MTP State Machine.

한 inference(prompt |x0| -> L개 토큰 생성)를 state transition의 연속으로 수행.

== 타이밍 모델 ==
  - step 1      : trunk + η heads + unembedding(η 개 latent)
                  draft 생성. base prediction 1개 확정 → Y = 1.
                  verify 없음 (이전 step의 draft가 없음).
  - step i >= 2 : trunk + η heads + unembedding(η² 개 latent) + compare(η)
                  이전 step의 draft를 verify. A_i ∈ {1,...,η} 만큼 Y 증가.
  - 종료        : Y >= L.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from flops import FlopsCounter
from acceptance import sample_pmf, sample_coin_flips, compute_pmf


@dataclass
class StepLog:
    step: int
    phase: str                      # "predict_only" | "predict_and_verify"
    m: int
    Y_before: int
    flops: Dict[str, int]
    coin_flips: Optional[List[Dict[str, Any]]]   # PMF 샘플러면 None
    accepted: int
    Y_after: int
    cumulative_flops: int

    def to_dict(self):
        return asdict(self)


@dataclass
class TrialResult:
    prompt_length: int
    target_length: int
    eta: int
    model_name: str
    acceptance_name: str

    n_steps: int
    final_Y: int
    overshoot: int
    total_flops: int

    total_trunk: int
    total_heads: int
    total_unembedding: int
    total_compare: int

    accepted_per_step: List[int]
    step_logs: List[StepLog] = field(default_factory=list, repr=False)

    def summary_dict(self):
        return {
            "setup": {
                "prompt_length": self.prompt_length,
                "target_length": self.target_length,
                "eta": self.eta,
                "model": self.model_name,
                "acceptance": self.acceptance_name,
            },
            "outcome": {
                "n_steps": self.n_steps,
                "final_Y": self.final_Y,
                "overshoot": self.overshoot,
                "total_flops": self.total_flops,
            },
            "breakdown": {
                "trunk": self.total_trunk,
                "heads": self.total_heads,
                "unembedding": self.total_unembedding,
                "compare": self.total_compare,
            },
            "accepted_per_step": self.accepted_per_step,
        }

    def full_dict(self):
        d = self.summary_dict()
        d["step_logs"] = [s.to_dict() for s in self.step_logs]
        return d


class MTPStateMachine:
    def __init__(self, flops_counter, acceptance, prompt_length,
                 target_length, eta, rng, record_steps=True,
                 use_coin_flips=True, cached_pmf=None):
        assert eta >= 1
        self.fc = flops_counter
        self.acc = acceptance
        self.x0 = int(prompt_length)
        self.L = int(target_length)
        self.eta = int(eta)
        self.rng = rng
        self.record = record_steps
        self.use_coin_flips = bool(use_coin_flips)

        # PMF 캐시: 외부에서 주입받으면 사용, 없으면 여기서 계산
        if self.use_coin_flips:
            self._pmf = None
        elif cached_pmf is not None:
            self._pmf = cached_pmf
        else:
            self._pmf = compute_pmf(acceptance, self.eta)

        self.step_idx = 0
        self.Y = 0
        self.cumulative = 0
        self.done = False
        self.logs: List[StepLog] = []

    def next_step(self) -> Optional[StepLog]:
        if self.done:
            return None
        self.step_idx += 1
        is_first = (self.step_idx == 1)
        m = self.x0 + self.Y + self.eta - 1 if not is_first else self.x0
        y_before = self.Y

        # FLOPs
        do_verify = not is_first
        bd = self.fc.breakdown(m=m, eta=self.eta, do_verify=do_verify)
        self.cumulative += bd["total"]

        # Acceptance
        if is_first:
            # step 1: base prediction 1개 확정, verify 없음
            accepted = 1
            flips = None
            phase = "predict_only"
        else:
            if self.use_coin_flips:
                accepted, flips = sample_coin_flips(self.acc, self.eta, self.rng)
            else:
                accepted, flips = sample_pmf(self.acc, self.eta, self.rng,
                                              cached_pmf=self._pmf)
            phase = "predict_and_verify"
        self.Y += accepted

        log = StepLog(
            step=self.step_idx,
            phase=phase,
            m=m,
            Y_before=y_before,
            flops=bd,
            coin_flips=flips,
            accepted=accepted,
            Y_after=self.Y,
            cumulative_flops=self.cumulative,
        )
        if self.record:
            self.logs.append(log)

        if self.Y >= self.L:
            self.done = True
        return log

    def run(self) -> TrialResult:
        while not self.done:
            self.next_step()
        accepted_seq = [l.accepted for l in self.logs] if self.record else []
        tr = sum(l.flops["trunk"] for l in self.logs) if self.record else 0
        hd = sum(l.flops["heads"] for l in self.logs) if self.record else 0
        un = sum(l.flops["unembedding"] for l in self.logs) if self.record else 0
        cp = sum(l.flops["compare"] for l in self.logs) if self.record else 0
        return TrialResult(
            prompt_length=self.x0, target_length=self.L, eta=self.eta,
            model_name=self.fc.cfg.name, acceptance_name=self.acc.name,
            n_steps=self.step_idx, final_Y=self.Y,
            overshoot=self.Y - self.L, total_flops=self.cumulative,
            total_trunk=tr, total_heads=hd,
            total_unembedding=un, total_compare=cp,
            accepted_per_step=accepted_seq, step_logs=self.logs,
        )

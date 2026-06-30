"""
MTP State Machine for base-only FLOPs measurement.

This keeps the original target-length state-machine simulation, but each step
now computes only the baseline method:

  - eta heads are always computed on the full input
  - verification unembedding uses eta * eta vectors
  - first predict-only step uses eta unembedding vectors and no compare

Both No-KV-cache and KV-cache modes are supported through use_kv_cache.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from flops import FlopsCounter
from acceptance import sample_coin_flips, compute_pmf


COMPONENTS = ("trunk", "heads", "unembedding", "compare", "total")


def _zero_breakdown():
    return {k: 0 for k in COMPONENTS}


def _add_into(dst, src):
    for k in COMPONENTS:
        dst[k] += src[k]


@dataclass
class StepLog:
    step: int
    phase: str                      # "predict_only" | "predict_and_verify" | "autoregressive"
    m: int
    new_len: int
    Y_before: int
    flops: Dict[str, int]           # base-only FLOPs for this step
    base_method_flops: Dict[str, int]
    coin_flips: Optional[List[Dict[str, Any]]]
    accepted: int
    Y_after: int
    cumulative_flops: int
    cumulative_base_flops: int

    def to_dict(self):
        return asdict(self)


@dataclass
class TrialResult:
    prompt_length: int
    target_length: int
    eta: int
    model_name: str
    acceptance_name: str
    use_kv_cache: bool

    n_steps: int
    final_Y: int
    overshoot: int
    total_flops: int

    total_trunk: int
    total_heads: int
    total_unembedding: int
    total_compare: int

    accepted_per_step: List[int]
    phase_per_step: List[str]
    step_logs: List[StepLog] = field(default_factory=list, repr=False)

    def summary_dict(self):
        bd = {
            "trunk": self.total_trunk,
            "heads": self.total_heads,
            "unembedding": self.total_unembedding,
            "compare": self.total_compare,
            "total": self.total_flops,
        }
        return {
            "setup": {
                "prompt_length": self.prompt_length,
                "target_length": self.target_length,
                "eta": self.eta,
                "model": self.model_name,
                "acceptance": self.acceptance_name,
                "use_kv_cache": self.use_kv_cache,
                "method": "base_only",
            },
            "outcome": {
                "n_steps": self.n_steps,
                "final_Y": self.final_Y,
                "overshoot": self.overshoot,
                "total_flops": self.total_flops,
            },
            "breakdown": bd,
            "base_method_flops": bd,
            "accepted_per_step": self.accepted_per_step,
            "phase_per_step": self.phase_per_step,
        }

    def full_dict(self):
        d = self.summary_dict()
        d["step_logs"] = [s.to_dict() for s in self.step_logs]
        return d


class MTPStateMachine:
    def __init__(
        self,
        flops_counter: FlopsCounter,
        acceptance,
        prompt_length,
        target_length,
        eta,
        rng,
        record_steps=True,
        use_coin_flips=True,
        cached_pmf=None,
        use_kv_cache=False,
        base_use_kv_cache=None,
        new_use_kv_cache=None,
    ):
        assert eta >= 1
        self.fc = flops_counter
        self.acc = acceptance
        self.x0 = int(prompt_length)
        self.L = int(target_length)
        self.eta = int(eta)
        self.rng = rng
        self.record = bool(record_steps)
        self.use_coin_flips = bool(use_coin_flips)

        # Compatibility: if old overrides pass base_use_kv_cache, use that.
        if base_use_kv_cache is not None:
            use_kv_cache = base_use_kv_cache
        elif new_use_kv_cache is not None:
            use_kv_cache = new_use_kv_cache
        self.use_kv_cache = bool(use_kv_cache)

        self.cached_pmf = cached_pmf
        if self.cached_pmf is None and not self.use_coin_flips:
            self.cached_pmf = compute_pmf(self.acc, self.eta)

        self.step_idx = 0
        self.Y = 0
        self.cumulative = 0
        self.done = False
        self.logs: List[StepLog] = []

        self.total_bd = _zero_breakdown()
        self.accepted_seq: List[int] = []
        self.phase_seq: List[str] = []

    def _sample_accepted(self):
        if self.use_coin_flips:
            return sample_coin_flips(self.acc, self.eta, self.rng)

        ks = list(range(1, self.eta + 1))
        accepted = int(self.rng.choice(ks, p=self.cached_pmf))
        return accepted, None

    def _context_length_for_step(self, is_first):
        if self.eta == 1:
            return self.x0 + self.Y

        # Same convention as the original state-machine code:
        # first step sees only prompt; later verification steps see prompt + Y + eta.
        if is_first:
            return self.x0
        return self.x0 + self.Y + self.eta

    def next_step(self) -> Optional[StepLog]:
        if self.done:
            return None

        self.step_idx += 1
        is_first = self.step_idx == 1
        m = self._context_length_for_step(is_first)
        new_len = 1 if self.eta == 1 else self.eta
        y_before = self.Y

        if self.eta == 1:
            accepted = 1
            flips = None
            phase = "autoregressive"
        elif is_first:
            accepted = 0
            flips = None
            phase = "predict_only"
        else:
            accepted, flips = self._sample_accepted()
            phase = "predict_and_verify"

        self.Y += accepted

        do_verify = self.eta == 1 or (not is_first)
        bd = self.fc.breakdown_base(
            total_len=m,
            eta=self.eta,
            do_verify=do_verify,
            use_kv_cache=self.use_kv_cache,
            new_len=new_len,
        )

        self.cumulative += bd["total"]
        _add_into(self.total_bd, bd)
        self.accepted_seq.append(accepted)
        self.phase_seq.append(phase)

        log = StepLog(
            step=self.step_idx,
            phase=phase,
            m=m,
            new_len=new_len,
            Y_before=y_before,
            flops=bd,
            base_method_flops=bd,
            coin_flips=flips,
            accepted=accepted,
            Y_after=self.Y,
            cumulative_flops=self.cumulative,
            cumulative_base_flops=self.cumulative,
        )
        if self.record:
            self.logs.append(log)

        if self.Y >= self.L:
            self.done = True
        return log

    def run(self) -> TrialResult:
        while not self.done:
            self.next_step()

        return TrialResult(
            prompt_length=self.x0,
            target_length=self.L,
            eta=self.eta,
            model_name=self.fc.cfg.name,
            acceptance_name=self.acc.name,
            use_kv_cache=self.use_kv_cache,
            n_steps=self.step_idx,
            final_Y=self.Y,
            overshoot=self.Y - self.L,
            total_flops=self.cumulative,
            total_trunk=self.total_bd["trunk"],
            total_heads=self.total_bd["heads"],
            total_unembedding=self.total_bd["unembedding"],
            total_compare=self.total_bd["compare"],
            accepted_per_step=list(self.accepted_seq),
            phase_per_step=list(self.phase_seq),
            step_logs=self.logs,
        )

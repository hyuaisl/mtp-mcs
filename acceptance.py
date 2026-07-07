"""
Acceptance model for MTP verification.

  - sample_coin_flips : k=2,...,η 순차 coin flip + 첫 실패에서 break
                        (head 단위의 상세 로그가 필요할 때)
"""

import numpy as np


class CustomAcceptance:
    """
    head별로 다른 수락 확률을 직접 지정.

    a_values: [a_2, a_3, ..., a_{eta_max}] 형태의 배열.
              a_1 은 항상 1 (base head)이므로 생략.
              즉 len(a_values) = eta_max - 1.

    예) eta=4에서 [0.9, 0.7, 0.5, 0.3] 을 주면
        a_2=0.9, a_3=0.7, a_4=0.5, a_5=0.3 (η=4에서는 a_5는 안 쓰임).

    η가 a_values 길이를 초과하면 0을 반환 (그 head는 절대 수락 안 됨).
    """
    name = "custom"
    def __init__(self, a_values):
        # a_values는 a_2부터 시작
        self.a_values = [float(x) for x in a_values]
        for i, a in enumerate(self.a_values):
            if not (0.0 <= a <= 1.0):
                raise ValueError(f"a_{i+2}={a} must be in [0, 1]")

    def a_k(self, k, eta):
        if k <= 1:
            return 1.0
        if k > eta:
            return 0.0
        idx = k - 2  # a_2가 인덱스 0
        if idx >= len(self.a_values):
            return 0.0
        return self.a_values[idx]
    
def build(spec):
    t = spec.get("type", "custom")
    if t == "custom":
        return CustomAcceptance(spec["a_values"])
    raise ValueError(f"Unknown acceptance type: {t}")


def sample_coin_flips(acc, eta, rng):
    """
    k=2..η 순차 coin flip, 첫 실패에서 break.
    상세 로그가 필요할 때만 사용 (느리지만 flip 하나하나가 로그에 남음).

    반환: (accepted, flips_log)
    - flips_log: [{"k":k, "a_k":a_k, "u":u, "accepted":bool}, ...]
    """
    accepted = 1
    flips = []
    for k in range(2, eta + 1):
        threshold = acc.a_k(k, eta)
        u = float(rng.random())
        ok = u < threshold
        flips.append({"k": k, "a_k": threshold, "u": u, "accepted": ok})
        if ok:
            accepted = k
        else:
            break

    return accepted, flips

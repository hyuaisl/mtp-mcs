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

    def mu(self, eta):
        # 일반식: μ = Σ p_k = Σ ∏_{j=1}^k a_j
        prod = 1.0
        total = 0.0
        for k in range(1, eta + 1):
            total += prod
            if k <= eta - 1 and k - 1 < len(self.a_values):
                prod *= self.a_values[k - 1] if (k - 1) >= 0 else 1.0
            # 다음 루프의 p_{k+1} 준비. k번째 루프 끝에서 a_{k+1} 곱해야 함.
            # 여기서는 간단히 재계산
        # 위 로직 복잡하니 compute_pk 사용으로 대체
        from_pk = compute_pk(self, eta).sum()
        return float(from_pk)


def build(spec):
    t = spec.get("type", "custom")
    if t == "custom":
        return CustomAcceptance(spec["a_values"])
    raise ValueError(f"Unknown acceptance type: {t}")


def compute_pk(acc, eta):
    """p_k(η) = ∏_{j=1}^k a_j(η), k=1..η.  길이 η의 numpy array."""
    pk = np.empty(eta, dtype=np.float64)
    prod = 1.0
    for k in range(1, eta + 1):
        prod *= acc.a_k(k, eta)
        pk[k - 1] = prod
    return pk


def compute_pmf(acc, eta):
    """P(A_i = k), k=1..η.  pk - p_{k+1} (p_{η+1}=0)."""
    pk = compute_pk(acc, eta)
    pmf = pk.copy()
    pmf[:-1] -= pk[1:]        # P(A=k) = p_k - p_{k+1}
    # 수치 오차 방지
    pmf = np.clip(pmf, 0.0, None)
    s = pmf.sum()
    if s > 0:
        pmf /= s
    return pmf


def theoretical_moments(acc, eta):
    pk = compute_pk(acc, eta)                            # p_1..p_η
    ks = np.arange(1, eta + 1, dtype=np.float64)
    mu = float(pk.sum())
    mu2 = float(((2 * ks - 1) * pk).sum())
    mu3 = float(((3 * ks * ks - 3 * ks + 1) * pk).sum())
    var = mu2 - mu * mu
    return {"mu": mu, "mu2": mu2, "mu3": mu3, "var": var}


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
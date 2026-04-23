"""
Post-hoc analysis.

저장된 MC run 디렉토리(config.json, summary.jsonl, detailed_sample.json,
aggregates.json)를 읽어 6개 그래프와 summary.txt를 만든다.

1. flops_distribution.png   : Total FLOPs 분포 (전체 trial)
2. steps_and_overshoot.png  : Stopping time S_L와 overshoot O_L 분포
3. breakdown.png            : FLOPs 4-way breakdown (trial간 분산 포함)
4. acceptance_pmf.png       : A_i 경험 PMF vs 이론 PMF (Lemma 5)
5. cumulative_traces.png    : 첫 K trial의 step별 누적 FLOPs 궤적
6. time_to_first_token.png  : step 1 비용 vs 전체 비용 (prefill 비중)
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# 공통 색상 팔레트
C_EMP = "#5b9bd5"     # empirical (파랑)
C_THY = "#ed7d31"     # theoretical (주황)
C_MEAN = "#c00000"    # mean 선 (빨강)
C_P95 = "#ffc000"     # p95 선 (금색)
C_P99 = "#7030a0"     # p99 선 (보라)
C_BD = ["#5b9bd5", "#ed7d31", "#70ad47", "#a5a5a5"]  # breakdown 4색


def load_run(run_dir):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(run_dir, "aggregates.json")) as f:
        agg = json.load(f)
    summaries = []
    with open(os.path.join(run_dir, "summary.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                summaries.append(json.loads(line))
    detailed = None
    dp = os.path.join(run_dir, "detailed_sample.json")
    if os.path.exists(dp):
        with open(dp) as f:
            detailed = json.load(f)
    return {"config": cfg, "aggregates": agg,
            "summaries": summaries, "detailed": detailed}


def _setup_line(agg):
    s = agg["setup"]
    return (f"{s['model']}  |  {s['acceptance']}  |  "
            f"|x0|={s['prompt_length']}  L={s['target_length']}  "
            f"η={s['eta']}  |  n={agg['n_trials']} trials")


# ---------------------------------------------------------------------- #
# 1. Total FLOPs 분포
# ---------------------------------------------------------------------- #
def plot_flops_distribution(summaries, agg, path):
    flops = np.array([s["outcome"]["total_flops"] for s in summaries])
    mean = flops.mean()
    p50 = np.percentile(flops, 50)
    p95 = np.percentile(flops, 95)
    p99 = np.percentile(flops, 99)

    fig, ax = plt.subplots(figsize=(9, 5))
    counts, bins, _ = ax.hist(flops, bins=80, color=C_EMP,
                               alpha=0.8, edgecolor="white", linewidth=0.3)

    # 주요 통계 수직선
    ymax = counts.max() * 1.05
    for val, color, label in [(mean, C_MEAN, f"mean = {mean:.3e}"),
                               (p95, C_P95, f"p95  = {p95:.3e}"),
                               (p99, C_P99, f"p99  = {p99:.3e}")]:
        ax.axvline(val, color=color, linestyle="--", linewidth=2, label=label)
    ax.set_ylim(0, ymax)

    ax.set_xlabel("Total FLOPs per inference")
    ax.set_ylabel("trial count")
    ax.set_title(f"Total FLOPs distribution over {len(flops):,} trials\n"
                 f"{_setup_line(agg)}", fontsize=10)
    ax.xaxis.set_major_formatter(mticker.EngFormatter())
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 2. Steps S_L 와 Overshoot O_L
# ---------------------------------------------------------------------- #
def plot_steps_and_overshoot(summaries, agg, path):
    steps = np.array([s["outcome"]["n_steps"] for s in summaries])
    over = np.array([s["outcome"]["overshoot"] for s in summaries])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # stopping time
    ax1.hist(steps, bins=range(int(steps.min()), int(steps.max()) + 2),
             color=C_EMP, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax1.axvline(steps.mean(), color=C_MEAN, linestyle="--", linewidth=2,
                label=f"mean = {steps.mean():.2f}")
    ax1.axvline(np.percentile(steps, 95), color=C_P95, linestyle=":",
                linewidth=2, label=f"p95  = {np.percentile(steps, 95):.0f}")
    ax1.set_xlabel("number of forward passes  S_L(η)")
    ax1.set_ylabel("trial count")
    ax1.set_title(f"Stopping time distribution\n"
                  f"(η={agg['setup']['eta']}, L={agg['setup']['target_length']})")
    ax1.legend()
    ax1.grid(True, alpha=0.25)

    # overshoot
    bound = agg["overshoot"]["bound_eta_minus_1"]
    bins = np.arange(-0.5, bound + 1.5, 1)
    ax2.hist(over, bins=bins, color=C_EMP, alpha=0.85,
             edgecolor="white", linewidth=0.3, rwidth=0.85)
    ax2.axvline(over.mean(), color=C_MEAN, linestyle="--", linewidth=2,
                label=f"mean = {over.mean():.3f}")
    ax2.axvline(bound, color=C_P99, linestyle=":", linewidth=2,
                label=f"bound (η-1) = {bound}")
    ax2.set_xticks(range(0, bound + 1))
    ax2.set_xlabel("overshoot  O_L = Y_{S_L} − L")
    ax2.set_ylabel("trial count")
    ax2.set_title(f"Overshoot distribution\n(Lemma 6: 0 ≤ O_L ≤ η−1)")
    ax2.legend()
    ax2.grid(True, alpha=0.25)

    fig.suptitle(_setup_line(agg), fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 3. FLOPs breakdown: mean + IQR
# ---------------------------------------------------------------------- #
def plot_breakdown(summaries, agg, path):
    """
    trial마다 4가지 breakdown 합계가 다르므로, 단순 평균이 아니라
    분포 정보(mean, IQR, min/max)를 한 그림에 보여준다.
    """
    names = ["trunk", "heads", "unembedding", "compare"]
    data = {n: np.array([s["breakdown"][n] for s in summaries]) for n in names}

    means = [data[n].mean() for n in names]
    total = sum(means) or 1
    pct = [100 * m / total for m in means]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5),
                                    gridspec_kw={"width_ratios": [1.0, 1.4]})

    # 왼쪽: 평균 기준 가로 stacked bar — 비율을 한 줄로
    left = 0
    for n, m, p, c in zip(names, means, pct, C_BD):
        ax1.barh(0, m, left=left, color=c, edgecolor="white",
                 linewidth=1, label=f"{n}  ({p:.2f}%)")
        if p > 3:
            ax1.text(left + m/2, 0, f"{p:.1f}%", ha="center", va="center",
                     color="white", fontweight="bold", fontsize=10)
        left += m
    ax1.set_yticks([])
    ax1.set_xlim(0, total)
    ax1.set_xlabel("mean FLOPs per inference")
    ax1.set_title("Mean FLOPs breakdown")
    ax1.xaxis.set_major_formatter(mticker.EngFormatter())
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25),
               ncol=2, frameon=False)

    # 오른쪽: 각 카테고리의 trial별 평균과 [min, max] 범위
    xs = np.arange(len(names))
    mins = [data[n].min() for n in names]
    maxs = [data[n].max() for n in names]
    stds = [data[n].std() for n in names]

    bars = ax2.bar(xs, means, color=C_BD, edgecolor="white",
                   linewidth=1.2, width=0.6, alpha=0.9)
    # min~max range를 수직선으로
    for x, mn, mx in zip(xs, mins, maxs):
        ax2.vlines(x, mn, mx, color="black", linewidth=1.5, alpha=0.7)
        ax2.hlines([mn, mx], x - 0.12, x + 0.12,
                   color="black", linewidth=1.5, alpha=0.7)
    # 평균값 텍스트
    for x, m, s in zip(xs, means, stds):
        ax2.text(x, m, f"{m:.2e}\n±{s:.2e}", ha="center", va="bottom",
                 fontsize=8)

    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("FLOPs per inference  (log scale)")
    ax2.set_title("Per-category mean and min–max range")
    ax2.yaxis.set_major_formatter(mticker.EngFormatter())
    ax2.grid(True, axis="y", alpha=0.25, which="both")

    fig.suptitle(_setup_line(agg), fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 4. A_i 경험 PMF vs 이론 PMF (Lemma 5)
# ---------------------------------------------------------------------- #
def plot_acceptance_pmf(agg, path):
    """
    매 step(2+)의 A_i 분포를 경험 vs 이론으로 비교.
    PMF 샘플링이 이론과 일치함을 확인하고, 분포의 모양을 직관적으로 보여준다.
    """
    ap = agg["accepted_per_step"]
    emp = {int(k): float(v) for k, v in ap.get("empirical_pmf", {}).items()}
    thy = {int(k): float(v) for k, v in ap.get("theoretical_pmf", {}).items()}
    th_mom = ap.get("theoretical_moments", {})
    eta = agg["setup"]["eta"]

    xs = sorted(emp.keys()) if emp else list(range(1, eta + 1))
    emp_vals = [emp.get(k, 0) for k in xs]
    thy_vals = [thy.get(k, 0) for k in xs]

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.38
    x_arr = np.array(xs, dtype=float)
    ax.bar(x_arr - width/2, emp_vals, width=width,
           color=C_EMP, edgecolor="white", linewidth=1,
           label="empirical")
    ax.bar(x_arr + width/2, thy_vals, width=width,
           color=C_THY, edgecolor="white", linewidth=1,
           label="theoretical (Lemma 5)")

    for x, e, t in zip(xs, emp_vals, thy_vals):
        ax.text(x - width/2, e + 0.005, f"{e:.3f}",
                ha="center", va="bottom", fontsize=8, color="#333")
        ax.text(x + width/2, t + 0.005, f"{t:.3f}",
                ha="center", va="bottom", fontsize=8, color="#333")

    # 모멘트 비교 박스
    mu_emp = ap.get("mean_when_verified", 0)
    var_emp = ap.get("var_when_verified", 0)
    if th_mom:
        txt = (
            f"         theory    empirical\n"
            f"μ      = {th_mom['mu']:7.4f}  {mu_emp:7.4f}\n"
            f"Var    = {th_mom['var']:7.4f}  {var_emp:7.4f}\n"
            f"μ₂     = {th_mom['mu2']:7.4f}\n"
            f"μ₃     = {th_mom['mu3']:7.4f}"
        )
        ax.text(0.98, 0.98, txt, transform=ax.transAxes, fontsize=9,
                verticalalignment="top", horizontalalignment="right",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.45",
                          facecolor="#fafafa", alpha=0.95,
                          edgecolor="gray", linewidth=0.7))

    ax.set_xticks(xs)
    ax.set_xlabel("tokens accepted per verified step  A_i")
    ax.set_ylabel("probability")
    ax.set_title(f"Acceptance distribution: empirical vs theoretical\n"
                 f"{_setup_line(agg)}", fontsize=10)
    ax.set_ylim(0, max(max(emp_vals), max(thy_vals)) * 1.25)
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 5. 누적 FLOPs 궤적 (한 inference가 어떻게 전개되는가)
# ---------------------------------------------------------------------- #
def plot_cumulative_traces(detailed, agg, path, max_traces=30):
    trials = detailed.get("trials", [])[:max_traces]
    if not trials:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    # 궤적들
    max_step = 0
    for tr in trials:
        xs = [s["step"] for s in tr["step_logs"]]
        ys = [s["cumulative_flops"] for s in tr["step_logs"]]
        ax.plot(xs, ys, color=C_EMP, alpha=0.35, linewidth=1)
        if xs[-1] > max_step:
            max_step = xs[-1]
        # 종료 지점 마커
        ax.plot(xs[-1], ys[-1], "o", color=C_MEAN, markersize=4, alpha=0.6)

    # 평균 궤적 (step별 평균)
    step_to_cum = {}
    for tr in trials:
        for s in tr["step_logs"]:
            step_to_cum.setdefault(s["step"], []).append(s["cumulative_flops"])
    avg_xs = sorted(step_to_cum.keys())
    avg_ys = [np.mean(step_to_cum[x]) for x in avg_xs]
    ax.plot(avg_xs, avg_ys, color=C_THY, linewidth=2.5,
            label=f"mean trajectory over {len(trials)} trials", zorder=10)

    # step 1 강조
    ax.axvspan(0.5, 1.5, color="#ffe699", alpha=0.3, zorder=0)
    ax.text(1, ax.get_ylim()[1] * 0.02, "step 1\n(predict only)",
            ha="center", va="bottom", fontsize=9, color="#665c00")

    ax.set_xlabel("step index  i")
    ax.set_ylabel("cumulative FLOPs")
    ax.set_title(f"Per-inference cumulative FLOPs trajectories "
                 f"(first {len(trials)} trials)\n{_setup_line(agg)}",
                 fontsize=10)
    ax.yaxis.set_major_formatter(mticker.EngFormatter())
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 6. Time to first token  vs  전체 inference 시간
# ---------------------------------------------------------------------- #
def plot_time_to_first_token(summaries, detailed, agg, path):
    """
    Step 1은 첫 번째 토큰이 나오는 순간 = TTFT.
    이후 step들은 generation time. 이 둘의 관계를 보여준다.
    """
    if not detailed or not detailed.get("trials"):
        return

    ttft = []           # step 1 FLOPs
    generation = []     # step 2+ 합계
    total = []
    for tr in detailed["trials"]:
        if not tr.get("step_logs"):
            continue
        step1 = tr["step_logs"][0]["flops"]["total"]
        total_flops = tr["outcome"]["total_flops"]
        ttft.append(step1)
        generation.append(total_flops - step1)
        total.append(total_flops)

    ttft = np.array(ttft)
    generation = np.array(generation)
    total = np.array(total)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # 왼쪽: TTFT와 generation을 trial마다 scatter
    ax1.scatter(ttft, generation, alpha=0.4, s=18, color=C_EMP,
                edgecolor="white", linewidth=0.3)
    ax1.set_xlabel("TTFT (step 1 FLOPs)")
    ax1.set_ylabel("generation FLOPs  (step 2 .. S_L)")
    ax1.set_title("TTFT vs generation cost per trial")
    ax1.xaxis.set_major_formatter(mticker.EngFormatter())
    ax1.yaxis.set_major_formatter(mticker.EngFormatter())
    ax1.grid(True, alpha=0.25)

    # 오른쪽: TTFT 비중 분포
    share = 100 * ttft / total
    ax2.hist(share, bins=40, color=C_EMP, alpha=0.85,
             edgecolor="white", linewidth=0.3)
    ax2.axvline(share.mean(), color=C_MEAN, linestyle="--", linewidth=2,
                label=f"mean = {share.mean():.2f}%")
    ax2.set_xlabel("TTFT share of total FLOPs (%)")
    ax2.set_ylabel("trial count")
    ax2.set_title("How much of total cost is step 1?")
    ax2.legend()
    ax2.grid(True, alpha=0.25)

    fig.suptitle(_setup_line(agg), fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 7. Head별 reject rate (coin flip 모드일 때만 의미 있음)
# ---------------------------------------------------------------------- #
def plot_head_reject_rate(detailed, agg, path):
    """
    use_coin_flips=True로 돌린 run의 detailed_sample에서,
    각 head 위치 k=2,...,η에 대해 경험 수락률 â_k를 집계.
    a_k (설정된 확률)과 함께 bar chart로 비교.
    """
    eta = agg["setup"]["eta"]
    # k별 accept/total 카운트
    accept = {k: 0 for k in range(2, eta + 1)}
    total = {k: 0 for k in range(2, eta + 1)}
    for tr in detailed.get("trials", []):
        for step in tr.get("step_logs", []):
            flips = step.get("coin_flips")
            if not flips:
                continue
            for f in flips:
                k = int(f["k"])
                if k in total:
                    total[k] += 1
                    if f["accepted"]:
                        accept[k] += 1

    if sum(total.values()) == 0:
        # coin flip 기록이 없음 (PMF 모드) → 그림 생성 안 함
        return False

    xs = list(range(2, eta + 1))
    emp_a_k = [accept[k] / total[k] if total[k] else 0 for k in xs]
    emp_reject = [1 - a for a in emp_a_k]

    # 설정된 a_k (이론값): detailed에서 첫 flip 기록 찾아 a_k 사용
    configured_a_k = {}
    for tr in detailed.get("trials", []):
        for step in tr.get("step_logs", []):
            for f in step.get("coin_flips", []) or []:
                configured_a_k[int(f["k"])] = float(f["a_k"])
        if len(configured_a_k) >= len(xs):
            break
    conf_a_k = [configured_a_k.get(k, 0) for k in xs]
    conf_reject = [1 - a for a in conf_a_k]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # 왼쪽: accept rate 경험 vs 설정
    width = 0.38
    x_arr = np.array(xs, dtype=float)
    ax1.bar(x_arr - width/2, emp_a_k, width=width,
            color=C_EMP, edgecolor="white", linewidth=1,
            label="empirical â_k")
    ax1.bar(x_arr + width/2, conf_a_k, width=width,
            color=C_THY, edgecolor="white", linewidth=1,
            label="configured a_k")
    for x, e, c in zip(xs, emp_a_k, conf_a_k):
        ax1.text(x - width/2, e, f"{e:.3f}", ha="center", va="bottom", fontsize=8)
        ax1.text(x + width/2, c, f"{c:.3f}", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, 1.12)
    ax1.set_xticks(xs)
    ax1.set_xlabel("head index  k")
    ax1.set_ylabel("accept rate")
    ax1.set_title("Per-head accept rate: empirical vs configured")
    ax1.legend(loc="lower left")
    ax1.grid(True, axis="y", alpha=0.25)

    # 오른쪽: reject rate + flip count
    ax2.bar(x_arr - width/2, emp_reject, width=width,
            color=C_EMP, edgecolor="white", linewidth=1,
            label="empirical 1 − â_k")
    ax2.bar(x_arr + width/2, conf_reject, width=width,
            color=C_THY, edgecolor="white", linewidth=1,
            label="configured 1 − a_k")
    # flip이 몇 번 일어났는지 위에 표시 (head가 뒤로 갈수록 급감)
    ymax = max(max(emp_reject), max(conf_reject), 0.01) * 1.25
    for x, t in zip(xs, [total[k] for k in xs]):
        ax2.text(x, ymax * 0.95, f"n={t}", ha="center", va="top",
                 fontsize=8, color="#666")
    ax2.set_ylim(0, ymax)
    ax2.set_xticks(xs)
    ax2.set_xlabel("head index  k")
    ax2.set_ylabel("reject rate")
    ax2.set_title("Per-head reject rate (n = coin flips reaching that head)")
    ax2.legend(loc="upper left")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(_setup_line(agg), fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------- #
# Summary 텍스트
# ---------------------------------------------------------------------- #
def _write_summary_txt(agg, path):
    s = agg["setup"]
    lines = [
        "=== MC run summary ===",
        f"model          : {s['model']}",
        f"acceptance     : {s['acceptance']}",
        f"prompt_length  : {s['prompt_length']}",
        f"target_length L: {s['target_length']}",
        f"eta            : {s['eta']}",
        f"n_trials       : {agg['n_trials']}  (seed={agg['seed']})",
        f"elapsed        : {agg['elapsed_sec']:.2f}s",
        "",
        "-- total FLOPs per inference --",
    ]
    for k, v in agg["total_flops"].items():
        lines.append(f"  {k:5s} : {v:.4e}")
    lines += ["", "-- stopping time S_L --"]
    for k, v in agg["n_steps"].items():
        lines.append(f"  {k:5s} : {v}")
    lines += ["", "-- overshoot O_L --"]
    for k, v in agg["overshoot"].items():
        lines.append(f"  {k:25s} : {v}")
    lines += ["", "-- FLOPs breakdown (mean) --"]
    total = sum(agg["breakdown_mean"].values()) or 1
    for k, v in agg["breakdown_mean"].items():
        lines.append(f"  {k:12s} : {v:.4e}  ({100*v/total:5.2f}%)")
    lines += ["", "-- acceptance (step 2+) --"]
    ap = agg["accepted_per_step"]
    if "theoretical_moments" in ap:
        tm = ap["theoretical_moments"]
        lines.append(f"  theory μ    : {tm['mu']:.4f}")
        lines.append(f"  theory Var  : {tm['var']:.4f}")
    lines.append(f"  empirical μ : {ap['mean_when_verified']:.4f}")
    if "var_when_verified" in ap:
        lines.append(f"  empir. Var  : {ap['var_when_verified']:.4f}")
    lines.append(f"  histogram   : {ap['histogram']}")
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------- #
# 전체 실행
# ---------------------------------------------------------------------- #
def analyze_run(run_dir, outdir=None):
    if outdir is None:
        outdir = os.path.join(run_dir, "plots")
    os.makedirs(outdir, exist_ok=True)

    run = load_run(run_dir)
    summaries, agg, detailed = run["summaries"], run["aggregates"], run["detailed"]

    plot_flops_distribution(summaries, agg,
                             os.path.join(outdir, "flops_distribution.png"))
    plot_steps_and_overshoot(summaries, agg,
                              os.path.join(outdir, "steps_and_overshoot.png"))
    plot_breakdown(summaries, agg, os.path.join(outdir, "breakdown.png"))
    plot_acceptance_pmf(agg, os.path.join(outdir, "acceptance_pmf.png"))
    if detailed:
        plot_cumulative_traces(detailed, agg,
                                os.path.join(outdir, "cumulative_traces.png"))
        plot_time_to_first_token(summaries, detailed, agg,
                                  os.path.join(outdir, "time_to_first_token.png"))
        # use_coin_flips=True 로 돌린 run에서만 그림 생성됨
        plot_head_reject_rate(detailed, agg,
                               os.path.join(outdir, "head_reject_rate.png"))
    _write_summary_txt(agg, os.path.join(outdir, "summary.txt"))
    return outdir
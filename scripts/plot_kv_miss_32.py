#!/usr/bin/env python3
"""Plot expected MTP FLOPs and standard deviations under step-wise KV misses.

Use with the *original* MTP Monte Carlo project after StepLog saving has been
restored: results3/{task}/configs__{model}{run_suffix}/{kv,no_kv}/
head{eta}_steps.jsonl.gz.

Statistical model
-----------------
For trial t, step i, and miss probability p, let
  H_ti = FLOPs with KV caching, M_ti = FLOPs with full recomputation.
  B_ti ~ Bernoulli(p), independently across steps, conditional on the shared
  acceptance trace A_t. Then total cost is
  T_t = sum_i [H_ti + B_ti (M_ti - H_ti)].

Define C_t = sum_i [(1-p)*H_ti + p*M_ti]
       D_t = sum_i (M_ti - H_ti)^2.
Then
  E[T]   = E_A[C_t]
  Var(T) = Var_A(C_t) + p*(1-p)*E_A[D_t].

The variance decomposition includes *both* acceptance-trace variability and
independent per-step cache-miss variability. Initial predict-only steps have
H=M in the supplied code and hence add no random cache-miss variance.

Important: this is the user-specified independent full-context miss model, NOT
vLLM prefix-cache hit rates or actual memory-scheduler preemption statistics.

Output: one JSON file per model and task (graph_cache_miss_step_sd/json/) and one combined two-model plot (PDF and PNG,
graph_cache_miss_extra/).
Default band matches the original PGF: mean -> mean + 3 standard deviations.

Example:
  python scripts/plot_kv_miss_32.py \\
      --data-root results3 --eta-end 32 --miss-probability 0.3
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}',
    'font.family': 'serif',
    'font.size': 17,
    'axes.labelsize': 17,
    'xtick.labelsize': 17,
    'ytick.labelsize': 17,
    'legend.fontsize': 15,
    'lines.linewidth': 1.8,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

STYLES = {
    'book':  {'color':'#84592b', 'ls':'-',              'marker':'D', 'alpha':0.25, 'label':'Book'},
    'code':  {'color':'#743014', 'ls':'--',             'marker':'s', 'alpha':0.40, 'label':'Code'},
    'robot': {'color':'#442d1c', 'ls':'-.',             'marker':'^', 'alpha':0.25, 'label':'Robot'},
    'byte':  {'color':'#8b6220', 'ls':':',              'marker':'o', 'alpha':0.25, 'label':'Byte'},
    'chat':  {'color':'#96966e', 'ls':(0,(3,1,1,1)),   'marker':'>', 'alpha':0.25, 'label':'Chat'},
}
ORDER = ('book','code','robot','byte','chat')
MODEL_LABELS = {
    'llama2_7b':'Llama2-7B', 'llama2_70b':'Llama2-70B',
    'llama2_13b':'Llama2-13B', 'llama3_2_1b':'Llama3.2-1B'
}

@dataclass(frozen=True)
class Point:
    eta: int
    mean: float
    std: float
    acceptance_var: float
    cache_var: float
    n_trials: int


def locate_run_dir(data_root: Path, task: str, model: str, run_suffix: str) -> Path:
    path = data_root / task / f'configs__{model}{run_suffix}'
    if not path.is_dir():
        raise FileNotFoundError(f'Experiment directory not found: {path}')
    return path


def _paired_trial_data(hit_file: Path, miss_file: Path, p: float) -> Point:
    """Compute exact mixture moments from paired acceptance traces in one pass.

    Reads one JSON line per trial from both gzip files without loading all
    steps into memory. The only stored arrays are trial-level scalar totals.
    """
    if not hit_file.is_file() or not miss_file.is_file():
        missing = [str(f) for f in (hit_file, miss_file) if not f.is_file()]
        raise FileNotFoundError('Missing paired step logs: ' + ', '.join(missing))
    conditional_means = []
    squared_differences = []
    with gzip.open(hit_file, 'rt', encoding='utf-8') as h, \
         gzip.open(miss_file, 'rt', encoding='utf-8') as m:
        for trial_index, (h_line, m_line) in enumerate(
            itertools.zip_longest(h, m, fillvalue=None)
        ):
            if h_line is None or m_line is None:
                raise ValueError(f'Inconsistent trial counts: {hit_file}, {miss_file}')
            hit_trial = json.loads(h_line)
            miss_trial = json.loads(m_line)
            if hit_trial.get('trial') != miss_trial.get('trial'):
                raise ValueError(f'Trial index mismatch at line {trial_index + 1}')
            h_steps = hit_trial['step_logs']
            m_steps = miss_trial['step_logs']
            if len(h_steps) != len(m_steps):
                raise ValueError(f'Different step counts in trial {trial_index}')
            mean_total = 0.0
            delta2_total = 0.0
            for step_index, (hs, ms) in enumerate(zip(h_steps, m_steps)):
                # Both modes must have exactly the same stochastic acceptance trace.
                for field in ('step', 'phase', 'm', 'new_len',
                              'Y_before', 'Y_after', 'accepted'):
                    if hs.get(field) != ms.get(field):
                        raise ValueError(
                            f'Acceptance/step mismatch trial={trial_index} '
                            f'step={step_index}, field={field}. '
                            'Run both modes with the SAME seed and config.'
                        )
                f_hit = float(hs['flops']['total'])
                f_miss = float(ms['flops']['total'])
                delta = f_miss - f_hit
                mean_total += f_hit + p * delta
                # The first prefill step is deterministic in the original code.
                # In a correct run delta == 0 there.
                delta2_total += delta * delta
            conditional_means.append(mean_total)
            squared_differences.append(delta2_total)

    if not conditional_means:
        raise ValueError('No Monte Carlo trials in ' + str(hit_file))
    c = np.asarray(conditional_means, dtype=np.float64)
    d2 = np.asarray(squared_differences, dtype=np.float64)
    # Population SD (ddof=0) is consistent with the original aggregates.json.
    acceptance_var = float(np.var(c, ddof=0))
    cache_var = float(p * (1.0 - p) * np.mean(d2))
    variance = max(0.0, acceptance_var + cache_var)
    name = hit_file.name
    return Point(
        eta=int(name.split('_', 1)[0].replace('head','')),
        mean=float(np.mean(c)),
        std=float(np.sqrt(variance)),
        acceptance_var=acceptance_var,
        cache_var=cache_var,
        n_trials=len(c),
    )


def load_series(root: Path, task: str, model: str, suffix: str,
                eta_end: int, p: float, allow_partial: bool) -> list[Point]:
    run_dir = locate_run_dir(root, task, model, suffix)
    out = []
    for eta in range(1, eta_end + 1):
        h_file = run_dir / 'kv' / f'head{eta}_steps.jsonl.gz'
        m_file = run_dir / 'no_kv' / f'head{eta}_steps.jsonl.gz'
        if not h_file.exists() or not m_file.exists():
            if allow_partial and eta != 1:
                continue
            raise FileNotFoundError(
                f'Need BOTH logs for eta={eta}:\n  {h_file}\n  {m_file}\n'
                'Run python scripts/run_sets.py --modes no_kv kv --eta-end 32 first.'
            )
        point = _paired_trial_data(h_file, m_file, p)
        if point.eta != eta:
            raise ValueError(f'Wrong eta in filename: {h_file}')
        out.append(point)
        print(f'[loaded] {model}/{task} eta={eta:2d}: '
              f'{point.n_trials:,} trials, '
              f'mean={point.mean:.5g}, std={point.std:.5g}', flush=True)
    if not out or out[0].eta != 1:
        raise ValueError('eta=1 is required for correct J(eta)/J(1) normalization.')
    trial_counts = set(pt.n_trials for pt in out)
    if len(trial_counts) > 1:
        raise ValueError(f'Inconsistent number of trials for model={model}, task={task}: {trial_counts}')
    return out


def save_json(path: Path, points: list[Point], p: float, model: str, task: str) -> None:
    """One row per head count. Values are rounded to 12 significant digits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    j1 = points[0].mean
    g = lambda v: float(f'{v:.12g}')
    rows = [{'eta': a.eta,
             'mean_flops': g(a.mean), 'std_flops': g(a.std), 'variance_flops2': g(a.std*a.std),
             'acceptance_variance_flops2': g(a.acceptance_var), 'cache_miss_variance_flops2': g(a.cache_var),
             'normalized_mean': g(a.mean/j1), 'normalized_std': g(a.std/j1),
             'normalized_mean_plus_3std': g((a.mean+3*a.std)/j1)} for a in points]
    data = {'model': model, 'task': task, 'miss_probability': p, 'n_trials': points[0].n_trials, 'rows': rows}
    path.write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')


def plot_combined(series: dict[tuple[str,str], list[Point]],
                  models: list[str], tasks: list[str], eta_end: int,
                  band: str, optimum_by: str, output_pdf: Path) -> None:
    ncols = len(models)
    fig, axs = plt.subplots(1, ncols, figsize=(7.0*ncols, 4.95), sharey=True)
    axes = np.atleast_1d(axs)
    ymax = 1.0
    for ax, model in zip(axes, models):
        for task in ORDER:
            if task not in tasks or (model,task) not in series:
                continue
            points = series[model,task]
            st = STYLES[task]
            eta = np.asarray([p.eta for p in points])
            base = points[0].mean
            mean = np.asarray([p.mean/base for p in points])
            sd = np.asarray([p.std/base for p in points])
            upper = mean + 3.0 * sd
            lower = mean
            if band == 'pm1':
                lower, upper = mean-sd, mean+sd
            elif band == 'pm3':
                lower, upper = mean-3*sd, mean+3*sd
            if band != 'none':
                ax.fill_between(eta, lower, upper, color=st['color'],
                                alpha=st['alpha'], edgecolor='gray',
                                linewidth=0.5, zorder=1)
                ymax = max(ymax, float(np.max(upper)))
            else:
                ymax = max(ymax, float(np.max(mean)))
            ax.plot(eta, mean, color=st['color'], linestyle=st['ls'],
                    marker=st['marker'], markersize=6, linewidth=1.8,
                    label=st['label'], zorder=3)
            metric = mean if optimum_by=='mean' else mean+3*sd
            best = int(np.argmin(metric))
            ax.vlines(int(eta[best]), 0, float(mean[best]),
                      color='black', linewidth=1, zorder=4)
            ax.plot(int(eta[best]), float(mean[best]), linestyle='None',
                    marker=st['marker'], markerfacecolor='white',
                    markeredgecolor='black', markeredgewidth=1.4,
                    markersize=8, zorder=6)
            print(f'[best] {MODEL_LABELS.get(model,model)}/{task}: '
                  f'eta*={eta[best]} by {optimum_by}')
        ax.set_xlim(0.1, eta_end+0.9)
        ax.set_xticks(np.arange(1,eta_end+1))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax.grid(True, linestyle='--', color='#b0b0b0', alpha=0.6, linewidth=0.8)
        ax.set_xlabel(r'Number of Heads ($\boldsymbol{\eta}$)')
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            legend=ax.legend(handles[::-1],labels[::-1],loc='upper center',
                             bbox_to_anchor=(0.50,0.985),frameon=True,
                             fancybox=True,framealpha=0.90,edgecolor='#d0d0d0',
                             handlelength=2.0,borderpad=0.35,labelspacing=0.25)
            legend.get_frame().set_linewidth(1.0)
        ax.text(0.97,0.94,MODEL_LABELS.get(model,model),transform=ax.transAxes,
                ha='right',va='top',fontsize=15,fontweight='bold',
                bbox={'boxstyle':'round,pad=0.2','facecolor':'white',
                      'edgecolor':'black','linewidth':1.0,'alpha':0.92},zorder=10)
    axes[0].set_ylabel(r'$\boldsymbol{J(\eta)\,/\,J(1)}$')
    for ax in axes[1:]:
        ax.tick_params(axis='y',which='both',left=False,right=False,labelleft=False)
        ax.yaxis.offsetText.set_visible(False)
    # Large 3sigma bands should remain visible rather than be clipped by the
    # old KV-only y-axis range (which did not include actual miss variance).
    y_top = max(1.2, math.ceil((ymax+0.07)*5)/5)
    for ax in axes:
        ax.set_ylim(0.0, y_top)
    fig.subplots_adjust(left=0.055,right=0.995,bottom=0.135,
                        top=0.720,wspace=0.040 if ncols>1 else 0.0)
    output_pdf.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output_pdf,format='pdf',bbox_inches='tight')
    png=output_pdf.with_suffix('.png')
    fig.savefig(png,format='png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print(f'[saved] {output_pdf}')
    print(f'[saved] {png}')


def main():
    ap=argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root',type=Path,default=Path('results3'))
    ap.add_argument('--out-dir',type=Path,default=None,help='JSON output (default: DATA_ROOT/graph_cache_miss_step_sd)')
    ap.add_argument('--fig-dir',type=Path,default=None,help='figure output (default: DATA_ROOT/graph_cache_miss_extra)')
    ap.add_argument('--miss-probability',type=float,default=0.3)
    ap.add_argument('--eta-end',type=int,default=32)
    ap.add_argument('--models',nargs='+',default=['llama2_7b','llama2_70b'])
    ap.add_argument('--tasks',nargs='+',choices=ORDER,default=list(ORDER))
    ap.add_argument('--run-suffix',default='_json_in285_out100')
    ap.add_argument('--band',choices=['upper3','pm1','pm3','none'],default='upper3',
                    help='upper3 matches PGF (mean to mean+3sigma)')
    ap.add_argument('--optimum-by',choices=['mean','risk'],default='mean')
    ap.add_argument('--allow-partial',action='store_true',
                    help='Allow missing head>1 files (for small test runs only)')
    args=ap.parse_args()
    if not (0 <= args.miss_probability <= 1):
        ap.error('miss probability must be between 0 and 1')
    if args.eta_end<1:
        ap.error('--eta-end must be >= 1')
    output_dir = args.out_dir or args.data_root/'graph_cache_miss_step_sd'
    fig_dir = args.fig_dir or args.data_root/'graph_cache_miss_extra'
    results = {}
    for model in args.models:
        for task in args.tasks:
            points = load_series(args.data_root,task,model,args.run_suffix,
                                 args.eta_end,args.miss_probability,args.allow_partial)
            results[model,task] = points
            save_json(output_dir/'json'/f'{model}_{task}_miss{int(round(args.miss_probability*100)):03d}.json',
                      points,args.miss_probability,model,task)
    basename=(f"{'_'.join(args.models)}_combined_tasks_miss"
              f"{int(round(args.miss_probability*100)):03d}_eta{args.eta_end}_"
              f"mean_3std_stepwise.pdf")
    plot_combined(results,args.models,args.tasks,args.eta_end,args.band,
                  args.optimum_by,fig_dir/basename)
    print(f'[done] JSON directory: {output_dir/"json"}')
    print('[model] independent Bernoulli cache miss at each decoding step, '
          'paired acceptance traces; band uses actual mixture SD (not SD interpolation)')

if __name__=='__main__':
    main()


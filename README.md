# MTP Monte Carlo Simulator

This repository contains a Monte Carlo simulator for estimating the FLOPs cost of
Multi-Token Prediction (MTP) inference.

It simulates how many tokens are accepted at each MTP step and measures the total
FLOPs required to generate a fixed number of output tokens. Every step can be
counted in two modes: without a KV cache (`no_kv`, the whole context is
recomputed) and with a KV cache (`kv`, only the new tokens are computed). The
paper's Monte Carlo results mix the two modes to model cache misses; see
[KV-Cache Miss Experiment](#kv-cache-miss-experiment).

---

## Repository Layout

```text
mtp-mcs/
├── flops.py                  # FLOPs model for trunk, heads, unembedding, compare (no_kv and kv)
├── acceptance.py             # Acceptance probability model
├── state_machine.py          # Step-by-step MTP inference simulation
├── monte_carlo.py            # Repeated Monte Carlo trials, aggregation, and step logs
├── configs/                  # Model configs and task probability configs
├── scripts/
│   ├── run_sets.py           # Sweeps over tasks, models, head counts, and modes
│   ├── run_mc.py             # One simulation from one config
│   ├── plot_kv_miss_32.py    # KV-miss experiment: mean and standard deviations (SDs) from the step logs
│   ├── plot_kv_miss_paper.py # KV-miss experiment: paper figures
│   ├── kv_miss_result.py     # KV-miss experiment: optimal head counts per miss probability
│   ├── draw_3types_graph.py, draw_3types_32eta_graph.py, make_opt_head_graph.py
│   │                         # earlier figures from the aggregates (no cache misses)
│   └── heads_accept_probability.py, real_heads_prob.py, byte_prob.py
│                             # acceptance-profile plots and fits
└── results3.zip              # Results of the KV-miss experiment; unzip to results3/ (see below)
```

---

## Requirements

- Python 3 with `numpy` for the simulation (`run_sets.py`, `run_mc.py`,
  `kv_miss_result.py`).
- `matplotlib` for the figures. The figure scripts render text with LaTeX
  (`text.usetex`), so a LaTeX installation with `latex`, `amsmath`, and the
  `newtx` fonts (`newtxtext`, `newtxmath`) is also needed; without it they fail
  when the first figure is saved.
- `scipy` only for the acceptance-profile fits (`real_heads_prob.py`,
  `byte_prob.py`).

The results in `results3/` were produced with Python 3.12, numpy 2.5.4, and
matplotlib 3.11.2.

---

## Experiment Flow

### 1. Load model and task configuration

Each experiment uses two kinds of configuration files.

Model configuration files define architectural parameters such as hidden size,
intermediate size, number of layers, number of attention heads, and vocabulary
size.

Task configuration files define the simulation setting:

- task name
- prompt length
- target output length
- maximum number of MTP heads
- survival probabilities
- number of Monte Carlo trials and the random seed

The task configs contain `p_values` and `a_values`.

- `p_values[k]` represents the joint survival probability up to a certain head.
- `a_values[k]` represents the conditional acceptance probability used during
  Monte Carlo sampling.

The five task configs (`configs/{book,code,robot,byte,chat}_custom.json`) use a
prompt of 285 tokens, a target output of 100 tokens, 100,000 trials, and seed 42.

---

### 2. Sweep over head counts and modes

`run_sets.py` runs the same task/model pair while changing the number of MTP
heads from `1` to `--eta-end` (at most the `eta` of the task config), for each
mode in `--modes` (`no_kv`, `kv`, or both).

For example, with `--eta-end 32` the simulator runs experiments for:

```text
head1, head2, head3, ..., head32
```

Each head count is simulated independently. Because every run starts from the
same seed, the `no_kv` and `kv` runs of one head count draw the same accepted
tokens; only the FLOPs differ.

---

### 3. Simulate MTP generation with a state machine

The core simulation is implemented in `state_machine.py`.

Each trial simulates generation until the accepted output length reaches the
target length.

There are two phases.

#### First step: `predict_only`

The first step only generates draft tokens. Since there is no previous draft to
verify yet, no acceptance sampling is performed.

The FLOPs include:

- shared trunk computation
- MTP head computation
- unembedding for `eta` draft tokens

#### Later steps: `predict_and_verify`

From the second step onward, the simulator verifies the draft tokens generated
by the previous step.

At each verification step:

1. The model computes predictions for the current MTP heads.
2. The simulator samples how many tokens are accepted using `a_values`.
3. The accepted token count is added to the generated output length.
4. FLOPs are accumulated for that step.

---

## FLOPs Model

The FLOPs of a step are separated into four components:

```text
trunk + heads + unembedding + compare
```

The context length of a step is `m = prompt + Y + eta` (`Y` = accepted output
tokens so far); the first step sees only the prompt.

### Trunk and heads

The shared transformer trunk is computed once per step, and all `eta` MTP heads
are computed on the same input. How many tokens a step computes depends on the
mode:

- `no_kv`: all `m` tokens are recomputed at every step.
- `kv`: only the `eta` new tokens are computed, attending to the `m` visible
  positions.

The first `predict_only` step is a full computation of the prompt in both modes,
so both modes have the same cost there.

Attention FLOPs count causal attention: `q` new tokens over `m` positions form
`q * (m - q) + q * (q + 1) / 2` query-key pairs.

### Unembedding

The baseline verification step assumes that every head predicts every draft
position.

Therefore, verification unembedding is counted as:

```text
eta ** 2
```

The first `predict_only` step only produces the initial draft, so it uses:

```text
eta
```

unembedding vectors.

### Compare

The compare cost represents greedy verification of the draft tokens.

---

## Monte Carlo Sampling

For each trial, the simulator repeatedly samples accepted token counts until the
target output length is reached.

Acceptance is sampled using the task-specific `a_values`.

For a given verification step, the simulator checks heads in order and stops at
the first rejection. This produces the number of accepted tokens for that step.

Because acceptance is stochastic, many trials are repeated and then aggregated.

---

## Output Structure

Each head-count experiment saves its config, its aggregates, and the log of
every step:

```text
results3/<task>/configs__<model>_json_in285_out100/{no_kv,kv}/
├── head1_config.json
├── head1_aggregates.json
├── head1_steps.jsonl.gz
├── ...
└── head32_steps.jsonl.gz
```

`head*_aggregates.json` contains:

- mean total FLOPs
- standard deviation
- trunk / heads / unembedding / compare breakdown
- number of steps
- empirical accepted-token distribution

`head*_steps.jsonl.gz` has one line per trial with the FLOPs and accepted tokens
of every step. These files are large (about 116 GB for the whole experiment) and
are not included in `results3.zip`.

---

## KV-Cache Miss Experiment

This experiment produces the Monte Carlo results of the paper: Llama2-7B and
Llama2-70B, five tasks, `eta = 1..32`, 100,000 trials per head count, seed 42,
and a KV-cache hit rate of 70% (miss probability `p = 0.3`).

### Results

All results are in `results3.zip` (about 13 MB). Extract it in the repository
root:

```bash
unzip results3.zip        # creates results3/
```

The archive contains everything listed under [Outputs](#outputs) except the
per-step logs (`head*_steps.jsonl.gz`), which are too large. Steps 3 and 4 of the
[Pipeline](#pipeline) run directly on the extracted files; step 2 needs the step
logs and therefore a rerun of step 1.

### Miss model

Every head count is simulated twice with the same seed:

- `kv`: each step processes only the new draft block against the cached context.
- `no_kv`: each step recomputes the whole active context.

Because the seed is the same, both modes draw exactly the same accepted-token
counts in every trial, step by step (`plot_kv_miss_32.py` checks this). Only the
cost of each step differs. For trial `t` and step `i`, let `H_ti` be the `kv`
cost and `M_ti` the `no_kv` cost.

A cache miss is modeled as follows: at every step, independently, the step is a
miss (cost `M_ti`) with probability `p` and a hit (cost `H_ti`) otherwise. The
total cost of a trial is therefore

```text
T_t = sum_i [ H_ti + B_ti * (M_ti - H_ti) ],   B_ti ~ Bernoulli(p)
```

Its expectation over the misses, for a fixed acceptance trace, is

```text
C_t = sum_i [ (1 - p) * H_ti + p * M_ti ]
```

and the expected total cost is `J_p(eta) = mean over trials of C_t
= (1 - p) * mean_kv(eta) + p * mean_no_kv(eta)`. The optimal head count `eta*`
minimizes `J_p(eta)`.

### Two standard deviations

The total cost varies for two reasons: the random number of accepted tokens, and
the random cache misses. The scripts report two standard deviations (SDs), and
they must not be confused:

| | Acceptance-only SD, `sigma_A` | Total SD, `sigma` |
|---|---|---|
| What varies | accepted-token counts only; each step costs its expected value `(1 - p) * H + p * M` | accepted-token counts and per-step misses |
| Formula | `sigma_A^2 = Var_t(C_t)` | `sigma^2 = Var_t(C_t) + p * (1 - p) * mean_t(sum_i (M_ti - H_ti)^2)` |
| JSON field | `acceptance_variance_flops2` (a variance; take the square root) | `std_flops` (and `variance_flops2`) |
| Size | smaller | larger; the second term is the cache-miss part, also stored as `cache_miss_variance_flops2` |
| Used by | the paper figure (band `acceptance3`: mean to mean + 3 `sigma_A`) | bands `total3`, `total1plus`, `total1`, and the overview figure of `plot_kv_miss_32.py` |

Both have the same mean, so `eta*` and every number in `result.txt` are the same
whichever SD is shown. `fig_kvmiss<miss>_spread` plots both SDs against `eta`
(total solid, acceptance-only dashed) to compare their sizes.

### Pipeline

```bash
# 1. Monte Carlo runs: both modes, both models, eta = 1..32.
#    Writes results3/<task>/configs__<model>_json_in285_out100/{kv,no_kv}/
#    head<eta>_config.json, head<eta>_aggregates.json, and head<eta>_steps.jsonl.gz.
#    The step logs take about 116 GB of disk in total.
python scripts/run_sets.py --modes no_kv kv --model-configs configs/llama2_7b.json configs/llama2_70b.json --eta-end 32

# 2. Mean and both SDs from the step logs, for one miss probability.
#    Writes results3/graph_cache_miss_step_sd/json/<model>_<task>_miss030.json
#    and an overview figure in results3/graph_cache_miss_extra/.
python scripts/plot_kv_miss_32.py --miss-probability 0.3 --eta-end 32

# 3. Figures from the JSON files (nothing is recomputed). The paper figures
#    (one per model, eta up to 20) go to results3/graph_cache_miss_paper/,
#    all other figures to results3/graph_cache_miss_extra/.
python scripts/plot_kv_miss_paper.py --miss 030 --eta-show 20

# 4. Optimal head counts for several miss probabilities, from the aggregates (means only).
python scripts/kv_miss_result.py > results3/result.txt
```

### Outputs

| Path | Content |
|---|---|
| `results3/<task>/.../{kv,no_kv}/head*_aggregates.json` | per head count and mode: mean and SD of the total FLOPs over trials (no misses mixed in) |
| `results3/<task>/.../{kv,no_kv}/head*_steps.jsonl.gz` | every step of every trial; input of step 2. Not in `results3.zip`; regenerate with step 1 |
| `results3/graph_cache_miss_step_sd/json/` | per model and task (p = 0.3), one row per `eta`: `J_p(eta)`, `J_p(eta) / J(1)`, `sigma`, `sigma_A^2`, cache-miss variance |
| `results3/graph_cache_miss_paper/` | the paper's Fig. 4: `fig_kvmiss030_acceptance3_eta20_llama2_{7b,70b}.{pdf,png}` |
| `results3/graph_cache_miss_extra/` | reference material not used in the paper (other bands, `eta` up to 32, `spread`, and other miss probabilities) |
| `results3/result.txt` | `eta*`, `J_p(eta*) / J_p(1)`, reduction, and speedup; the paper uses the `miss=30.0%` block |

Paper correspondence (p = 0.3):

- Fig. 4: `graph_cache_miss_paper/fig_kvmiss030_acceptance3_eta20_llama2_7b.png` and `..._llama2_70b.png`
  (`eta` shown up to 20; the Llama2-70B Chat optimum at `eta* = 25` is marked at the edge).
- Reductions, speedups, and `eta*` in the text: the `miss=30.0%` block of `result.txt`.

### Code changes for this experiment

- `flops.py`: the attention FLOPs count causal attention. A step with `q` new
  tokens and a context of `m` tokens has `q * (m - q) + q * (q + 1) / 2` query-key
  pairs; earlier, every new token was counted against all `m` tokens.
- `monte_carlo.py`, `state_machine.py`: every step is logged and written to
  `head<eta>_steps.jsonl.gz`. The step logs were not kept before.
- `scripts/run_sets.py`: results go to `results3/`.

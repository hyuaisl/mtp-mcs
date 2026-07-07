# MTP Monte Carlo Simulator

This repository contains a Monte Carlo simulator for estimating the FLOPs cost of
Multi-Token Prediction (MTP) inference.

The current experiment focuses on the **baseline MTP execution model without KV
cache**. It simulates how many tokens are accepted at each MTP step and measures
the total FLOPs required to generate a fixed number of output tokens.

---

## Experiment Overview

The experiment answers the following question:

> Given a model configuration, task-specific survival probabilities, and the
> number of MTP heads `eta`, how many FLOPs are required to generate the target
> output length?

The simulator does not run an actual language model. Instead, it uses analytical
FLOPs formulas and Monte Carlo sampling of acceptance probabilities.

---

## Main Components

```text
mtp-mcs/
├── flops.py              # FLOPs model for trunk, heads, unembedding, compare
├── acceptance.py         # Acceptance probability model
├── state_machine.py      # Step-by-step MTP inference simulation
├── monte_carlo.py        # Repeated Monte Carlo trials and aggregation
├── configs/              # Model configs and task probability configs
├── scripts/run_sets.py   # Runs sweeps over tasks, models, and head counts
├── scripts/individual_graph.py
├── scripts/draw_3types_graph.py
└── results.zip           # Pre-generated experiment results
```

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
- number of Monte Carlo trials

The task configs contain `p_values` and `a_values`.

- `p_values[k]` represents the joint survival probability up to a certain head.
- `a_values[k]` represents the conditional acceptance probability used during
  Monte Carlo sampling.

---

### 2. Sweep over head counts

`run_sets.py` runs the same task/model pair while changing the number of MTP
heads from `1` to the maximum `eta` specified in the task config.

For example, when `eta = 20`, the simulator runs experiments for:

```text
head1, head2, head3, ..., head20
```

Each head count is simulated independently.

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

The current repository describes the **baseline no-KV-cache MTP cost model**.

In no-KV-cache mode, the full sequence is recomputed at every step. Therefore,
the trunk and MTP head FLOPs depend on the current full input length.

The FLOPs are separated into four components:

```text
trunk + heads + unembedding + compare
```

### Trunk

The shared transformer trunk is computed once per step.

### Heads

All `eta` MTP heads are computed on the full input.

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

Each head-count experiment saves aggregate JSON files.

The generated result layout is:

```text
results/<task>/<model>_in<prompt_length>_out<target_length>/no_kv/
├── head1_config.json
├── head1_aggregates.json
├── head2_config.json
├── head2_aggregates.json
├── ...
└── head20_aggregates.json
```

The most important file is `head*_aggregates.json`.

It contains:

- mean total FLOPs
- standard deviation
- trunk / heads / unembedding / compare breakdown
- number of steps
- empirical accepted-token distribution

---

## Pre-generated Results

`results.zip` contains pre-generated no-KV-cache experiment results.

The plotting scripts can use this file after extraction, without rerunning the
Monte Carlo simulation.

The graphs are generated from the saved `head*_aggregates.json` files.

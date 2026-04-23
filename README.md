# MTP Monte Carlo Simulator

Multi-Token Prediction(MTP) inference의 FLOPs 분포를 측정하기 위한
몬테카를로 시뮬레이터. 한 번의 inference(프롬프트 → `L`개 토큰 생성)를
state machine으로 수행하면서 매 step의 세부 로그를 JSON으로 남기고,
10만 번 이상 반복해서 통계와 그래프를 낸다.

---

## 구조

```
mtp-mc/
├── flops.py            # 한 forward pass의 FLOPs를 4가지로 분해해서 리턴
├── acceptance.py       # verification 단계의 coin flip 확률 모델
├── state_machine.py    # 한 inference를 next_step() 전이로 수행 (핵심)
├── monte_carlo.py      # state machine을 n_trials번 돌리고 JSON 저장
├── configs/
│   ├── llama2_7b.json        # 모델 구조 (vocab_size, hidden_size, ...)
│   ├── llama2_13b.json
│   ├── llama2_70b.json
│   ├── small_1b.json
│   └── custom.json         # simulation config (어떤 모델/η/L/p로 돌릴지)
└── scripts/
    └── run_mc.py        # CLI: config 받아 MC 돌리고 결과 저장
```

모델 config와 simulation config가 분리돼 있어서, 하나의 모델을 여러 시나리오로
돌리거나, 여러 모델을 같은 시나리오로 돌리는 게 쉽다.

---

## 타이밍 모델

한 step에서 실행되는 연산:

| step    | phase                 | trunk | heads | unembedding        | compare | coin flip |
|---------|-----------------------|:-----:|:-----:|:------------------:|:-------:|:---------:|
| 1       | `predict_only`        | ✓     | ✓     | η개 latent (draft) |         |           |
| 2, 3, …  | `predict_and_verify`  | ✓     | ✓     | η² 개 latent       | ✓       | ✓         |

- **Step 1**: 아직 검증할 대상이 없으므로 prediction만. 다만 draft 토큰을
  실제로 얻으려면 η개 head의 latent를 vocab으로 projection해야 하므로
  **unembedding은 η개 latent에 대해 수행**한다. `Y`는 0으로 유지.
- **Step i ≥ 2**: 이전 step의 draft를 verify. η개 head가 각각 η개 draft
  position에 대한 예측을 내므로 **η² 개 latent를 unembedding**하고 η번
  compare. `k = 2, …, η` 순서로 코인을 던지고 첫 실패에서 멈춘다.
- **종료**: `Y ≥ L`이 되는 step에서 멈춤.


## 설치

```bash
pip install numpy matplotlib
```

---

## 사용법

### 1. 한 번의 MC 실행

```bash
python scripts/run_mc.py --config configs/custom.json
```

`configs/custom.json`은 simulation config다:

```json
{
  "name": "sample",
  "model_config": "configs/llama2_7b.json",
  "prompt_length": 1024,
  "target_length": 100,
  "eta": 7,
  "acceptance": {
    "type": "custom",
    "a_values": [
      0.94,
      0.84,
      0.72,
      0.50,
      0.40,
      0.34
    ]
  },
  "n_trials": 100000,
  "seed": 42,
  "detailed_first_k": 100000,
  "output_dir": "results/sample"
}
```

실행 후 `results/sample/`에 4개의 파일이 생긴다:

| 파일                   | 내용                                                     |
|------------------------|---------------------------------------------------------|
| `config.json`          | 재현을 위한 설정 echo                                    |
| `summary.jsonl`        | trial마다 한 줄 — 총 FLOPs, step 수, overshoot, breakdown |
| `detailed_sample.json` | 모든 trial의 step-by-step 로그 (coin flip 포함) |
| `aggregates.json`      | 집계 통계 (mean, p50/p95/p99, 히스토그램 등)              |

detailed_sample.json은 약 2.7GB이다. (10만 trials)

### 2. CLI에서 파라미터 override

config 파일을 수정하지 않고 바꿔 돌릴 수 있다:

```bash
python scripts/run_mc.py --config configs/baseline.json \
    --override eta=6 \
               "acceptance={\"type\":\"custom\",\"a_values\":[0.94,0.84,0.72,0.50,0.40]}" \
               output_dir=results/eta6
```

### `MonteCarloRunner` (monte_carlo.py)

같은 설정으로 여러 번 돌리고 결과를 JSON으로 저장.

```python
from monte_carlo import SimConfig, build_runner

sim = SimConfig.from_json("configs/custom.json")
runner = build_runner(sim, root_dir=".")
runner.run()
runner.save("results/sample")
```

---

## Step log 구조 (detailed_sample.json)

```json
{
  "step": 1,
  "phase": "predict_only",
  "m": 1024,
  "Y_before": 0,
  "flops": {
    "trunk": 13815206969344,
    "heads": 3022076524544,
    "unembedding": 1836018688,
    "compare": 0,
    "total": 16839119512576
  },
  "coin_flips": null,
  "accepted": 1,
  "Y_after": 1,
  "cumulative_flops": 16839119512576
}
```

step 2+ 에서는 `coin_flips`가 채워진다:

```json
{
  "step": 2,
  "phase": "predict_and_verify",
  "m": 1031,
  "Y_before": 1,
  "flops": {
    "trunk": 13913431801952,
    "heads": 3043563206677,
    "unembedding": 12852130816,
    "compare": 223993,
    "total": 16969847363438
  },
  "coin_flips": [
    {
      "k": 2,
      "a_k": 0.94,
      "u": 0.7739560485559633,
      "accepted": true
    },
    {
      "k": 3,
      "a_k": 0.84,
      "u": 0.4388784397520523,
      "accepted": true
    },
    {
      "k": 4,
      "a_k": 0.72,
      "u": 0.8585979199113825,
      "accepted": false
    }
  ],
  "accepted": 3,
  "Y_after": 4,
  "cumulative_flops": 33808966876014
}
```

이 구조 덕분에 사후분석에서 "어느 head에서 주로 reject되는지", "cumulative
FLOPs가 시간에 따라 어떻게 쌓이는지" 같은 질문에 바로 답할 수 있다.

---

## 확장

- **새 모델 크기**: `configs/` 아래에 JSON 파일만 만들면 된다.

---

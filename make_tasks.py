import numpy as np
import os
import json


def calculate_mtp_probs(C, k, max_heads=100):
    x = np.arange(1, max_heads + 1)

    # a_k = C + (1-C) * exp(-k * (x-1))
    a_values = C + (1 - C) * np.exp(-k * (x - 1))

    # p_k = a_1 * a_2 * ... * a_k
    p_values = np.cumprod(a_values)

    return a_values, p_values


def make_probability_config(
    name: str,
    a_values: np.ndarray,
    p_values: np.ndarray,
    eta: int = 32,
    model_config: str = "configs/llama2_7b.json",
    prompt_length: int = 285,
    target_length: int = 100,
    n_trials: int = 100000,
    seed: int = 42,
):
    """
    head1은 항상 acceptance probability가 1.0이므로,
    업로드한 config 형식에 맞춰서 head2부터 저장한다.
    즉, a_values[0] = 1.0, p_values[0] = 1.0 은 제거.
    """

    config = {
        "name": name,
        "model_config": model_config,
        "prompt_length": prompt_length,
        "target_length": target_length,
        "eta": eta,
        "acceptance": {
            "type": "custom",
            "p_values": p_values[1:].tolist(),
            "a_values": a_values[1:].tolist(),
        },
        "n_trials": n_trials,
        "seed": seed,
        "output_dir": f"results/{name}",
        "use_coin_flips": True,
    }

    return config


def save_probability_configs(save_dir: str):
    os.makedirs(save_dir, exist_ok=True)

    task_params = {
        "robot": {
            "C": 0.85,
            "k": 0.15,
        },
        "chat": {
            "C": 0.98,
            "k": 0.05,
        },
        "byte": {
            "C": 0.9400,
            "k": 2.3592,
        },
        "code": {
            "C": 0.7297,
            "k": 0.2504,
        },
        "book": {
            "C": 0.7309,
            "k": 0.6869,
        },
    }

    eta = 32

    for task_name, params in task_params.items():
        C = params["C"]
        k = params["k"]

        a_values, p_values = calculate_mtp_probs(C, k, max_heads=eta)

        print(f"{task_name} a_values : {a_values}")
        print(f"{task_name} p_values : {p_values}")

        config = make_probability_config(
            name=task_name,
            a_values=a_values,
            p_values=p_values,
            eta=eta,
        )

        save_path = os.path.join(save_dir, f"{task_name}_custom.json")

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        print(f"saved: {save_path}")


if __name__ == "__main__":
    save_probability_configs("results/tasks")

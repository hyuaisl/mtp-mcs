import json

class FlopsCoefficientExtractor:
    def __init__(self, vocab_size, hidden_size, intermediate_size, kv_head_size, shared_trunk_layers):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.kv_head_size = kv_head_size
        self.shared_trunk_layers = shared_trunk_layers

    def get_coefficients(self):
        hidden_size, intermediate_size, kv_head_size, vocab_size, shared_trunk_layers = self.hidden_size, self.intermediate_size, self.kv_head_size, self.vocab_size, self.shared_trunk_layers
        
        # n^2 계수
        block_alpha_2 = 4 * hidden_size + 5
        
        # n^1 계수
        block_alpha_1 = (
            (4 * hidden_size + 2) +                           # rmsnorm
            (hidden_size + 2 * kv_head_size) * (2 * hidden_size - 1) +            # qkv
            3 * (hidden_size + kv_head_size) +                          # rope
            -(2 + hidden_size) +                              # attn (n^2 제외 부분)
            (2 * hidden_size - 1) * hidden_size +                       # oproj
            hidden_size +                                     # res1
            (4 * hidden_size + 2) +                           # rms2
            (4 * hidden_size - 2) * intermediate_size +                       # gate_up
            5 * intermediate_size +                                 # silu
            (2 * intermediate_size - 1) * hidden_size +                       # down
            hidden_size                                       # res2
        )
        
        # 상수항
        block_alpha_0 = 0

        # Trunk (shared_trunk_layers 곱함)
        trunk_coeffs = {
            "alpha_2": (shared_trunk_layers-1) * block_alpha_2,
            "alpha_1": (shared_trunk_layers-1) * block_alpha_1,
            "alpha_0": (shared_trunk_layers-1) * block_alpha_0
        }

        # Head (1 레이어 기준)
        head_coeffs = {
            "alpha_2": block_alpha_2,
            "alpha_1": block_alpha_1,
            "alpha_0": block_alpha_0
        }

        # Verify 관련 상수항
        alpha_unembedding = (4 * hidden_size + 2) + (2 * hidden_size - 1) * vocab_size
        alpha_compare = vocab_size - 1

        return {
            "trunk": trunk_coeffs,
            "head": head_coeffs,
            "unembedding": alpha_unembedding,
            "compare": alpha_compare
        }

models_config = {
    "Llama3-2_1B": {"vocab_size": 128256, "hidden_size": 2048, "intermediate_size": 8192, "kv_head_size": 512, "shared_trunk_layers": 16},
    "Llama2_7B": {"vocab_size": 32000, "hidden_size": 4096, "intermediate_size": 11008, "kv_head_size": 4096, "shared_trunk_layers": 32},
    "Llama2_13B": {"vocab_size": 32000, "hidden_size": 5120, "intermediate_size": 13824, "kv_head_size": 5120, "shared_trunk_layers": 40},
    "Llama2_70B": {"vocab_size": 32000, "hidden_size": 8192, "intermediate_size": 28672, "kv_head_size": 1024, "shared_trunk_layers": 80}
}

def main():
    result_data = {}
    
    for model_name, cfg in models_config.items():
        extractor = FlopsCoefficientExtractor(**cfg)
        result_data[model_name] = {
            "model_config": cfg,
            "coefficients": extractor.get_coefficients()
        }

    # JSON 파일로 저장
    output_filename = "mtp_flops_coefficients.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=4, ensure_ascii=False)
        
    print(f"✅ {output_filename} 파일이 성공적으로 생성되었습니다.")

if __name__ == "__main__":
    main()
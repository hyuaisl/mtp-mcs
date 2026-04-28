import json

class FlopsCoefficientExtractor:
    def __init__(self, V, H, I, KV, L):
        self.V = V
        self.H = H
        self.I = I
        self.KV = KV
        self.L = L

    def get_coefficients(self):
        H, I, KV, V, L = self.H, self.I, self.KV, self.V, self.L
        
        # n^2 계수
        block_alpha_2 = 4 * H + 5
        
        # n^1 계수
        block_alpha_1 = (
            (4 * H + 2) +                           # rmsnorm
            (H + 2 * KV) * (2 * H - 1) +            # qkv
            3 * (H + KV) +                          # rope
            -(2 + H) +                              # attn (n^2 제외 부분)
            (2 * H - 1) * H +                       # oproj
            H +                                     # res1
            (4 * H + 2) +                           # rms2
            (4 * H - 2) * I +                       # gate_up
            5 * I +                                 # silu
            (2 * I - 1) * H +                       # down
            H                                       # res2
        )
        
        # 상수항
        block_alpha_0 = 0

        # Trunk (L 곱함)
        trunk_coeffs = {
            "alpha_2": L * block_alpha_2,
            "alpha_1": L * block_alpha_1,
            "alpha_0": L * block_alpha_0
        }

        # Head (1 레이어 기준)
        head_coeffs = {
            "alpha_2": block_alpha_2,
            "alpha_1": block_alpha_1,
            "alpha_0": block_alpha_0
        }

        # Verify 관련 상수항
        alpha_unembedding = (4 * H + 2) + (2 * H - 1) * V
        alpha_compare = V - 1

        return {
            "trunk": trunk_coeffs,
            "head": head_coeffs,
            "unembedding": alpha_unembedding,
            "compare": alpha_compare
        }

# ==========================================
# 💡 여기서 4개 모델의 파라미터를 직접 수정하세요.
# V: vocab_size, H: hidden_size, I: intermediate_size, KV: kv_head_size, L: layers
# ==========================================
models_config = {
    "Llama3-2_1B": {"V": 128256, "H": 2048, "I": 8192, "KV": 512, "L": 16},
    "Llama2_7B": {"V": 32000, "H": 4096, "I": 11008, "KV": 4096, "L": 32},
    "Llama2_13B": {"V": 32000, "H": 5120, "I": 13824, "KV": 5120, "L": 40},
    "Llama2_70B": {"V": 32000, "H": 8192, "I": 28672, "KV": 1024, "L": 80}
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
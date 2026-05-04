import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 논문에서 가져온 실측 데이터 세팅 (n=32 컬럼)
# ==========================================
# Heads used (H)
H_data = np.array([1, 2, 4, 8, 12, 16, 20, 24, 28, 32])
# Tokens / forward (기대 토큰 수, tau)
tau_data = np.array([1.00, 1.97, 3.80, 6.89, 9.30, 11.15, 12.61, 13.67, 14.58, 15.35])

# ==========================================
# 2. '기대 토큰 수(Tokens / forward)'를 직접 구하는 모델 함수
# ==========================================
def expected_tokens_model(H_array, C, k):
    """
    주어진 총 헤드 수(H)에 대해 기대되는 총 토큰 생성 수를 반환합니다.
    """
    results = np.zeros_like(H_array, dtype=float)
    
    for idx, H in enumerate(H_array):
        if H == 1:
            results[idx] = 1.0  # 보조 헤드가 없으면 무조건 1토큰
            continue
            
        K = int(H) - 1  # 실제 예측을 수행하는 보조 헤드의 수
        
        # 1번 헤드부터 K번 헤드까지의 개별 확률 계산
        i = np.arange(1, K + 1)
        p_i = C + (1 - C) * np.exp(-k * (i - 1))
        
        # 누적 곱(A_x) 후 총합 (1 + Sigma A_x)
        A_x = np.cumprod(p_i)
        results[idx] = 1.0 + np.sum(A_x)
        
    return results

# ==========================================
# 3. Curve Fitting 실행
# ==========================================
try:
    popt, pcov = curve_fit(
        expected_tokens_model, 
        H_data, 
        tau_data, 
        p0=[0.9, 0.1], # 32헤드까지 15토큰을 뽑으려면 C가 꽤 높아야 합니다.
        bounds=([0.0, 0.0], [1.0, 5.0])
    )
    C_fit, k_fit = popt
    print(f"✅ 추출 완료! C = {C_fit:.4f}, k = {k_fit:.4f}")
except Exception as e:
    print(f"❌ 피팅 에러: {e}")

# ==========================================
# 4. 결과 시각화 (논문 그래프용)
# ==========================================
# 1~32까지 촘촘한 곡선 생성
H_smooth = np.arange(1, 33)
tau_smooth = expected_tokens_model(H_smooth, C_fit, k_fit)

plt.figure(figsize=(9, 6))
plt.plot(H_data, tau_data, 'ko', markersize=8, label='Empirical Data (n=32)')
plt.plot(H_smooth, tau_smooth, 'r-', linewidth=2, 
         label=f'Theoretical Model\n(C={C_fit:.3f}, k={k_fit:.3f})')

plt.xlabel('Heads Used ($H$)', fontsize=12)
plt.ylabel('Tokens / Forward ($\tau$)', fontsize=12)
plt.title('Expected Tokens Generation vs Heads Used', fontsize=14)
plt.xticks(np.arange(0, 36, 4))
plt.legend(fontsize=11)
plt.grid(True, linestyle=':', alpha=0.8)
# 저장 로직
save_dir = './results/plots'
os.makedirs(save_dir, exist_ok=True) 

save_path = os.path.join(save_dir, 'joint_probability_validation_byte.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight') 
print(f"💾 그래프가 성공적으로 저장되었습니다: {save_path}")
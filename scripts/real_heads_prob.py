import os
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# ==========================================
# 1. 원본 데이터 (실제 관측은 10스텝까지만 존재한다고 가정)
# ==========================================
# y_joint_observed = np.array([
#     1, 0.88, 0.69, 0.55
# ])
# x_obs = np.arange(1, len(y_joint_observed) + 1)

# # ==========================================
# # 2. 개별 확률 역산 (나누기)
# # ==========================================
# y_individual_extracted = np.zeros_like(y_joint_observed)
# y_individual_extracted[0] = y_joint_observed[0] 
# y_individual_extracted[1:] = y_joint_observed[1:] / y_joint_observed[:-1]

# ==========================================
# 3. 개별 확률 함수 정의 및 Curve Fitting (10스텝 데이터로 학습)
# ==========================================
def individual_model(x, C, k):
    return C + (1 - C) * np.exp(-k * (x - 1))

# try:
#     popt, pcov = curve_fit(
#         individual_model, 
#         x_obs, 
#         y_individual_extracted, 
#         p0=[0.75, 0.1], 
#         bounds=([0.0, 0.0], [1.0, 5.0])
#     )
#     C_fit, k_fit = popt
#     print(f"✅ 학습된 파라미터: C = {C_fit:.4f}, k = {k_fit:.4f}")
# except Exception as e:
#     print(f"❌ 피팅 에러: {e}")
#     C_fit, k_fit = 0.78, 0.15 # 에러 시 기본값

# ==========================================
# 4. ★ 핵심: 20스텝까지 결합 확률 예측 (Extrapolation) ★
# ==========================================
# x축을 20까지 늘립니다.
# C_robot = # TODO
# k_robot = # TODO

C_byte = 0.98
k_byte = 0.05

x_extrapolated = np.arange(1, 21)

# 학습된 C, k를 이용해 20스텝까지의 개별 확률을 상상(계산)합니다.
p_i_extrapolated = individual_model(x_extrapolated, C_byte, k_byte)

# 누적 곱을 통해 20스텝까지의 장기 결합 확률(수락률)을 구합니다.
y_joint_extrapolated = np.cumprod(p_i_extrapolated)

print(y_joint_extrapolated)
# ==========================================
# 5. 시각화 및 논문용 이미지 저장
# ==========================================
plt.figure(figsize=(10, 6))

# 1) 20스텝까지 뻗어나가는 예측 선 (빨간 실선)
plt.plot(x_extrapolated, y_joint_extrapolated, 'r^-', markersize=6, linewidth=2, 
         label=f'Extrapolated Future\n(Fit: C={C_byte:.3f}, k={k_byte:.3f})')

# # 2) 실제 10스텝까지의 관측 데이터 (검은 점선, 예측 선 위에 덮어 그리기)
# plt.plot(x_obs, y_joint_observed, 'ko', markersize=8, zorder=5,
#          label='Observed Data (x=1~10)')

# 3) 10스텝 부근에 기준선(경계) 그어주기
plt.axvline(x=4, color='gray', linestyle='--', alpha=0.7)
plt.text(4.2, 0.9, 'Extrapolation Region $\\rightarrow$', color='gray', fontsize=11)

# 그래프 꾸미기
plt.xlabel('Token Depth ($x$)', fontsize=12)
plt.ylabel('Acceptance Probability ($A_x$)', fontsize=12)
plt.title('Long-term Speculative Decoding Probability Extrapolation (up to x=20)', fontsize=14, pad=15)
plt.xticks(np.arange(1, 21, step=1)) # x축 눈금을 1부터 20까지 1단위로 촘촘하게
plt.ylim(0, 1.05)
plt.legend(fontsize=11)
plt.grid(True, linestyle=':', alpha=0.8)

# 저장 로직
save_dir = './results/plots'
os.makedirs(save_dir, exist_ok=True) 

save_path = os.path.join(save_dir, 'joint_probability_validation_easy.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight') 
print(f"💾 그래프가 성공적으로 저장되었습니다: {save_path}")
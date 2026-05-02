import matplotlib.pyplot as plt
import os

# 1. 데이터 준비
# x축: 헤드 개수 (1부터 20까지)
x = list(range(1, 21))

# y축: 확률 배열 (여기에 실제 데이터를 넣으세요)
# 예시로 0으로 초기화된 배열을 만들었으니, 실제 데이터로 교체하면 됩니다.
probabilities1 = [
    1, 0.87, 0.69, 0.53, 0.400, 0.301,
    0.226, 0.169, 0.127, 0.095, 0.071,
    0.054, 0.040, 0.030, 0.023, 0.017,
    0.013, 0.010, 0.007, 0.005
    ]

probabilities2 = [
    1, 0.94, 0.84, 0.72, 0.59, 0.47,
    0.366, 0.28, 0.21, 0.158, 0.118,
    0.089, 0.067, 0.05, 0.038, 0.028,
    0.021, 0.016, 0.012, 0.009
    ]

# 2. 그래프 설정
plt.figure(figsize=(10, 6)) # 그래프 크기 설정
plt.plot(x, probabilities2, marker='o', linestyle='-', color='b', label='Probability')

# 3. 축 레이블 및 제목 설정
plt.title('Probability Distribution by Number of Heads', fontsize=14)
plt.xlabel('Number of Heads', fontsize=12)
plt.ylabel('Probability', fontsize=12)

# 4. 세부 설정 (그리드, 축 범위 등)
plt.xticks(x) # x축 모든 눈금 표시
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()

filename = 'probability_code.png'
save_path = os.path.join('results/graph', filename)
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close() 
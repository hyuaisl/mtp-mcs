import matplotlib.pyplot as plt
import os

# 1. 데이터 준비
# x축: 헤드 개수 (1부터 20까지)
x = list(range(1, 21))

# y축: 확률 배열 (여기에 실제 데이터를 넣으세요)
# 예시로 0으로 초기화된 배열을 만들었으니, 실제 데이터로 교체하면 됩니다.

code = [
        1.0, 0.94009162, 0.83992626, 0.7200232, 0.59710531, 0.4823814,
        0.38187423, 0.2976909, 0.22944237, 0.17541419, 0.13337645, 0.10106963,
        0.07645313, 0.05780233, 0.04371992, 0.03310526, 0.02510793, 0.01907938,
        0.01452934, 0.01108926
    ]
book = [
        1.0, 0.8675952, 0.69246618, 0.52901258, 0.39654167, 0.29585308,
        0.22134318, 0.16660713, 0.1262911,  0.09638052, 0.07399309, 0.05708887,
        0.04422335, 0.03436531, 0.02676984, 0.0208918, 0.01632719, 0.01277318,
        0.01000049, 0.00783411
    ]
wiki = [
        1.0, 0.86951898, 0.70097852, 0.54556548, 0.41955701, 0.32266837,
        0.24949874, 0.1942974,  0.15237153, 0.12022456, 0.09533466, 0.07589419,
        0.06059849, 0.04849334, 0.03886984, 0.03119314, 0.02505392, 0.02013522,
        0.01618914, 0.01302035
    ]
robot = [
        1.0, 0.96043108, 0.8900924, 0.79942568, 0.69856267, 0.59603435,
        0.49817419, 0.40907173, 0.33087028, 0.26421919, 0.20874361, 0.16345309,
        0.12705655, 0.09818171, 0.07551279, 0.05786591, 0.04422113, 0.03372699,
        0.02568926, 0.0195521
    ]
easy = [
        1.0, 0.97962125, 0.94123769, 0.88802916, 0.82361672, 0.75171948,
        0.67586766, 0.59919101, 0.52428771, 0.4531674, 0.38725529, 0.3274407,
        0.27415344, 0.22745338, 0.18712163, 0.15274522, 0.12379038, 0.09966218,
        0.07975029, 0.06346189
    ]

styles = {
        'easy' : {'color': '#888888', 'linestyle': 'solid',  'marker': '*'},
        'robot' : {'color': '#222222',   'linestyle': '-',  'marker': '^'},  # 검은색 실선 + 원
        'code' : {'color': '#444444',   'linestyle': '-',  'marker': 'o'},  # 검은색 실선 + 원
        'wiki' : {'color': '#777777', 'linestyle': '--', 'marker': 's'},  # 짙은 회색 파선 + 사각형
        'book' : {'color': '#aaaaaa', 'linestyle': '-.', 'marker': 'D'},  # 중간 회색 1점 쇄선 + 삼각형
}
probs = {'easy': easy, 'robot' : robot, 'code': code, 'book': book, 'wiki': wiki, 'robot': robot}
# 2. 그래프 설정
plt.figure(figsize=(10, 6)) # 그래프 크기 설정
for key, value in probs.items():
    style = styles[key]
    plt.plot(x, value, color=style['color'],
            linestyle=style['linestyle'],
            marker=style['marker'],  label=key)
# 3. 축 레이블 및 제목 설정
plt.title('Probability Distribution by Number of Heads', fontsize=14)
plt.xlabel('Number of Heads', fontsize=12)
plt.ylabel('Probability', fontsize=12)

# 4. 세부 설정 (그리드, 축 범위 등)
plt.xticks(x) # x축 모든 눈금 표시
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()

filename = 'probability_comb.png'
save_path = os.path.join('results/graph/accepted_joint_prob_graph', filename)
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close() 
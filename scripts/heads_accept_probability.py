import matplotlib.pyplot as plt
import os

# 1. 데이터 준비
# x축: 헤드 개수 (1부터 20까지)
x = list(range(1, 21))

# y축: 확률 배열 (여기에 실제 데이터를 넣으세요)
# 예시로 0으로 초기화된 배열을 만들었으니, 실제 데이터로 교체하면 됩니다.

code = [
        1.0, 0.9401097, 0.83997612, 0.72002213, 0.59685531, 0.48163004,
        0.38040317, 0.29538148, 0.22629768, 0.17154335, 0.1289586, 0.09631406,
        0.07156616, 0.05296494, 0.03907619, 0.02875917, 0.02112585, 0.01549556,
        0.01135267, 0.00830993
 ]
book = [
        1.0, 0.86628875, 0.69217826, 0.52963338, 0.39623995, 0.29304814,
        0.21546712, 0.15795745, 0.11562516, 0.08457437, 0.06183881, 0.04520651,
        0.03304451, 0.02415331, 0.01765402, 0.01290343, 0.00943114, 0.00689321,
        0.00503824, 0.00368244
    ]

robot = [
        1.0, 0.9791062, 0.94104122, 0.8898902, 0.82966398, 0.76400021,
        0.69599308, 0.62812725, 0.56228641, 0.49980854, 0.44156561, 0.38805116,
        0.33946515, 0.29578994, 0.25685466, 0.2223873,  0.19205539, 0.16549648,
        0.14234035, 0.12222433
    ]
easy = [
        1.0, 0.99902459, 0.99712319, 0.99434537, 0.99074048, 0.98635746,
        0.98124454, 0.97544908, 0.96901736, 0.96199447, 0.95442416, 0.94634877,
        0.93780914, 0.92884455, 0.91949267, 0.90978957, 0.89976967, 0.88946578,
        0.87890906, 0.86812908
    ]

byte = [
        1.0, 0.94566975, 0.88943622, 0.83611508, 0.78595217, 0.7387954,
        0.69446771, 0.65279965, 0.61363167, 0.57681377, 0.54220494, 0.50967265,
        0.47909229, 0.45034675, 0.42332594, 0.39792639, 0.3740508, 0.35160776,
        0.33051129, 0.31068061
]

styles = {
        'easy' : {'color': '#1f77b4', 'linestyle': 'solid',  'marker': '*'},
        'byte' : {'color': '#ff7f0e', 'linestyle': '--', 'marker': 's'},  # 짙은 회색 파선 + 사각형
        'robot' : {'color': '#2ca02c',   'linestyle': '-',  'marker': '^'},  # 검은색 실선 + 원
        'code' : {'color': '#d62728',   'linestyle': '-',  'marker': 'o'},  # 검은색 실선 + 원
        'book' : {'color': "#a3378e", 'linestyle': '-.', 'marker': 'D'},  # 중간 회색 1점 쇄선 + 삼각형
}
['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', "#a3378e"]
probs = {'easy': easy, 'robot' : robot, 'byte' : byte, 'code': code, 'book': book}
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
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import curve_fit

def save_asymptote_graph(save_dir: str, filename: str):
    # 1. 대상 폴더가 없으면 생성
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. 데이터 준비
    heads = np.array([1, 2, 3, 4])
    book = np.array([1.0, 0.87, 0.69, 0.53])
    code = np.array([1.0, 0.94, 0.84, 0.72])
    wiki = np.array([1.0, 0.88, 0.69, 0.55])

    def calculate_mtp_probs(C, k, max_heads=20):
        x = np.arange(1, max_heads + 1)
        # 수식: (C + (1-C) * exp(-k * (x-1)))^x
        probs = (C + (1 - C) * np.exp(-k * (x - 1))) ** x
        return probs

    C_robot = 0.7900
    k_robot = 0.9000
    robot_probs = calculate_mtp_probs(C_robot, k_robot)

    C_easy = 0.7900
    k_easy = 0.0500
    easy_probs = calculate_mtp_probs(C_easy, k_easy)
    
    C_medium = 0.7900
    k_medium = 0.1000
    medium_probs = calculate_mtp_probs(C_medium, k_medium)

    accuracy = book

    def true_joint_model(x_array, C, k):
        """
        x_array: 토큰의 위치 (예: [1, 2, 3, 4, ...])
        각 x 위치에 대해 1부터 x까지의 개별 확률을 곱한 결합 확률을 반환합니다.
        """
        results = np.zeros_like(x_array, dtype=float)
        
        for idx, x in enumerate(x_array):
            # x가 3이라면 i는 [1, 2, 3]
            i = np.arange(1, int(x) + 1)
            
            # 개별 헤드의 확률 p_i 계산
            p_i = C + (1 - C) * np.exp(-k * (i - 1))
            
            # p_i들을 모두 곱해서 누적 확률 계산 (이게 실제 수락 확률)
            results[idx] = np.prod(p_i)
            
        return results

    #4. 곡선 피팅 수행
    #초기 추정값(p0)을 주어 피팅을 돕습니다.
    popt, pcov = curve_fit(true_joint_model, heads, accuracy)
    k, c = popt

    print(f"추정된 식: y = ({c:.4f}+(1-{c:.4f})*e^(-{k:.4f}*(x-1))^x")
    print(f"예상 점근선 (무한히 갔을 때 수렴하는 값): {c:.4f}")
    print(f"k 값: {k:.4f}")

    # 5. 그래프 그리기용 미래 x값 생성 (1번부터 15번 헤드까지)
    x_fit = np.linspace(1, 20, 20)
    y_fit = true_joint_model(x_fit, *popt)

    # print(robot_probs)
    # x_fit = np.arange(1, 20 + 1)
    # y_fit = robot_probs
    # 6. 시각화 (흑백/출판용 스타일)
    plt.figure(figsize=(8, 5))
    
    # 실제 데이터 포인트 (검은색 원)
    plt.scatter(heads, accuracy, color='black', marker='o', s=60, zorder=5, label='Actual Accuracy')
    
    # 피팅된 곡선 (어두운 회색 실선)
    plt.plot(x_fit, y_fit, color='#444444', linestyle='-', linewidth=2, label='Fitted Decay Curve')

    # 점근선 (밝은 회색 점선)
    plt.axhline(y=c, color='#888888', linestyle=':', linewidth=2, label=f'Estimated Asymptote (y={c:.3f})')

    # 7. 축 및 테두리 정리
    plt.title('Accuracy Decay Estimation per Head', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Heads ($\eta$)', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
    
    plt.legend(fontsize=11, framealpha=1.0, edgecolor='black')
    plt.grid(True, linestyle='--', color='#dddddd', alpha=0.8)
    
    # x축 눈금 정수화 및 y축 범위 설정
    plt.xticks(np.arange(1, 16, 2))
    plt.ylim(0, 1.1)
    
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    plt.tight_layout()

    # 8. 이미지 저장 및 메모리 해제
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"그래프 저장 완료: {save_path}")

if __name__ == '__main__':
    # 원하는 저장 경로와 파일명을 입력하세요.
    save_asymptote_graph('results/tasks', 'accuracy_decay_asymptote.png')
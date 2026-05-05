import json
import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker

def save_overlay_graph_bw(task: str, model_configs: list, save_dir: str):
    """
    여러 모델의 FLOPs 데이터를 흑백/출판용 스타일의 선형 그래프로 오버레이하여 저장합니다.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 캔버스 및 폰트 기본 설정
    plt.figure(figsize=(10, 6))
    
    # 2. 흑백 구분을 위한 선 스타일, 마커, 색상 조합 (명도와 패턴을 다르게)
    styles = [
        {'color': '#1f77b4',   'linestyle': '-',  'marker': 'o'},  # 검은색 실선 + 원
        {'color': '#ff7f0e', 'linestyle': '--', 'marker': 's'},  # 짙은 회색 파선 + 사각형
        {'color': '#2ca02c', 'linestyle': '-.', 'marker': 'D'},  # 중간 회색 1점 쇄선 + 삼각형
        {'color': '#d62728', 'linestyle': ':',  'marker': '^'}   # 밝은 회색 점선 + 다이아몬드
    ]
    
    for idx, model in enumerate(model_configs):
        data_base_dir = f'/home/son/Desktop/gits/mtp-mcs/results2/{task}_configs/{model}.json_in285_out100'
        file_paths = glob.glob(os.path.join(data_base_dir, "head*_aggregates.json"))
        
        if not file_paths:
            print(f"경고: '{data_base_dir}' 데이터를 찾을 수 없습니다. 건너뜁니다.")
            continue

        data_points = []
        for path in file_paths:
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
                    eta = data["setup"]["eta"]
                    mean_flops = data["total_flops"]["mean"]
                    std_flops = data["total_flops"]["std"]
                    data_points.append((eta, mean_flops, std_flops))
            except Exception as e:
                print(f"[{path}] 파일 읽기 실패: {e}")
                continue
                
        data_points.sort(key=lambda x: x[0])
        if not data_points:
            continue

        baseline_flops = data_points[0][1]
        etas = [pt[0] for pt in data_points]
        normalized_means = [pt[1] / baseline_flops for pt in data_points]
        normalized_stds = [pt[2] / baseline_flops for pt in data_points]
        
        # 할당된 흑백 스타일 가져오기
        style = styles[idx % len(styles)]
        
        lower_error = np.zeros(len(normalized_means)-1)
        upper_error = 3 * np.array(normalized_stds[1:])
        # 3. 데이터 플로팅
        if model == "small_1b":
            model = "llama3-2_1b"
        plt.plot(
            etas, normalized_means, 
            label=model, 
            color=style['color'], 
            linestyle=style['linestyle'], 
            marker=style['marker'], 
            markersize=7,
            zorder=3
        )
        # 최적점 (가장 낮은 FLOPs Ratio) 찾기
        means_arr = np.array(normalized_means)
        stds_arr = np.array(normalized_stds)

        # 2. 이제 정상적으로 같은 위치의 원소끼리 계산됨 (Upper Bound 계산)
        upper_bound = means_arr + (3 * stds_arr)

        # 3. 최적 인덱스 추출
        min_idx = np.argmin(upper_bound)

        # 4. 최적점의 X좌표와 Y좌표 (그래프에 찍을 점의 위치는 평균값 기준)
        opt_eta = etas[min_idx]
        opt_val = normalized_means[min_idx]
        
        # 최적점을 검은색으로 강조 (zorder=5를 주어 다른 선들 위로 올라오게 함)
        plt.plot(opt_eta, opt_val, marker='o', color='black', markersize=9, zorder=5)
        if len(normalized_means) > 0:
            # 리스트를 numpy 배열로 변환해야 벡터 연산(+,-)이 가능합니다.
            means_arr = np.array(normalized_means)
            stds_arr = np.array(normalized_stds)
            
            # 유저님 기존 코드처럼 위쪽(upper) 에러만 크게 주고 싶다면 아래처럼 설정합니다.
            # (만약 위아래 대칭을 원하시면 lower_bound = means_arr - 3 * stds_arr 하시면 됩니다)
            lower_bound = means_arr
            upper_bound = means_arr + (3 * stds_arr) 
            
            plt.fill_between(
                etas, lower_bound, upper_bound, 
                color=style['color'], alpha=0.15, zorder=1  # alpha 값을 낮춰서 투명하게
            )
    
    # 4. 축 레이블 및 타이틀 (가독성을 위해 폰트 굵게)
    plt.xlabel('Number of Heads ($\eta$)', fontsize=14, fontweight='bold')
    plt.ylabel('Total FLOPs Ratio', fontsize=14, fontweight='bold')
    plt.title(f'Task: {task}', fontsize=16, fontweight='bold')
    
    ax = plt.gca()
    plt.xticks(np.arange(1, 21, 1))
    plt.ylim(0,1.1)
    # 5. 눈금 수치 및 포맷팅 설정
    # y축에 1e3 표기 대신 천 단위 콤마(예: 1,000, 2,000)를 찍어줍니다.
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    
    plt.tick_params(axis='both', which='major', labelsize=12)
    
    # 6. 배경 그리드 및 테두리(Spines) 미관 개선
    plt.grid(True, linestyle='--', color='#dddddd', alpha=0.8) # 연하고 깔끔한 그리드
    for spine in ax.spines.values():
        spine.set_linewidth(1.2) # 테두리를 살짝 두껍게 하여 단단한 느낌 부여
    # 7. 범례 테두리 추가로 뚜렷하게
    plt.legend(fontsize=12, framealpha=1.0, edgecolor='black', loc='upper right')
    plt.tight_layout()
    
    # 8. 저장 (여백을 깔끔하게 잘라내는 bbox_inches='tight' 옵션 추가)
    filename = f'{task}_models_overlay_in285_out100.png'
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() 
    
    print(f"[{task}] 흑백 오버레이 그래프 저장 완료: {save_path}")

if __name__ == '__main__':
    model_configs = [
        "small_1b",
        "llama2_7b",
        "llama2_13b", 
        "llama2_70b", 
    ]
    
    for task in ["book", "code", "easy", "byte", "robot"]:
        save_overlay_graph_bw(task, model_configs, 'results2/per_model_graph')
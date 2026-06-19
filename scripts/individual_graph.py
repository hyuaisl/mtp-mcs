import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# PGF 백엔드 설정
matplotlib.use("pgf")
matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex", # 또는 xelatex
    "font.family": "serif",      # LaTeX 기본 폰트와 맞추기 위함
    "text.usetex": True,         # LaTeX 엔진 사용
    "pgf.rcfonts": False,        # Matplotlib 폰트 설정 무시
})

def save_graph(model_name, tasks_dict, save_dir, filename):
    """
    지정된 디렉토리에서 aggregates.json 파일들을 읽어 
    FLOPs vs Head(eta) 그래프를 그리고 이미지 파일로 저장합니다.
    """
    # 1. 대상 폴더가 없으면 생성 및 도화지 깔기
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    styles = {
        'book':  {'color': '0.8', 'linestyle': '-',  'marker': 'D', 'label': 'Easy'},      # 검정 실선
        'code':  {'color': '0.6', 'linestyle': '--', 'marker': 's', 'label': 'Byte'},      # 진회색 파선
        'robot': {'color': '0.4', 'linestyle': '-.', 'marker': '^', 'label': 'Robot'},     # 회색 1점쇄선
        'byte':  {'color': '0.2', 'linestyle': ':',  'marker': '*', 'label': 'Code'},      # 연회색 점선
        'easy':  {'color': '0.0', 'linestyle': (0, (3, 1, 1, 1)), 'marker': '>', 'label': 'Book'} # 검정 특수 점선
    }

    hatches = {
        'book': '///',   # 우상향 사선
        'code': '\\\\',  # 좌상향 사선
        'robot': '---',  # 점무늬
        'byte': '|||',   # 그물무늬
        'easy': ''    # 가로선
    }

    all_etas = set()
    
    # 2. 각 Task별로 반복
    for i, (task_name, data_base_dir) in enumerate(tasks_dict.items()):
        file_paths = glob.glob(os.path.join(data_base_dir, "head*_aggregates.json"))
        if not file_paths:
            print(f"경고: {task_name} - '{data_base_dir}'에서 데이터를 찾을 수 없습니다.")
            continue

        data_points = []
        
        # --- [수정] 파일 읽기 루프 (여기서는 데이터 수집만 합니다) ---
        for path in file_paths:
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
                    eta = data["setup"]["eta"]
                    mean_flops = data["total_flops"]["mean"]
                    std_flops = data["total_flops"]["std"]
                    data_points.append((eta, mean_flops, std_flops))
            except Exception as e:
                print(f"[{path}] 실패: {e}")
                continue
        # -------------------------------------------------------------
        
        if not data_points:
            continue
            
        # 3. 데이터 정렬 및 정규화 (해당 Task의 데이터를 모두 모은 후 1번만 실행)
        data_points.sort(key=lambda x: x[0])
        baseline_flops = data_points[0][1]
        
        etas = [pt[0] for pt in data_points]
        normalized_means = [pt[1] / baseline_flops for pt in data_points]
        normalized_stds = [pt[2] / baseline_flops for pt in data_points]
        
        means_arr = np.array(normalized_means)
        stds_arr = np.array(normalized_stds)

        # 2. 이제 정상적으로 같은 위치의 원소끼리 계산됨 (Upper Bound 계산)
        upper_bound = means_arr + 3*stds_arr

        # 3. 최적 인덱스 추출
        min_idx = np.argmin(upper_bound)

        # 4. 최적점의 X좌표와 Y좌표 (그래프에 찍을 점의 위치는 평균값 기준)
        opt_eta = etas[min_idx]
        opt_val = normalized_means[min_idx]

        all_etas.update(etas)
        style = styles[task_name]
        # 4. 그래프 그리기
        # [수정] label을 model_name이 아닌 task_name으로 변경
        plt.plot(
            etas, normalized_means, linestyle=style['linestyle'],
            marker=style['marker'],
            label=f'{task_name.capitalize()}', color ='0.3', markersize=7
        )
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
                color=style['color'],
                alpha=0.15,
                hatch=hatches[task_name], 
                edgecolor='gray', linewidth=0.5
            )
            
    # --- [수정] 스타일 설정, 저장 및 닫기는 모든 Task를 그린 후 마지막에 1번만 실행 ---
    plt.xlabel(r'Number of Heads ($\eta$)', fontsize=14)
    plt.ylabel('Total FLOPs Ratio', fontsize=14)
    # plt.title(filename, fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0,1.2)
    
    if all_etas:
        plt.xticks(sorted(list(all_etas)))
    
    plt.legend() # 범례 추가
    plt.tight_layout()
    
    # 6. 이미지 저장 및 메모리 해제
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, format='pgf', bbox_inches='tight')
    # plt.savefig(save_path, dpi=300)
    plt.close() # 모델 하나당 그래프 1개가 끝났을 때 닫기
    
    print(f"그래프 저장 완료: {save_path}")

if __name__ == '__main__':
    model_configs = [
        "llama2_7b",
        "llama2_13b",
        "llama2_70b",
        "llama3_2_1b"
    ]
    
    tasks = ['book', 'code', 'byte', 'robot', 'easy']
    
    for model in model_configs:
        tasks_info = {}
        for task in tasks:
            path = f'/home/son/Desktop/gits/mtp-mcs/results2/{task}_configs/{model}.json_in285_out100'
            tasks_info[task] = path
            
        save_graph(
            model_name=model,
            tasks_dict=tasks_info,
            save_dir='results2/graph_combined',
            filename=f'{model}_combined_tasks.pgf'
        )

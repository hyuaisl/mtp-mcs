import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt

def save_graph(model_name, tasks_dict, save_dir, filename):
    """
    지정된 디렉토리에서 aggregates.json 파일들을 읽어 
    FLOPs vs Head(eta) 그래프를 그리고 이미지 파일로 저장합니다.
    """
    # 1. 대상 폴더가 없으면 생성 및 도화지 깔기
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'] 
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
        
        min_idx = np.argmin(normalized_means)
        opt_eta = etas[min_idx]
        opt_val = normalized_means[min_idx]

        all_etas.update(etas)
        color = colors[i % len(colors)]

        # 4. 그래프 그리기
        # [수정] label을 model_name이 아닌 task_name으로 변경
        plt.plot(
            etas, normalized_means, marker='o', 
            label=f'{task_name.capitalize()}', color=color, markersize=7
        )
        plt.plot(opt_eta, opt_val, marker='o', color='black', markersize=9, zorder=5)
        # # 에러바 처리
        # if len(normalized_means) > 1:
        #     lower_error = np.zeros(len(normalized_means)-1)
        #     upper_error = 3 * np.array(normalized_stds[1:])
        #     plt.errorbar(
        #         x=etas[1:], y=normalized_means[1:], yerr=[lower_error, upper_error], 
        #         fmt='none', ecolor=color, capsize=4, alpha=0.6
        #     )
            
    # --- [수정] 스타일 설정, 저장 및 닫기는 모든 Task를 그린 후 마지막에 1번만 실행 ---
    plt.xlabel(r'Number of Heads ($\eta$)', fontsize=14)
    plt.ylabel('Total FLOPs Ratio', fontsize=14)
    plt.title(filename, fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0,1.2)
    
    if all_etas:
        plt.xticks(sorted(list(all_etas)))
    
    plt.legend() # 범례 추가
    plt.tight_layout()
    
    # 6. 이미지 저장 및 메모리 해제
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.close() # 모델 하나당 그래프 1개가 끝났을 때 닫기
    
    print(f"그래프 저장 완료: {save_path}")

if __name__ == '__main__':
    model_configs = [
        "llama2_7b",
        "llama2_13b",
        "llama2_70b",
        "small_1b"
    ]
    
    tasks = ['easy', 'robot', 'code', 'wiki', 'book']
    
    for model in model_configs:
        tasks_info = {}
        for task in tasks:
            path = f'/home/son/Desktop/gits/mtp-mcs/results/{task}_configs/{model}.json_in285_out100'
            tasks_info[task] = path
            
        save_graph(
            model_name=model,
            tasks_dict=tasks_info,
            save_dir='results/graph_combined',
            filename=f'{model}_combined_tasks.png'
        )
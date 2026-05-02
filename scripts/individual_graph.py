import json
import glob
import os
import matplotlib.pyplot as plt
import numpy as np

def save_graph(data_base_dir: str, save_dir: str, filename: str, model_y_lim: tuple):
    """
    지정된 디렉토리에서 aggregates.json 파일들을 읽어 
    FLOPs vs Head(eta) 그래프를 그리고 이미지 파일로 저장합니다.
    
    :param data_base_dir: 데이터(JSON 파일들)가 있는 최상위 폴더 경로
    :param save_dir: 그래프 이미지를 저장할 대상 폴더 경로
    :param filename: 저장할 이미지 파일의 이름
    """
    # 1. 대상 폴더가 없으면 생성
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. 모든 aggregates.json 파일 찾기
    file_paths = glob.glob(os.path.join(data_base_dir, "head*_aggregates.json"))
    
    if not file_paths:
        print(f"경고: '{data_base_dir}' 하위에서 aggregates.json을 찾을 수 없습니다.")
        return

    data_points = []
    
    # 3. 데이터 추출 (이미 계산된 mean, std 사용)
    for path in file_paths:
        try:
            with open(path, 'r') as f:
                data = json.load(f)
                
                # aggregates.json 구조에 맞춰 바로 가져오기
                eta = data["setup"]["eta"]
                mean_flops = data["total_flops"]["mean"]
                std_flops = data["total_flops"]["std"]
                
                data_points.append((eta, mean_flops, std_flops))
        except Exception as e:
            print(f"[{path}] 파일 읽기 또는 파싱 실패: {e}")
            continue
            
    # 4. 데이터 정렬 (eta 오름차순)
    data_points.sort(key=lambda x: x[0])
    
    if not data_points:
        print("그래프를 그릴 유효한 데이터가 없습니다.")
        return

    etas = [pt[0] for pt in data_points]
    means = [pt[1] for pt in data_points]
    stds = [pt[2] for pt in data_points]

    means_tflops = [m / 1e12 for m in means]
    stds_tflops = [s / 1e12 for s in stds]
    
    # 5. 백그라운드에서 그래프 그리기
    plt.figure(figsize=(10, 6))
    
    plt.plot(
        etas, means_tflops, marker = 'o',
        color='#1f77b4', markersize=8
    )
    lower_error = np.zeros(len(means_tflops)-1)
    upper_error = 3 * np.array(stds_tflops[1:])

    _, caps, _ = plt.errorbar(
            x=etas[1:], y=means_tflops[1:], yerr=[lower_error, upper_error], 
            capsize=5, capthick=1.5, elinewidth=1.5, markersize=8,
            alpha=0.9, ecolor='#d62728'
        )
    caps[0].set_visible(False)
    
    plt.xlabel('Number of Heads ($\eta$)', fontsize=14)
    plt.ylabel('Total FLOPs', fontsize=14)
    plt.ylim(model_y_lim)
    plt.title(filename, fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(etas)
    plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    plt.tight_layout()
    
    # 6. 이미지 저장 및 메모리 해제
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.close() 
    
    print(f"그래프 저장 완료: {save_path}")

if __name__ == '__main__':
    model_configs = ["llama2_7b",
                    "llama2_13b", 
                    "llama2_70b", 
                    "small_1b"
                ]
    for task in ["book", "code"]:   
        for model in model_configs:
            if model == "llama2_7b":
                model_y_lim = (120, 450)
            elif model == "llama2_13b":
                model_y_lim = (225, 900)
            elif model == "llama2_70b":
                model_y_lim = (1100, 5000)
            else:
                model_y_lim = (20, 80)
            save_graph(f'/home/son/Desktop/gits/mtp-mcs/results/{task}_configs/{model}.json_in285_out100',
                    'results/graph2', f'{task}_{model}_in285_out100_3sigma.png', model_y_lim)
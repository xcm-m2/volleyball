import os
import glob
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= 配置路径 =================
BASE_DIR = "/sdd/xcm"
DEEP_EIOU_DIR = os.path.join(BASE_DIR, "Deep-EIoU/Deep-EIoU")
SPORTSMOT_DIR = os.path.join(BASE_DIR, "SportsMOT")
SPORTSMOT2_DIR = os.path.join(BASE_DIR, "SportsMOT2")
TRACKEVAL_DIR = os.path.join(BASE_DIR, "TrackEval")
TRACKEVAL_DATA_DIR = os.path.join(TRACKEVAL_DIR, "data/trackers/mot_challenge/DeepEIoU-xcm/data")

# ================= 环境解释器路径 =================
PYTHON_DEEP_EIOU = "/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python"
PYTHON_TRACKEVAL = "/home/soft/miniconda3/envs/trackeval/bin/python"

# ================= 并发配置 =================
MAX_CONCURRENT = 10  # 可以根据你的显卡显存大小调整（比如24G显存可以设为3或4）

# 创建 TrackEval 的目标结果文件夹
os.makedirs(TRACKEVAL_DATA_DIR, exist_ok=True)

def process_and_move_result(source_txt, target_txt):
    """读取时间戳 txt 文件，将第一列帧号 +1，并保存为序列名 txt"""
    if not os.path.exists(source_txt):
        return
        
    with open(source_txt, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    new_lines = []
    for line in lines:
        parts = line.strip().split(',')
        if len(parts) > 0 and parts[0].isdigit():
            # 第一列（帧号）加 1
            parts[0] = str(int(parts[0]) + 1)
            new_lines.append(','.join(parts) + '\n')
            
    with open(target_txt, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    print(f"[+] 成功处理并保存结果: {os.path.basename(target_txt)}")

def analyze_single_video(base_dir, seq_name):
    """并发执行的单个任务函数"""
    seq_dir = os.path.join(base_dir, seq_name)
    if not os.path.isdir(seq_dir):
        return
        
    # 1. 获取专属的 valid_numbers
    number_txt_path = os.path.join(seq_dir, "number.txt")
    valid_numbers = '1'
    if os.path.exists(number_txt_path):
        with open(number_txt_path, 'r', encoding='utf-8') as f:
            valid_numbers = f.read().strip()
            
    # 2. 查找视频文件
    video_files = [f for f in os.listdir(seq_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
    if not video_files:
        return
    video_path = os.path.join(seq_dir, video_files[0])
    
    # 3. 设置当前子进程独立的环境变量
    env = os.environ.copy()
    new_pythonpath = f"{DEEP_EIOU_DIR}:{os.path.join(DEEP_EIOU_DIR, 'reid')}"
    env["PYTHONPATH"] = f"{new_pythonpath}:{env.get('PYTHONPATH', '')}"
    env["VALID_NUMBERS"] = valid_numbers  # 注入进程专属的号码
    
    # 4. 运行 demo.py (增加 -expn 参数隔离输出目录)
    cmd = [
        PYTHON_DEEP_EIOU, "tools/demo.py",
        "--path", video_path,
        "--save_result", "True",
        "-expn", seq_name  # 指定实验名，这样输出就不会跟其他进程打架
    ]
    
    print(f"---> 开始并行分析: {seq_name}")
    subprocess.run(cmd, env=env, cwd=DEEP_EIOU_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) 
    
    # 5. 查找刚生成的独立 txt 文件并处理
    vis_folder = os.path.join(DEEP_EIOU_DIR, "YOLOX_outputs", seq_name, "track_vis")
    if os.path.exists(vis_folder):
        all_txts = glob.glob(os.path.join(vis_folder, "*.txt"))
        if all_txts:
            latest_txt = max(all_txts, key=os.path.getmtime)
            
            # 去掉序列名开头的“排球”两个字
            target_seq_name = seq_name
            if target_seq_name.startswith("排球"):
                target_seq_name = target_seq_name[2:]
                
            target_txt = os.path.join(TRACKEVAL_DATA_DIR, f"{target_seq_name}.txt")
            process_and_move_result(latest_txt, target_txt)
        else:
            print(f"[!] 警告: {seq_name} 未找到 txt 文件！")
    else:
        print(f"[!] 警告: {seq_name} 未生成输出目录！")

def main():
    print(f"\n========== 第一步：开始并发运行 DeepEIoU (最大并发数: {MAX_CONCURRENT}) ==========")
    
    # 获取所有序列名及其对应的基础目录
    tasks = []
    if os.path.exists(SPORTSMOT_DIR):
        tasks.extend([(SPORTSMOT_DIR, d) for d in os.listdir(SPORTSMOT_DIR) if os.path.isdir(os.path.join(SPORTSMOT_DIR, d))])
    if os.path.exists(SPORTSMOT2_DIR):
        tasks.extend([(SPORTSMOT2_DIR, d) for d in os.listdir(SPORTSMOT2_DIR) if os.path.isdir(os.path.join(SPORTSMOT2_DIR, d))])
    
    # 使用线程池并发执行视频分析
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = [executor.submit(analyze_single_video, base_dir, seq) for base_dir, seq in tasks]
        for future in as_completed(futures):
            # 等待所有任务完成
            pass

    print("\n========== 第二步：开始运行 TrackEval 评估 ==========")
    os.chdir(TRACKEVAL_DIR)
    
    eval_cmd = [
        PYTHON_TRACKEVAL, "scripts/run_mot_challenge.py",
        "--BENCHMARK", "Mydataset",
        "--SPLIT_TO_EVAL", "train",
        "--TRACKERS_TO_EVAL", "DeepEIoU-xcm",
        "--METRICS", "HOTA", "CLEAR", "Identity",
        "--USE_PARALLEL", "False",
        "--DO_PREPROC", "False",
        "--SKIP_SPLIT_FOL", "True"
    ]
    
    subprocess.run(eval_cmd)
    print("\n========== 全部任务执行完毕！ ==========")

if __name__ == "__main__":
    main()

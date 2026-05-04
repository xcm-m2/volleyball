"""
批量跑女排数据集前 N 个视频。
- 视频：/sdd/xcm/volleyballDataset/volleyball-{i}.mp4
- 号码：/sdd/xcm/number/number-{i}.txt（逗号分隔整数，如 "8,13,14,15,16,18"）
将号码转成 '"8","13",...' 字符串集合形式注入 VALID_NUMBERS，匹配 OCR 输出。

用法（在 Deep-EIoU 目录下）：
    python run_volleyball_batch.py            # 默认前 10 个
    python run_volleyball_batch.py 1 20       # 跑 1..20
    python run_volleyball_batch.py --ids 3 7 9
"""
import os
import sys
import subprocess
from datetime import datetime

# ============== 路径配置 ==============
DEEP_EIOU_DIR = "/sdd/xcm/Deep-EIoU/Deep-EIoU"
VIDEO_DIR = "/sdd/xcm/volleyballDataset"
NUMBER_DIR = "/sdd/xcm/number"
PYTHON_BIN = "/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python"

# demo.py 需要的实验/权重参数（按你已有 setup 调整）
EXP_FILE = "yolox/yolox_x_ch_sportsmot.py"
CKPT     = "checkpoints/best_ckpt.pth.tar"


def parse_number_file(path):
    """读 '8,13,14,15,16,18'，返回 '"8","13","14","15","16","18"'。"""
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read().strip()
    nums = [n.strip() for n in raw.split(',') if n.strip()]
    return ",".join(f'"{n}"' for n in nums)


def run_one(idx):
    video_path  = os.path.join(VIDEO_DIR,  f"volleyball-{idx}.mp4")
    number_path = os.path.join(NUMBER_DIR, f"number-{idx}.txt")

    if not os.path.exists(video_path):
        print(f"[skip] {video_path} 不存在")
        return False
    if not os.path.exists(number_path):
        print(f"[skip] {number_path} 不存在")
        return False

    valid_numbers = parse_number_file(number_path)
    expn = f"volleyball-{idx}"

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{DEEP_EIOU_DIR}:{os.path.join(DEEP_EIOU_DIR, 'reid')}:{env.get('PYTHONPATH','')}"
    env["VALID_NUMBERS"] = valid_numbers

    cmd = [
        PYTHON_BIN, "tools/demo.py",
        "-f", EXP_FILE,
        "-c", CKPT,
        "--path", video_path,
        "--save_result", "True",
        "--with-reid",
        "--fp16", "--fuse",
        "-expn", expn,
    ]

    print(f"\n===> [{datetime.now():%H:%M:%S}] {expn}")
    print(f"     video  = {video_path}")
    print(f"     valid  = {valid_numbers}")
    rc = subprocess.run(cmd, env=env, cwd=DEEP_EIOU_DIR).returncode
    print(f"<=== {expn} returncode={rc}")
    return rc == 0


def parse_args(argv):
    if "--ids" in argv:
        i = argv.index("--ids")
        return [int(x) for x in argv[i+1:]]
    if len(argv) == 0:
        return list(range(1, 11))
    if len(argv) == 1:
        return list(range(1, int(argv[0]) + 1))
    if len(argv) == 2:
        return list(range(int(argv[0]), int(argv[1]) + 1))
    raise SystemExit("用法: run_volleyball_batch.py [N | START END | --ids id1 id2 ...]")


def main():
    ids = parse_args(sys.argv[1:])
    print(f"将串行处理 {len(ids)} 个视频: {ids}")
    ok = 0
    for i in ids:
        if run_one(i):
            ok += 1
    print(f"\n===== 完成 {ok}/{len(ids)} =====")


if __name__ == "__main__":
    main()

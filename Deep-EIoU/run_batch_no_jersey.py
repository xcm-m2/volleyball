"""
批量跑女排数据集，使用原版 Deep-EIoU（不做号码匹配）。
用法：
    python run_batch_no_jersey.py              # 默认跑所有 102+ 视频
    python run_batch_no_jersey.py 102 120      # 跑 102..120
    python run_batch_no_jersey.py --ids 109 115 120
"""
import os
import sys
import subprocess
import glob
import re
from datetime import datetime

DEEP_EIOU_DIR = "/sdd/xcm/Deep-EIoU/Deep-EIoU"
VIDEO_DIR     = "/sdd/xcm/volleyballDataset"
PYTHON_BIN    = "/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python"
EXP_FILE      = "yolox/yolox_x_ch_sportsmot.py"
CKPT          = "checkpoints/best_ckpt.pth.tar"


def all_ids_ge102():
    pattern = os.path.join(VIDEO_DIR, "volleyball-*.mp4")
    ids = []
    for f in glob.glob(pattern):
        m = re.search(r'volleyball-(\d+)\.mp4$', f)
        if m:
            n = int(m.group(1))
            if n >= 102:
                ids.append(n)
    return sorted(ids)


def run_one(idx):
    video_path = os.path.join(VIDEO_DIR, f"volleyball-{idx}.mp4")
    if not os.path.exists(video_path):
        print(f"[skip] {video_path} 不存在")
        return False

    expn = f"volleyball-{idx}"
    env  = os.environ.copy()
    env["PYTHONPATH"] = f"{DEEP_EIOU_DIR}:{os.path.join(DEEP_EIOU_DIR, 'reid')}:{env.get('PYTHONPATH','')}"

    cmd = [
        PYTHON_BIN, "tools/demo.py",
        "-f", EXP_FILE,
        "-c", CKPT,
        "--path", video_path,
        "--save_result", "True",
        "--fp16", "--fuse",
        "--no_jersey",
        "-expn", expn,
    ]

    print(f"\n===> [{datetime.now():%H:%M:%S}] {expn}")
    print(f"     video = {video_path}")
    rc = subprocess.run(cmd, env=env, cwd=DEEP_EIOU_DIR).returncode
    print(f"<=== {expn} returncode={rc}")
    return rc == 0


def parse_args(argv):
    if "--ids" in argv:
        i = argv.index("--ids")
        return [int(x) for x in argv[i+1:]]
    if len(argv) == 0:
        return all_ids_ge102()
    if len(argv) == 1:
        return [int(argv[0])]
    if len(argv) == 2:
        return list(range(int(argv[0]), int(argv[1]) + 1))
    raise SystemExit("用法: run_batch_no_jersey.py [START END | --ids id1 id2 ...]")


def main():
    ids = parse_args(sys.argv[1:])
    print(f"将串行处理 {len(ids)} 个视频（原版 Deep-EIoU，无号码匹配）: {ids}")
    ok = 0
    for i in ids:
        if run_one(i):
            ok += 1
    print(f"\n===== 完成 {ok}/{len(ids)} =====")


if __name__ == "__main__":
    main()

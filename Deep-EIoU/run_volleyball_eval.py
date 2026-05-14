"""
准备 TrackEval 目录结构并运行评估。

步骤：
  1. 把手工标注 GT (trackers/DeepEIoU-xcm/data/volleyball-N.txt) 搬到 gt/ 目录
  2. 生成 seqinfo.ini + seqmap
  3. 找最新 tracker 输出，降采样 30→5fps 并转 1-indexed 帧号
  4. 运行 TrackEval (HOTA / CLEAR / Identity)

用法（在 Deep-EIoU 目录下）：
    python run_volleyball_eval.py              # 默认 volleyball-1..10
    python run_volleyball_eval.py 1 5          # 只评估 1..5
    python run_volleyball_eval.py --ids 1 3 7  # 只评估指定编号
"""
import os, sys, glob, subprocess

# ============== 路径配置 ==============
DEEP_EIOU_DIR    = "/sdd/xcm/Deep-EIoU/Deep-EIoU"
TRACKEVAL_DIR    = "/sdd/xcm/TrackEval"
GT_ANNOT_SRC     = os.path.join(TRACKEVAL_DIR, "data/trackers/mot_challenge/DeepEIoU-xcm/data")
GT_DST           = os.path.join(TRACKEVAL_DIR, "data/gt/mot_challenge")
TRACKER_DST      = os.path.join(TRACKEVAL_DIR, "data/trackers/mot_challenge/DeepEIoU-xcm-number/data")
SEQMAP_DIR       = os.path.join(TRACKEVAL_DIR, "data/gt/mot_challenge/seqmaps")
PYTHON_TRACKEVAL = "/home/soft/miniconda3/envs/trackeval/bin/python"

SRC_FPS  = 30
DST_FPS  = 5
STRIDE   = SRC_FPS // DST_FPS   # 6
VID_W, VID_H = 1920, 1080


# ============== 辅助函数 ==============

def strip_linenum(line):
    """去掉 'linenum\t' 前缀，返回纯 MOT 行。"""
    line = line.strip()
    if '\t' in line:
        _, payload = line.split('\t', 1)
        return payload
    return line


def prepare_gt(seq_name, annot_src):
    """把 line_num\t 格式的 GT 转换到标准 gt.txt，帧号 +1 变成 1-indexed，返回 seqLength。"""
    gt_dir = os.path.join(GT_DST, seq_name, "gt")
    os.makedirs(gt_dir, exist_ok=True)
    dst_path = os.path.join(gt_dir, "gt.txt")

    # 探测源文件格式: 看首条记录的 frame_id
    src_already_5fps = False
    with open(annot_src) as f:
        for raw in f:
            row = strip_linenum(raw)
            if not row:
                continue
            try:
                first_fid = int(row.split(',')[0])
                src_already_5fps = (first_fid == 1)
                break
            except ValueError:
                continue

    max_frame = 0
    lines_out = []
    seen = set()
    dup_count = 0
    with open(annot_src) as f:
        for raw in f:
            row = strip_linenum(raw)
            if not row:
                continue
            parts = row.split(',')
            try:
                fid = int(parts[0])
                tid = int(parts[1])
            except (ValueError, IndexError):
                continue
            # 自动检测格式: 0-indexed 30fps 需降采样; 1-indexed 5fps 已是目标格式
            if src_already_5fps:
                new_fid = fid
            else:
                if fid % STRIDE != 0:
                    continue
                new_fid = fid // STRIDE + 1
            key = (new_fid, tid)
            if key in seen:
                dup_count += 1
                continue
            seen.add(key)
            parts[0] = str(new_fid)
            if new_fid > max_frame:
                max_frame = new_fid
            lines_out.append(','.join(parts))

    if dup_count:
        print(f"  [去重] 删除 {dup_count} 条重复标注行")
    with open(dst_path, 'w') as f:
        f.write('\n'.join(lines_out) + '\n')

    print(f"  GT: {dst_path}  ({len(lines_out)} rows, seqLen={max_frame})")
    return max_frame


def write_seqinfo(seq_name, seq_length):
    seq_dir = os.path.join(GT_DST, seq_name)
    os.makedirs(seq_dir, exist_ok=True)
    path = os.path.join(seq_dir, "seqinfo.ini")
    with open(path, 'w') as f:
        f.write(
            f"[Sequence]\n"
            f"name={seq_name}\n"
            f"imDir=img1\n"
            f"frameRate={DST_FPS}\n"
            f"seqLength={seq_length}\n"
            f"imWidth={VID_W}\n"
            f"imHeight={VID_H}\n"
            f"imExt=.jpg\n"
        )
    print(f"  seqinfo: {path}")


def write_seqmap(seq_names):
    os.makedirs(SEQMAP_DIR, exist_ok=True)
    path = os.path.join(SEQMAP_DIR, "Volleyball-train.txt")
    with open(path, 'w') as f:
        f.write("name\n")
        for s in seq_names:
            f.write(s + "\n")
    print(f"  seqmap: {path}")


def find_latest_tracker_txt(video_name):
    """在 YOLOX_outputs 下找最新修改的 tracker txt。"""
    patterns = [
        os.path.join(DEEP_EIOU_DIR, "YOLOX_outputs", video_name,
                     "track_vis", "*", video_name, f"{video_name}.txt"),
        os.path.join(DEEP_EIOU_DIR, "YOLOX_outputs", "*",
                     "track_vis", "*", video_name, f"{video_name}.txt"),
    ]
    candidates = []
    for p in patterns:
        candidates.extend(glob.glob(p))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def read_seqlen(seq_name):
    info = os.path.join(GT_DST, seq_name, "seqinfo.ini")
    if not os.path.exists(info):
        return None
    for ln in open(info):
        if ln.startswith('seqLength='):
            return int(ln.split('=')[1].strip())
    return None


def process_tracker_output(src_path, dst_path, seq_name=None):
    """降采样 30→5fps，帧号从 0-indexed 转为 1-indexed。Clips OOR frames."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    max_frame = read_seqlen(seq_name) if seq_name else None
    count = 0; clipped = 0
    with open(src_path) as fin, open(dst_path, 'w') as fout:
        for raw in fin:
            raw = raw.strip()
            if not raw:
                continue
            parts = raw.split(',')
            try:
                frame_id = int(parts[0])
            except (ValueError, IndexError):
                continue
            if frame_id % STRIDE != 0:
                continue
            new_frame = frame_id // STRIDE + 1
            if max_frame and new_frame > max_frame:
                clipped += 1
                continue
            parts[0] = str(new_frame)
            fout.write(','.join(parts) + '\n')
            count += 1
    msg = f'  tracker: {dst_path}  ({count} rows)'
    if clipped:
        msg += f' (clipped {clipped} OOR)'
    print(msg)
    return count

# ============== 主流程 ==============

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
    raise SystemExit("用法: run_volleyball_eval.py [N | START END | --ids id1 id2 ...]")


def main():
    ids = parse_args(sys.argv[1:])
    seq_names = [f"volleyball-{i}" for i in ids]

    print(f"\n===== Step 1 & 2: 准备 GT 目录 + seqinfo ({len(ids)} 个序列) =====")
    ok_gt = []
    for seq in seq_names:
        annot_src = os.path.join(GT_ANNOT_SRC, f"{seq}.txt")
        if not os.path.exists(annot_src):
            print(f"  [skip] 找不到 GT 标注: {annot_src}")
            continue
        seq_len = prepare_gt(seq, annot_src)
        write_seqinfo(seq, seq_len)
        ok_gt.append(seq)

    write_seqmap(ok_gt)

    print(f"\n===== Step 3: 处理 tracker 输出 (30fps→5fps) =====")
    ok_tracker = []
    for seq in ok_gt:
        src = find_latest_tracker_txt(seq)
        if src is None:
            print(f"  [skip] 找不到 tracker 输出: {seq}（先跑 run_volleyball_batch.py）")
            continue
        dst = os.path.join(TRACKER_DST, f"{seq}.txt")
        process_tracker_output(src, dst, seq_name=seq)
        ok_tracker.append(seq)

    if not ok_tracker:
        print("\n[错误] 没有找到任何 tracker 输出，请先运行 run_volleyball_batch.py 跑完视频。")
        sys.exit(1)

    if len(ok_tracker) < len(ok_gt):
        missing = set(ok_gt) - set(ok_tracker)
        print(f"\n[警告] 以下序列缺少 tracker 输出，评估将跳过: {missing}")
        # 更新 seqmap 只保留有 tracker 结果的序列
        write_seqmap(ok_tracker)

    print(f"\n===== Step 4: 运行 TrackEval =====")
    cmd = [
        PYTHON_TRACKEVAL, "scripts/run_mot_challenge.py",
        "--BENCHMARK", "Volleyball",
        "--SPLIT_TO_EVAL", "train",
        "--TRACKERS_TO_EVAL", "DeepEIoU-xcm-number",
        "--METRICS", "HOTA", "CLEAR", "Identity",
        "--USE_PARALLEL", "False",
        "--DO_PREPROC", "False",
        "--SKIP_SPLIT_FOL", "True",
    ]
    print("  " + " ".join(cmd))
    subprocess.run(cmd, cwd=TRACKEVAL_DIR)


if __name__ == "__main__":
    main()

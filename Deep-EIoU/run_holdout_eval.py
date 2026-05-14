"""
Holdout evaluation for vol-11..20.
Usage: python run_holdout_eval.py <tracker_name>
  tracker_name: e.g. 'DeepEIoU-xcm-baseline-holdout' or 'DeepEIoU-xcm-v9-holdout'
"""
import os, sys, glob, subprocess

DEEP_EIOU_DIR    = "/sdd/xcm/Deep-EIoU/Deep-EIoU"
TRACKEVAL_DIR    = "/sdd/xcm/TrackEval"
GT_DST           = os.path.join(TRACKEVAL_DIR, "data/gt/mot_challenge")
SEQMAP_DIR       = os.path.join(TRACKEVAL_DIR, "data/gt/mot_challenge/seqmaps")
PYTHON_TRACKEVAL = "/home/soft/miniconda3/envs/trackeval/bin/python"

SRC_FPS = 30
DST_FPS = 5
STRIDE  = SRC_FPS // DST_FPS  # 6

HOLDOUT_IDS = list(range(11, 21))
SEQMAP_NAME = "Volleyball-holdout-train"

def read_seqlen(seq_name):
    info = os.path.join(GT_DST, seq_name, "seqinfo.ini")
    if not os.path.exists(info):
        return None
    for ln in open(info):
        if ln.startswith('seqLength='):
            return int(ln.split('=')[1].strip())
    return None

def find_latest_tracker_txt(video_name):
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

def process_tracker_output(src_path, dst_path, seq_name=None):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    max_frame = read_seqlen(seq_name) if seq_name else None
    count = 0; clipped = 0
    with open(src_path) as fin, open(dst_path, 'w') as fout:
        for raw in fin:
            raw = raw.strip()
            if not raw: continue
            parts = raw.split(',')
            try:
                frame_id = int(parts[0])
            except (ValueError, IndexError):
                continue
            if frame_id % STRIDE != 0: continue
            new_frame = frame_id // STRIDE + 1
            if max_frame and new_frame > max_frame:
                clipped += 1
                continue
            parts[0] = str(new_frame)
            fout.write(','.join(parts) + '\n')
            count += 1
    msg = f'  tracker: {dst_path}  ({count} rows)'
    if clipped: msg += f' (clipped {clipped} OOR)'
    print(msg)
    return count

def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: run_holdout_eval.py <tracker_name>")
    tracker_name = sys.argv[1]
    tracker_dst = os.path.join(TRACKEVAL_DIR, "data/trackers/mot_challenge", tracker_name, "data")
    print(f"=== Holdout eval: tracker={tracker_name} ===")
    print(f"  dst: {tracker_dst}")

    ok = []
    for vid in HOLDOUT_IDS:
        seq = f"volleyball-{vid}"
        src = find_latest_tracker_txt(seq)
        if not src:
            print(f"  [skip] no tracker output for {seq}")
            continue
        print(f"  {seq}: {src}")
        dst = os.path.join(tracker_dst, f"{seq}.txt")
        n = process_tracker_output(src, dst, seq_name=seq)
        if n > 0:
            ok.append(seq)

    # Update holdout seqmap to only the sequences we have tracker for
    seqmap_path = os.path.join(SEQMAP_DIR, f"{SEQMAP_NAME}.txt")
    with open(seqmap_path, 'w') as f:
        f.write('name\n')
        for s in ok:
            f.write(s + '\n')
    print(f"  seqmap: {seqmap_path}  ({len(ok)} seqs)")

    # Run TrackEval
    print(f"\n=== Running TrackEval ===")
    cmd = [
        PYTHON_TRACKEVAL, "scripts/run_mot_challenge.py",
        "--BENCHMARK", "Volleyball-holdout",
        "--SPLIT_TO_EVAL", "train",
        "--TRACKERS_TO_EVAL", tracker_name,
        "--METRICS", "HOTA", "CLEAR", "Identity",
        "--USE_PARALLEL", "False",
        "--DO_PREPROC", "False",
        "--SKIP_SPLIT_FOL", "True",
    ]
    print("  " + " ".join(cmd))
    subprocess.run(cmd, cwd=TRACKEVAL_DIR)

if __name__ == "__main__":
    main()

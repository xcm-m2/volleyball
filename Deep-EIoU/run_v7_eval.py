"""
v7 + jersey post-process 评分 wrapper。
对每个 vol，先 postprocess_jersey.py 合并 track（30fps），再降采样到 5fps，写到指定 tracker 目录。
"""
import os, sys, glob, subprocess

DEEP_EIOU_DIR = "/sdd/xcm/Deep-EIoU/Deep-EIoU"
TRACKEVAL_DIR = "/sdd/xcm/TrackEval"
TRACKER_NAME  = os.environ.get("TRACKER_NAME", "DeepEIoU-xcm-v7post")
PYTHON_BIN    = "/home/soft/miniconda3/envs/DeepEIoU-xcm/bin/python"
PY_EVAL       = "/home/soft/miniconda3/envs/trackeval/bin/python"
STRIDE        = 6

POST_KW = {
    'min_conf_sum':  os.environ.get('POST_MIN_CONF_SUM',  '1.0'),
    'min_count':     os.environ.get('POST_MIN_COUNT',     '3'),
    'max_gap':       os.environ.get('POST_MAX_GAP',       '30'),
    'max_overlap':   os.environ.get('POST_MAX_OVERLAP',   '2'),
    'spatial_thresh':os.environ.get('POST_SPATIAL_THRESH','200'),
}

def find_latest(vid):
    base = f"{DEEP_EIOU_DIR}/YOLOX_outputs/volleyball-{vid}/track_vis"
    if not os.path.isdir(base):
        return None, None
    ts_dirs = [d for d in os.listdir(base) if os.path.isdir(f"{base}/{d}")]
    if not ts_dirs:
        return None, None
    ts = sorted(ts_dirs)[-1]
    folder = f"{base}/{ts}/volleyball-{vid}"
    txt = f"{folder}/volleyball-{vid}.txt"
    jersey = f"{folder}/volleyball-{vid}_jersey.json"
    return (txt if os.path.exists(txt) else None), (jersey if os.path.exists(jersey) else None)

def postprocess(txt, jersey, out_path):
    cmd = [PYTHON_BIN, f"{DEEP_EIOU_DIR}/postprocess_jersey.py",
           "--txt", txt, "--jersey", jersey, "--out", out_path,
           "--min_conf_sum",  POST_KW['min_conf_sum'],
           "--min_count",     POST_KW['min_count'],
           "--max_gap",       POST_KW['max_gap'],
           "--max_overlap",   POST_KW['max_overlap'],
           "--spatial_thresh",POST_KW['spatial_thresh']]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr); raise SystemExit(r.returncode)

def read_seqlen(seq_name):
    info = f"{TRACKEVAL_DIR}/data/gt/mot_challenge/{seq_name}/seqinfo.ini"
    if not os.path.exists(info): return None
    for ln in open(info):
        if ln.startswith('seqLength='):
            return int(ln.split('=')[1].strip())
    return None

def downsample(src, dst, seq_name=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    max_frame = read_seqlen(seq_name) if seq_name else None
    n = 0; clipped = 0
    with open(src) as fin, open(dst, 'w') as fout:
        for ln in fin:
            ln = ln.strip()
            if not ln: continue
            p = ln.split(',')
            if len(p) < 7: continue
            fid = int(p[0])
            if fid % STRIDE != 0: continue
            new_fid = fid // STRIDE + 1
            if max_frame and new_fid > max_frame:
                clipped += 1
                continue
            p[0] = str(new_fid)
            fout.write(','.join(p) + '\n')
            n += 1
    msg = f'  downsampled {n} rows -> {dst}'
    if clipped: msg += f' (clipped {clipped} OOR)'
    print(msg)

def main():
    if len(sys.argv) < 2: ids = list(range(1, 11))
    elif len(sys.argv) == 2: ids = list(range(1, int(sys.argv[1])+1))
    else: ids = [int(x) for x in sys.argv[1:]]

    tracker_data = f"{TRACKEVAL_DIR}/data/trackers/mot_challenge/{TRACKER_NAME}/data"
    os.makedirs(tracker_data, exist_ok=True)
    print(f'tracker dir: {tracker_data}')

    for vid in ids:
        txt, jersey = find_latest(vid)
        if not txt or not jersey:
            print(f'vol-{vid}: SKIP (txt={txt} jersey={jersey})')
            continue
        print(f'\n--- vol-{vid} ---')
        merged30 = f'/tmp/v7post_vol{vid}_30fps.txt'
        postprocess(txt, jersey, merged30)
        downsample(merged30, f'{tracker_data}/volleyball-{vid}.txt', seq_name=f'volleyball-{vid}')

    print(f'\n=== Step: TrackEval ({TRACKER_NAME}) ===')
    cmd = [PY_EVAL, 'scripts/run_mot_challenge.py',
           '--BENCHMARK', 'Volleyball', '--SPLIT_TO_EVAL', 'train',
           '--TRACKERS_TO_EVAL', TRACKER_NAME,
           '--METRICS', 'HOTA', 'CLEAR', 'Identity',
           '--USE_PARALLEL', 'False', '--DO_PREPROC', 'False',
           '--SKIP_SPLIT_FOL', 'True']
    subprocess.run(cmd, cwd=TRACKEVAL_DIR)

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""号码后处理: 同号码、时间不重叠的多个 track 合并成一个 ID。
读 30fps tracker txt + match_number_log.csv，合并后再用同样规则降采样到 5fps。

用法: python postproc_merge_tracks.py <vid_id>
"""
import os, sys, csv, glob, configparser
from collections import defaultdict, Counter

DEEP_EIOU_DIR = '/sdd/xcm/Deep-EIoU/Deep-EIoU'
TR_DST_DIR    = '/sdd/xcm/TrackEval/data/trackers/mot_challenge/DeepEIoU-xcm-number/data'
GT_DIR        = '/sdd/xcm/TrackEval/data/gt/mot_challenge'
STRIDE = 6


def find_latest(vid):
    cands = sorted(glob.glob(os.path.join(
        DEEP_EIOU_DIR, 'YOLOX_outputs', f'volleyball-{vid}',
        'track_vis', '*', f'volleyball-{vid}', f'volleyball-{vid}.txt')),
        key=os.path.getmtime)
    return cands[-1] if cands else None


def load_track_jerseys(log_path):
    """读 match_number_log.csv，返回 {track_id: most_common_jersey or None}"""
    if not os.path.exists(log_path):
        return {}
    votes = defaultdict(Counter)
    with open(log_path) as f:
        rd = csv.DictReader(f)
        for row in rd:
            tid = int(row['track_id'])
            j = row['track_jersey'].strip()
            if j:
                votes[tid][j] += 1
    out = {}
    for tid, c in votes.items():
        out[tid] = c.most_common(1)[0][0]
    return out


def load_tracks_30fps(txt_path):
    """返回 {track_id: [(frame, line), ...]} sorted by frame."""
    tracks = defaultdict(list)
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split(',')
            fid = int(p[0]); tid = int(p[1])
            tracks[tid].append((fid, line))
    for tid in tracks:
        tracks[tid].sort()
    return tracks


def merge_groups(tracks, jerseys):
    """返回 {old_tid: new_tid}. 同 jersey 且时间不重叠的合并到最小 tid。"""
    # 按 jersey 分组
    by_jersey = defaultdict(list)
    for tid, j in jerseys.items():
        if j and tid in tracks:
            by_jersey[j].append(tid)

    remap = {}
    for j, tids in by_jersey.items():
        if len(tids) < 2:
            continue
        # 按起始帧排序
        tids = sorted(tids, key=lambda t: tracks[t][0][0])
        # 贪心：从第一个开始，能合并就合并
        groups = []  # list of (lead_tid, last_frame)
        for tid in tids:
            start = tracks[tid][0][0]
            end   = tracks[tid][-1][0]
            placed = False
            for i, (lead, lead_end) in enumerate(groups):
                if start > lead_end:  # 不重叠
                    remap[tid] = lead
                    groups[i] = (lead, end)
                    placed = True
                    break
            if not placed:
                groups.append((tid, end))
    return remap


def emit_5fps(tracks, remap, dst, seq_len):
    """应用 remap, 降采样到 5fps, 写到 dst (1-indexed, frame <= seq_len)."""
    rows = []
    for tid, items in tracks.items():
        new_tid = remap.get(tid, tid)
        for fid, line in items:
            if fid % STRIDE != 0:
                continue
            new_fid = fid // STRIDE + 1
            if new_fid > seq_len:
                continue
            p = line.split(',')
            p[0] = str(new_fid)
            p[1] = str(new_tid)
            rows.append((new_fid, new_tid, ','.join(p)))
    rows.sort(key=lambda x: (x[0], x[1]))
    # 同 (frame, new_tid) 去重（合并后可能产生重复检测，保留第一个）
    seen = set()
    with open(dst, 'w') as f:
        for fid, tid, line in rows:
            if (fid, tid) in seen:
                continue
            seen.add((fid, tid))
            f.write(line + '\n')
    return len(seen)


def main():
    if len(sys.argv) < 2:
        print('Usage: python postproc_merge_tracks.py <vid_id> [<vid_id> ...]')
        sys.exit(1)
    ids = [int(x) for x in sys.argv[1:]]
    for vid in ids:
        txt = find_latest(vid)
        if not txt:
            print(f'vol-{vid}: no tracker output found')
            continue
        log = os.path.join(os.path.dirname(txt), 'match_number_log.csv')
        jerseys = load_track_jerseys(log)
        tracks = load_tracks_30fps(txt)
        remap = merge_groups(tracks, jerseys)

        ini = configparser.ConfigParser()
        ini.read(os.path.join(GT_DIR, f'volleyball-{vid}', 'seqinfo.ini'))
        seq_len = int(ini['Sequence']['seqLength'])

        dst = os.path.join(TR_DST_DIR, f'volleyball-{vid}.txt')
        n_rows = emit_5fps(tracks, remap, dst, seq_len)

        merged_pairs = [(o, n) for o, n in remap.items()]
        print(f'vol-{vid}: tracks={len(tracks)} jerseys={len(jerseys)} merged={len(merged_pairs)} -> {n_rows} rows')
        if merged_pairs:
            for o, n in merged_pairs:
                j = jerseys.get(o, '?')
                print(f'  T{o}#{j} -> T{n}')


if __name__ == '__main__':
    main()

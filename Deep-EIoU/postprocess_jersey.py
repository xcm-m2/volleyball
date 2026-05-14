"""
Jersey-based track merging (post-processing).

读 tracker txt 输出 + per-track jersey log (JSON)，合并满足条件的同号码 track：
  - 两条 track 号码相同
  - 各自 jersey 总票数 (sum conf) >= MIN_CONF_SUM
  - 时间不重叠（或重叠 <= MAX_OVERLAP 帧）
  - 时间间隔 <= MAX_GAP 帧
  - 端点空间距离 <= SPATIAL_THRESH 像素

输出新 txt：被合并的 track id 重写为最小 root id。
"""
import argparse, json, math, os
from collections import defaultdict


def load_tracks(path):
    out = defaultdict(list)
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            p = ln.split(',')
            if len(p) < 7:
                continue
            f_id = int(p[0]); tid = int(p[1])
            x, y, w, h = map(float, p[2:6])
            sc = float(p[6])
            out[tid].append((f_id, x, y, w, h, sc))
    for tid in out:
        out[tid].sort()
    return out


def aggregate_jersey(log):
    out = {}
    for tid_str, recs in log.items():
        votes = defaultdict(float)
        cnt = defaultdict(int)
        for fr, jn, cf in recs:
            if jn is None or cf is None:
                continue
            if float(cf) <= 0:
                continue
            votes[jn] += float(cf)
            cnt[jn] += 1
        if not votes:
            continue
        best = max(votes.items(), key=lambda x: x[1])
        out[int(tid_str)] = {'jersey': best[0], 'total_conf': best[1],
                              'count': cnt[best[0]], 'all_votes': dict(votes)}
    return out


def union_find_factory():
    parent = {}
    def find(x):
        if x not in parent:
            parent[x] = x
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return find, union, parent


def center(box):
    x, y, w, h = box
    return (x + w / 2, y + h / 2)


def merge(tracks, jersey, min_conf_sum=1.0, min_count=3,
          max_gap=30, max_overlap=2, spatial_thresh=200):
    find, union, parent = union_find_factory()
    info = {}
    for tid, recs in tracks.items():
        f_first = recs[0][0]; f_last = recs[-1][0]
        info[tid] = {
            'f_first': f_first, 'f_last': f_last,
            'box_first': recs[0][1:5], 'box_last': recs[-1][1:5],
        }
        find(tid)

    by_jersey = defaultdict(list)
    for tid, jdata in jersey.items():
        if tid not in info:
            continue
        if jdata['total_conf'] >= min_conf_sum and jdata['count'] >= min_count:
            by_jersey[jdata['jersey']].append(tid)

    merges = []
    for jn, tids in by_jersey.items():
        if len(tids) < 2:
            continue
        tids = sorted(tids, key=lambda t: info[t]['f_first'])
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                A, B = tids[i], tids[j]
                a = info[A]; b = info[B]
                gap = b['f_first'] - a['f_last']
                if gap < -max_overlap:
                    continue
                if gap > max_gap:
                    continue
                cA = center(a['box_last']); cB = center(b['box_first'])
                dist = math.hypot(cA[0] - cB[0], cA[1] - cB[1])
                if dist > spatial_thresh:
                    continue
                rA, rB = find(A), find(B)
                if rA == rB:
                    continue
                union(A, B)
                merges.append({'A': A, 'B': B, 'jersey': jn, 'gap': gap,
                                'dist': round(dist, 1)})
    return find, merges


def write_tracks(tracks, find, out_path):
    rows = []
    for tid, recs in tracks.items():
        root = find(tid)
        for r in recs:
            rows.append((r[0], root, r[1], r[2], r[3], r[4], r[5]))
    rows.sort()
    with open(out_path, 'w') as f:
        for r in rows:
            f.write(f'{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.2f},-1,-1,-1\n')
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--txt', required=True)
    ap.add_argument('--jersey', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min_conf_sum', type=float, default=1.0)
    ap.add_argument('--min_count', type=int, default=3)
    ap.add_argument('--max_gap', type=int, default=30)
    ap.add_argument('--max_overlap', type=int, default=2)
    ap.add_argument('--spatial_thresh', type=float, default=200.0)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    tracks = load_tracks(args.txt)
    with open(args.jersey) as f:
        log = json.load(f)
    jersey = aggregate_jersey(log)
    find, merges = merge(tracks, jersey,
                         min_conf_sum=args.min_conf_sum,
                         min_count=args.min_count,
                         max_gap=args.max_gap,
                         max_overlap=args.max_overlap,
                         spatial_thresh=args.spatial_thresh)
    n_rows = write_tracks(tracks, find, args.out)
    n_in = len(tracks)
    roots = {find(tid) for tid in tracks}
    print(f'in: {n_in} tracks, {n_rows} rows; merges: {len(merges)}; out: {len(roots)} tracks')
    if args.verbose:
        for m in merges:
            print(m)


if __name__ == '__main__':
    main()

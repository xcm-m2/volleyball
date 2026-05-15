"""号码引导的 ID 合并（Phase 2）。

利用号码作为遮挡鲁棒的身份信号，把 Re-ID 失效导致的 ID 分裂修复——
当两条轨迹被识别为同一号码、且空间-时间几何关系合理时，把它们合并成一个 ID。

输入：
  - results: list[str]  MOT 格式行："{frame},{id},{x1},{y1},{w},{h},{score},-1,-1,-1\n"
  - track_jersey_log: dict[int, list[(frame_id, jersey_str, number_conf)]]
                      （由 demo.py 在 tracking 过程中收集）

输出：
  - new_results: 经过 ID 重映射的 results
  - merge_events: list[(cand_tid, kept_tid, jersey, reason)]，全部决策日志

环境变量（用于调参，不重跑代码就可以扫阈值）：
  ID_MERGE_OFF=1           关闭合并（默认开启）
  ID_MERGE_CONF=0.6        每条轨迹的号码 conf 阈值
  ID_MERGE_MIN_FRAMES=2    号码 high-conf 至少出现的帧数
  ID_MERGE_GAP=30          非重叠场景允许的最大时间 gap（帧）
  ID_MERGE_OVERLAP_DIST=50  重叠场景同帧 bbox 中心距离阈值（默认 50：仅合并极近距离的
                            重叠（真实 ID 分裂），避免 OCR 误读把不同球员误合并）
"""

import os
from collections import defaultdict


def _aggregate_track_jersey(track_jersey_log, conf_thresh, min_frames):
    """对每个 track 按 conf 加权投票，返回 {tid: best_jersey or None}."""
    out = {}
    for tid, logs in track_jersey_log.items():
        tid_int = int(tid)
        if not logs:
            out[tid_int] = None
            continue
        scores = defaultdict(float)
        n_high = 0
        for _, jersey, conf in logs:
            c = float(conf) if conf is not None else 0.0
            if c >= conf_thresh:
                scores[str(jersey)] += c
                n_high += 1
        if not scores or n_high < min_frames:
            out[tid_int] = None
        else:
            out[tid_int] = max(scores.items(), key=lambda x: x[1])[0]
    return out


def _parse_per_track(results):
    """results lines -> {tid: [(fid, x, y, w, h, line_idx)]} (line_idx for dedup)."""
    per_track = defaultdict(list)
    for idx, line in enumerate(results):
        parts = line.rstrip('\n').split(',')
        if len(parts) < 6:
            continue
        try:
            fid = int(parts[0])
            tid = int(parts[1])
            x, y, w, h = [float(p) for p in parts[2:6]]
        except ValueError:
            continue
        per_track[tid].append((fid, x, y, w, h, idx))
    return per_track


def merge_tracks_by_jersey(results, track_jersey_log):
    """主入口，详见模块 docstring。"""
    if os.environ.get('ID_MERGE_OFF', '0') == '1' or not results:
        return list(results), []

    conf_thresh = float(os.environ.get('ID_MERGE_CONF', '0.6'))
    min_frames = int(os.environ.get('ID_MERGE_MIN_FRAMES', '2'))
    gap_frames = int(os.environ.get('ID_MERGE_GAP', '30'))
    overlap_dist = float(os.environ.get('ID_MERGE_OVERLAP_DIST', '50'))

    track_jersey = _aggregate_track_jersey(track_jersey_log, conf_thresh, min_frames)
    per_track = _parse_per_track(results)

    # jersey -> sorted [(tid, track_length)], 长的优先做 kept
    jersey_tids = defaultdict(list)
    for tid, jersey in track_jersey.items():
        if jersey is not None and tid in per_track:
            jersey_tids[jersey].append((tid, len(per_track[tid])))

    id_remap = {}            # cand_tid -> kept_tid
    drop_line_idx = set()    # 重叠帧要去重的 line index
    events = []

    for jersey, tid_list in jersey_tids.items():
        if len(tid_list) < 2:
            continue
        tid_list.sort(key=lambda x: -x[1])
        kept_tid = tid_list[0][0]
        kept_frames = list(per_track[kept_tid])
        for cand_tid, _ in tid_list[1:]:
            if cand_tid in id_remap:
                continue
            cand_frames = per_track[cand_tid]
            kept_by_fid = {r[0]: r for r in kept_frames}
            cand_by_fid = {r[0]: r for r in cand_frames}
            overlap = set(kept_by_fid) & set(cand_by_fid)

            if overlap:
                dists = []
                for fid in overlap:
                    _, kx, ky, kw, kh, _ = kept_by_fid[fid]
                    _, cx, cy, cw, ch, _ = cand_by_fid[fid]
                    kcx, kcy = kx + kw / 2, ky + kh / 2
                    ccx, ccy = cx + cw / 2, cy + ch / 2
                    dists.append(((kcx - ccx) ** 2 + (kcy - ccy) ** 2) ** 0.5)
                mean_d = sum(dists) / len(dists)
                if mean_d > overlap_dist:
                    events.append((cand_tid, kept_tid, jersey,
                                   f'skip_overlap_dist_{mean_d:.0f}'))
                    continue
                # 同一物体被切成两段：合并并去重重叠帧（保留 kept 的）
                for fid in overlap:
                    drop_line_idx.add(cand_by_fid[fid][5])
                events.append((cand_tid, kept_tid, jersey,
                               f'merge_overlap_dist_{mean_d:.0f}'))
            else:
                kmin = min(r[0] for r in kept_frames)
                kmax = max(r[0] for r in kept_frames)
                cmin = min(r[0] for r in cand_frames)
                cmax = max(r[0] for r in cand_frames)
                if cmin > kmax:
                    gap = cmin - kmax
                elif cmax < kmin:
                    gap = kmin - cmax
                else:
                    gap = 0
                if gap > gap_frames:
                    events.append((cand_tid, kept_tid, jersey, f'skip_gap_{gap}'))
                    continue
                events.append((cand_tid, kept_tid, jersey, f'merge_gap_{gap}'))

            id_remap[cand_tid] = kept_tid
            kept_frames = kept_frames + [r for r in cand_frames
                                         if r[0] not in overlap]

    new_results = []
    for idx, line in enumerate(results):
        if idx in drop_line_idx:
            continue
        parts = line.rstrip('\n').split(',')
        try:
            tid = int(parts[1])
        except (ValueError, IndexError):
            new_results.append(line)
            continue
        if tid in id_remap:
            parts[1] = str(id_remap[tid])
        new_results.append(','.join(parts) + '\n')

    return new_results, events

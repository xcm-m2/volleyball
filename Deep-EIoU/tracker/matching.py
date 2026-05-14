import numpy as np
import scipy
import lap
from scipy.spatial.distance import cdist

from cython_bbox import bbox_overlaps as bbox_ious
from tracker import kalman_filter


def merge_matches(m1, m2, shape):
    O,P,Q = shape
    m1 = np.asarray(m1)
    m2 = np.asarray(m2)

    M1 = scipy.sparse.coo_matrix((np.ones(len(m1)), (m1[:, 0], m1[:, 1])), shape=(O, P))
    M2 = scipy.sparse.coo_matrix((np.ones(len(m2)), (m2[:, 0], m2[:, 1])), shape=(P, Q))

    mask = M1*M2
    match = mask.nonzero()
    match = list(zip(match[0], match[1]))
    unmatched_O = tuple(set(range(O)) - set([i for i, j in match]))
    unmatched_Q = tuple(set(range(Q)) - set([j for i, j in match]))

    return match, unmatched_O, unmatched_Q


def _indices_to_matches(cost_matrix, indices, thresh):
    matched_cost = cost_matrix[tuple(zip(*indices))]
    matched_mask = (matched_cost <= thresh)

    matches = indices[matched_mask]
    unmatched_a = tuple(set(range(cost_matrix.shape[0])) - set(matches[:, 0]))
    unmatched_b = tuple(set(range(cost_matrix.shape[1])) - set(matches[:, 1]))

    return matches, unmatched_a, unmatched_b


def linear_assignment(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matches, unmatched_a, unmatched_b = [], [], []
    cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    for ix, mx in enumerate(x):
        if mx >= 0:
            matches.append([ix, mx])
    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]
    matches = np.asarray(matches)
    return matches, unmatched_a, unmatched_b

# def number_penalty_matrix(tracks, detections, lambda_num=1.0):
#     """
#     构建号码惩罚矩阵 (M_tracks x N_detections)
#     - 号码一致: penalty = -0.3
#     - 号码冲突: penalty = +0.5  
#     - 任一未知: penalty = 0.0
#     """
#     cost = np.zeros((len(tracks), len(detections)), dtype=np.float32)
#     for i, track in enumerate(tracks):
#         t_num = getattr(track, 'jersey_number', None)
#         if t_num is None:
#             continue
#         for j, det in enumerate(detections):
#             d_num = getattr(det, 'jersey_number', None)
#             d_conf = getattr(det, 'conf', None)
#             if d_num is None or d_conf < 0.995:
#                 continue
#             if t_num == d_num:
#                 cost[i, j] = -0.3
#             else:
#                 cost[i, j] = 0.5
#     return cost * lambda_num

def number_penalty_matrix(tracks, detections, lambda_num=1.0, eiou_dists=None):
    """
    软代价号码惩罚矩阵 (M_tracks x N_detections)
    
    置信度软阈值: d_conf > 0.7 才纳入计算
    - 号码一致: reward = -(d_conf - 0.7) / 0.295 * 0.3   (最大 -0.3)
    - 号码冲突: penalty = +(d_conf - 0.7) / 0.295 * 0.5  (最大 +0.5)
    - 任一未知或 conf<=0.7: 0.0
    
    若传入 eiou_dists，当该 (track, det) 对 EIoU 很高 (cost<0.4, 即 IoU>0.6)
    时，说明空间匹配极稳定，将号码影响缩小 50%，避免干扰正确跟踪。
    """
    cost = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    import os as _os_match
    if _os_match.environ.get('JERSEY_MATCHING_OFF', '0') == '1':
        return cost
    SOFT_THRESH = 0.5
    MAX_CONF    = 0.995   # 归一化上限（达到最大 reward/penalty）
    MAX_REWARD  = 0.5
    MAX_PENALTY = 0.25
    scale = MAX_CONF - SOFT_THRESH  # 0.295
    import os
    valid_numbers_str = os.environ.get('VALID_NUMBERS', '1,"1"')
    valid_numbers = eval('{' + valid_numbers_str + '}')

    # v10: 统计每个球衣号在当前帧活跃 track 中出现次数
    # 同一号码出现在 2+ tracks（两队同号）时，该号码不可靠，跳过代价
    jersey_count = {}
    for t in tracks:
        num = getattr(t, 'jersey_number', None)
        if num is not None:
            jersey_count[num] = jersey_count.get(num, 0) + 1
    non_unique = {num for num, cnt in jersey_count.items() if cnt >= 2}

    for i, track in enumerate(tracks):
        t_num = getattr(track, 'jersey_number', None)
        if t_num is None:
            continue
        # v10: 当前 track 的号码在场上不唯一，跳过
        if t_num in non_unique:
            continue
        # v11: track 号码置信度太低（积累不足 ~3 次高质量读数），跳过
        t_conf_acc = getattr(track, 'number_conf', 0.0) or 0.0
        if t_conf_acc < 1.5:
            continue
        for j, det in enumerate(detections):
            d_num  = getattr(det, 'jersey_number', None)
            d_conf = getattr(det, 'conf', 0.0) or 0.0
            if d_num is None or d_conf <= SOFT_THRESH:
                continue
            if d_num not in valid_numbers:
                print(f"[valid_numbers]d_num not in valid_numbers: {d_num}")
                continue
            # 软置信度权重，clamp 到 [0, 1]
            w = min((d_conf - SOFT_THRESH) / scale, 1.0)

            # v6: spatial 好时跳过号码（baseline 已经足够准）
            if eiou_dists is not None and eiou_dists[i, j] < 0.3:
                continue

            if t_num == d_num:
                delta = -w * MAX_REWARD
            else:
                delta = w * MAX_PENALTY

            cost[i, j] = delta

    return cost * lambda_num

def ious(atlbrs, btlbrs):
    """
    Compute cost based on IoU
    :type atlbrs: list[tlbr] | np.ndarray
    :type atlbrs: list[tlbr] | np.ndarray

    :rtype ious np.ndarray
    """
    ious = np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float)
    if ious.size == 0:
        return ious

    ious = bbox_ious(
        np.ascontiguousarray(atlbrs, dtype=np.float),
        np.ascontiguousarray(btlbrs, dtype=np.float)
    )

    return ious

def expand(tlbr, e):
    
    t,l,b,r = tlbr
    w = r-l
    h = b-t
    expand_w = 2*w*e + w
    expand_h = 2*h*e + h

    new_tlbr = [t-expand_h//2,l-expand_w//2,b+expand_h//2,r+expand_w//2]

    return new_tlbr

def eious(atlbrs, btlbrs, e):
    """
    Compute cost based on EIoU
    :type atlbrs: list[tlbr] | np.ndarray
    :type atlbrs: list[tlbr] | np.ndarray

    :rtype ious np.ndarray
    """
    eious = np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float)
    if eious.size == 0:
        return eious

    atlbrs = np.array([expand(tlbr, e) for tlbr in atlbrs])
    btlbrs = np.array([expand(tlbr, e) for tlbr in btlbrs])

    eious = bbox_ious(
        np.ascontiguousarray(atlbrs, dtype=np.float),
        np.ascontiguousarray(btlbrs, dtype=np.float)
    )

    return eious


def tlbr_expand(tlbr, scale=1.2):
    w = tlbr[2] - tlbr[0]
    h = tlbr[3] - tlbr[1]

    half_scale = 0.5 * scale

    tlbr[0] -= half_scale * w
    tlbr[1] -= half_scale * h
    tlbr[2] += half_scale * w
    tlbr[3] += half_scale * h

    return tlbr


def iou_distance(atracks, btracks):
    """
    Compute cost based on IoU
    :type atracks: list[STrack]
    :type btracks: list[STrack]

    :rtype cost_matrix np.ndarray
    """

    if (len(atracks)>0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlbr for track in atracks]
        btlbrs = [track.tlbr for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious

    return cost_matrix

def kalman_eiou_distance(atracks, btracks, expand):
    """
    Compute cost based on IoU
    :type atracks: list[STrack]
    :type btracks: list[STrack]

    :rtype cost_matrix np.ndarray
    """

    if (len(atracks)>0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlbr for track in atracks]
        btlbrs = [track.tlbr for track in btracks]
    _ious = eious(atlbrs, btlbrs, expand)
    cost_matrix = 1 - _ious

    return cost_matrix

def eiou_distance(atracks, btracks, expand):
    """
    Compute cost based on IoU
    :type atracks: list[STrack]
    :type btracks: list[STrack]

    :rtype cost_matrix np.ndarray
    """

    if (len(atracks)>0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.last_tlbr for track in atracks]
        btlbrs = [track.last_tlbr for track in btracks]
    _ious = eious(atlbrs, btlbrs, expand)
    cost_matrix = 1 - _ious

    return cost_matrix

def v_iou_distance(atracks, btracks):
    """
    Compute cost based on IoU
    :type atracks: list[STrack]
    :type btracks: list[STrack]

    :rtype cost_matrix np.ndarray
    """

    if (len(atracks)>0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in atracks]
        btlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious

    return cost_matrix


def embedding_distance(tracks, detections, metric='cosine'):
    """
    :param tracks: list[STrack]
    :param detections: list[BaseTrack]
    :param metric:
    :return: cost_matrix np.ndarray
    """

    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float)
    if cost_matrix.size == 0:
        return cost_matrix
    det_features = np.asarray([track.curr_feat for track in detections], dtype=np.float)
    track_features = np.asarray([track.smooth_feat for track in tracks], dtype=np.float)
    cost_matrix = np.maximum(0.0, cdist(track_features, det_features, metric))  # / 2.0  # Nomalized features
    return cost_matrix


def gate_cost_matrix(kf, cost_matrix, tracks, detections, only_position=False):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]
    # measurements = np.asarray([det.to_xyah() for det in detections])
    measurements = np.asarray([det.to_xywh() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position)
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
    return cost_matrix


def fuse_motion(kf, cost_matrix, tracks, detections, only_position=False, lambda_=0.98):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]
    # measurements = np.asarray([det.to_xyah() for det in detections])
    measurements = np.asarray([det.to_xywh() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position, metric='maha')
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
        cost_matrix[row] = lambda_ * cost_matrix[row] + (1 - lambda_) * gating_distance
    return cost_matrix


def fuse_iou(cost_matrix, tracks, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    reid_sim = 1 - cost_matrix
    iou_dist = iou_distance(tracks, detections)
    iou_sim = 1 - iou_dist
    fuse_sim = reid_sim * (1 + iou_sim) / 2
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    #fuse_sim = fuse_sim * (1 + det_scores) / 2
    fuse_cost = 1 - fuse_sim
    return fuse_cost


def fuse_score(cost_matrix, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_sim = iou_sim * det_scores
    fuse_cost = 1 - fuse_sim
    return fuse_cost

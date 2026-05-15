import numpy as np
from collections import deque

from tracker import matching
from tracker.basetrack import BaseTrack, TrackState
from tracker.kalman_filter import KalmanFilter

from collections import defaultdict


def _write_match_log(frame_id, iteration, tracks, detections, u_track,
                     matches, ious_dists, num_dists, dists_final, save_root=None):
    """将每帧每条轨迹的号码绑定、EIoU、num_dist、final_dist 追加写入 txt 日志。
    列: frame,iter,track_id,track_jersey,det_jersey,eiou_dist,num_dist,final_dist
    未匹配的轨迹也会记录，dist 字段填 None。
    """
    import os

    log_dir = save_root or '/tmp/deep_eiou_debug'
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'match_number_log.csv')

    write_header = not os.path.exists(log_path)
    matched_tidx = {int(t): int(d) for t, d in matches} if len(matches) else {}

    lines = []
    if write_header:
        lines.append('frame,iter,track_id,track_jersey,det_jersey,eiou_dist,num_dist,final_dist')

    for t_idx, track in enumerate(tracks):
        t_jersey = getattr(track, 'jersey_number', None)
        d_idx = matched_tidx.get(t_idx)
        if d_idx is not None:
            det = detections[d_idx]
            d_jersey  = getattr(det, 'jersey_number', None)
            eiou_d    = float(ious_dists[t_idx, d_idx])
            num_d     = float(num_dists[t_idx, d_idx])
            final_d   = float(dists_final[t_idx, d_idx])
        else:
            d_jersey = final_d = eiou_d = num_d = None

        lines.append(
            f'{frame_id},{iteration},{track.track_id},'
            f'{t_jersey if t_jersey is not None else ""},'
            f'{d_jersey if d_jersey is not None else ""},'
            f'{eiou_d if eiou_d is not None else ""},'
            f'{num_d if num_d is not None else ""},'
            f'{final_d if final_d is not None else ""}'
        )

    with open(log_path, 'a') as f:
        f.write(chr(10).join(lines) + chr(10))


def _save_changed_matches(frame_img, frame_id, tracks, detections,
                          ious_dists, dists_final,
                          match_thresh, save_root=None):
    """保存因号码代价导致匹配发生变化的帧。
    对比纯 EIoU 匹配 vs 最终匹配（EIoU+emb+num）。
    橙框=上一帧位置, 蓝框=EIoU匹配, 绿框=Final匹配, 并显示各自 distance。
    """
    import cv2, os
    import numpy as _np
    from tracker import matching as _matching

    eiou_matches,  _, _ = _matching.linear_assignment(ious_dists.copy(),  thresh=match_thresh)
    final_matches, _, _ = _matching.linear_assignment(dists_final.copy(), thresh=match_thresh)

    eiou_t2d  = {int(t): int(d) for t, d in eiou_matches}  if len(eiou_matches)  else {}
    final_t2d = {int(t): int(d) for t, d in final_matches} if len(final_matches) else {}

    all_tidx = set(eiou_t2d) | set(final_t2d)
    changed = [
        (t, eiou_t2d.get(t), final_t2d.get(t))
        for t in all_tidx
        if eiou_t2d.get(t) != final_t2d.get(t)
    ]

    if not changed:
        return

    save_dir = os.path.join(save_root or '/tmp/deep_eiou_debug', 'match_changes')
    os.makedirs(save_dir, exist_ok=True)

    H, W = frame_img.shape[:2]

    def tlwh_to_xyxy(tlwh):
        x1, y1, w, h = tlwh
        return int(x1), int(y1), int(x1 + w), int(y1 + h)

    def put_label(img, text, x, y, color, scale=0.5, thick=2):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)

    ORANGE = (0, 140, 255)
    BLUE   = (255, 100, 0)
    GREEN  = (0, 200, 0)

    for t_idx, d_eiou, d_final in changed:
        vis = frame_img.copy()
        track  = tracks[t_idx]
        t_num  = getattr(track, 'jersey_number', None)
        t_label = f'T{track.track_id}#{t_num if t_num is not None else "?"}'

        # ── 橙框：上一帧位置 ──
        lx1, ly1, lx2, ly2 = tlwh_to_xyxy(track.last_tlwh)
        cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), ORANGE, 3)
        put_label(vis, t_label, lx1, max(ly1 - 8, 12), ORANGE, scale=0.55)

        # ── 蓝框：EIoU 匹配 ──
        if d_eiou is not None:
            det = detections[d_eiou]
            ex1, ey1, ex2, ey2 = map(int, det.tlbr)
            d_num_str = getattr(det, 'jersey_number', None) or '?'
            eiou_d    = float(ious_dists[t_idx, d_eiou])
            cv2.rectangle(vis, (ex1, ey1), (ex2, ey2), BLUE, 3)
            put_label(vis, f'EIoU#{d_num_str} d={eiou_d:.3f}',
                      ex1, min(ey2 + 18, H - 5), BLUE)
        else:
            put_label(vis, f'{t_label}: no EIoU match',
                      lx1, max(ly1 - 25, 12), BLUE)

        # ── 绿框：Final 匹配 ──
        if d_final is not None:
            det = detections[d_final]
            fx1, fy1, fx2, fy2 = map(int, det.tlbr)
            d_num_str  = getattr(det, 'jersey_number', None) or '?'
            final_d    = float(dists_final[t_idx, d_final])
            eiou_d_ref = float(ious_dists[t_idx, d_final])
            cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), GREEN, 3)
            put_label(vis, f'Final#{d_num_str} d={final_d:.3f}(eiou={eiou_d_ref:.3f})',
                      fx1, min(fy2 + 36, H - 5), GREEN)
        else:
            put_label(vis, f'{t_label}: unmatched after num',
                      lx1, max(ly1 - 40, 12), GREEN)

        save_path = os.path.join(save_dir, f'frame_{frame_id:04d}_T{track.track_id}.jpg')
        v = 0
        while os.path.exists(save_path):
            v += 1
            save_path = os.path.join(save_dir, f'frame_{frame_id:04d}_T{track.track_id}_v{v}.jpg')
        cv2.imwrite(save_path, vis)
        print(f'[match_change] frame {frame_id} T{track.track_id}: {save_path}')


JERSEY_VOTE_DECAY = 0.95

class STrack(BaseTrack):
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score, feat=None, feat_history=30):

        # wait activate
        self._tlwh = np.asarray(tlwh, dtype=np.float)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.last_tlwh = self._tlwh

        self.score = score
        self.tracklet_len = 0

        self.smooth_feat = None
        self.curr_feat = None
        if feat is not None:
            self.update_features(feat)
        self.features = deque([], maxlen=feat_history)
        self.features = []
        self.times = []
        self.alpha = 0.9

        # 号码机制
        # track 端：jersey_number 是当前估计号码，number_conf 是累积置信度，number_votes 是 {num: cum_conf}
        # detection 端：jersey_number + conf（matching.number_penalty_matrix 读 det.conf）
        self.jersey_number = None
        self.number_conf = 0.0
        self.number_votes = {}
        self.conf = 0.0

    def update_features(self, feat):
        feat /= np.linalg.norm(feat)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        self.smooth_feat /= np.linalg.norm(self.smooth_feat)

    def merge_jersey(self, num, conf):
        """置信度加权投票，更新当前 jersey_number。v8: 低质 OCR (conf<0.5) 不入池"""
        if num is None or conf is None or conf <= 0:
            return
        if float(conf) < 0.5:
            return
        for k in self.number_votes:
            self.number_votes[k] *= JERSEY_VOTE_DECAY
        self.number_votes[num] = self.number_votes.get(num, 0.0) + float(conf)
        best_num, best_conf = max(self.number_votes.items(), key=lambda kv: kv[1])
        self.jersey_number = best_num
        self.number_conf = best_conf

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[6] = 0
            mean_state[7] = 0

        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][6] = 0
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(multi_mean, multi_covariance)
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    @staticmethod
    def multi_gmc(stracks, H=np.eye(2, 3)):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])

            R = H[:2, :2]
            R8x8 = np.kron(np.eye(4, dtype=float), R)
            t = H[:2, 2]

            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                mean = R8x8.dot(mean)
                mean[:2] += t
                cov = R8x8.dot(cov).dot(R8x8.transpose())

                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xywh(self._tlwh))

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

        # 把首帧 OCR 结果计入投票
        self.merge_jersey(self.jersey_number, getattr(self, 'jersey_conf', None) or self.conf)

    def re_activate(self, new_track, frame_id, new_id=False):

        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, self.tlwh_to_xywh(new_track.tlwh))

        self.last_tlwh = new_track.tlwh

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
            self.features.append(new_track.curr_feat)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

        self.merge_jersey(getattr(new_track, 'jersey_number', None),
                          getattr(new_track, 'jersey_conf', None) or getattr(new_track, 'conf', 0.0))

    def update(self, new_track, frame_id):
        """
        Update a matched track
        :type new_track: STrack
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh

        self.last_tlwh = new_tlwh

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
            self.features.append(new_track.curr_feat)
            self.times.append(frame_id)

        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score

        self.merge_jersey(getattr(new_track, 'jersey_number', None),
                          getattr(new_track, 'jersey_conf', None) or getattr(new_track, 'conf', 0.0))

    @property
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
                width, height)`.
        """
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def last_tlbr(self):
        ret = self.last_tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def xywh(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2.0
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @staticmethod
    def tlwh_to_xywh(tlwh):
        """Convert bounding box to format `(center x, center y, width,
        height)`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        return ret

    def to_xywh(self):
        return self.tlwh_to_xywh(self.tlwh)

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)


class Deep_EIoU(object):
    def __init__(self, args, frame_rate=30):

        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        BaseTrack.clear_count()

        self.frame_id = 0
        self.args = args

        self.track_high_thresh = args.track_high_thresh
        self.track_low_thresh = args.track_low_thresh
        self.new_track_thresh = args.new_track_thresh

        self.buffer_size = int(frame_rate / 30.0 * args.track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()

        # ReID module
        self.proximity_thresh = args.proximity_thresh
        self.appearance_thresh = args.appearance_thresh

    def update(self, output_results, embedding, frame_img=None):

        '''
        output_results : [x1,y1,x2,y2,score] type:ndarray
        embdding : [emb1,emb2,...] dim:512
        frame_img : 当前帧 BGR 图像，用于号码识别（可选）
        '''

        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(output_results):
            if output_results.shape[1] == 5:
                scores = output_results[:,4]
                bboxes = output_results[:, :4]  # x1y1x2y2
            elif output_results.shape[1] == 7:
                scores = output_results[:, 4] * output_results[:, 5]
                bboxes = output_results[:, :4]  # x1y1x2y2
            else:
                raise ValueError('Wrong detection size {}'.format(output_results.shape[1]))


            # Remove bad detections
            lowest_inds = scores > self.track_low_thresh
            bboxes = bboxes[lowest_inds]
            scores = scores[lowest_inds]
            if self.args.with_reid:
                embedding = embedding[lowest_inds]

            # === Court-aware noise filter (Phase 1) ===
            # 过滤非球员检测（教练/裁判/观众/线判），降低 ID 分裂和误关联。
            # 启用：COURT_FILTER_ON=1；阈值默认从 99 视频 GT bbox y∈[396,870] 反推。
            import os as _os_cf
            if _os_cf.environ.get('COURT_FILTER_ON', '0') == '1' and len(bboxes) > 0:
                import numpy as _np_cf
                _ymin = float(_os_cf.environ.get('COURT_Y_MIN', '350'))
                _ymax = float(_os_cf.environ.get('COURT_Y_MAX', '950'))
                _hmin = float(_os_cf.environ.get('COURT_H_MIN', '50'))
                _hmax = float(_os_cf.environ.get('COURT_H_MAX', '350'))
                _armin = float(_os_cf.environ.get('COURT_AR_MIN', '0.2'))
                _armax = float(_os_cf.environ.get('COURT_AR_MAX', '1.2'))
                _bb = _np_cf.asarray(bboxes)
                _cy = (_bb[:, 1] + _bb[:, 3]) * 0.5
                _h = _bb[:, 3] - _bb[:, 1]
                _w = _bb[:, 2] - _bb[:, 0]
                _ar = _w / _np_cf.maximum(_h, 1.0)
                _court_mask = ((_cy >= _ymin) & (_cy <= _ymax) &
                               (_h >= _hmin) & (_h <= _hmax) &
                               (_ar >= _armin) & (_ar <= _armax))
                bboxes = bboxes[_court_mask]
                scores = scores[_court_mask]
                if self.args.with_reid:
                    embedding = embedding[_court_mask]

            # Find high threshold detections
            remain_inds = scores > self.args.track_high_thresh
            dets = bboxes[remain_inds]
            scores_keep = scores[remain_inds]

            if self.args.with_reid:
                features_keep = embedding[remain_inds]

        else:
            bboxes = []
            scores = []
            dets = []
            scores_keep = []
            features_keep = []

        if len(dets) > 0:
            '''Detections'''
            if self.args.with_reid:
                detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s, f) for
                              (tlbr, s, f) in zip(dets, scores_keep, features_keep)]
            else:
                detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for
                              (tlbr, s) in zip(dets, scores_keep)]
        else:
            detections = []

        # === 号码识别：仅对高分检测 ===
        if frame_img is not None and len(detections) > 0:
            from tracker.number_pipeline import recognize_number_v2, save_intermediate
            save_root = getattr(self, 'save_root', None)
            for det_idx, det in enumerate(detections):
                try:
                    res = recognize_number_v2(frame_img, det.tlwh, self.frame_id,
                                              save_root=save_root)
                except Exception as e:
                    print(f"[Number OCR] frame {self.frame_id} err: {e}")
                    continue
                if res is None:
                    continue
                text, conf, intermediate = res
                if text is not None and conf is not None:
                    det.jersey_number = text
                    import os as _os_oc
                    if _os_oc.environ.get('JERSEY_MATCHING_OFF', '0') == '1':
                        det.jersey_conf = float(conf)
                    else:
                        det.conf = float(conf)
                # 如需保存中间可视化，取消下面注释（track_id 此时还没有，用 'det' 占位）
                if save_root is not None and intermediate is not None:
                    save_intermediate(intermediate, 'det', self.frame_id, save_root, det_idx=det_idx)

        # === Fix A: VALID_NUMBERS 校验 ===
        import os as _os_vn
        _match_off_a = _os_vn.environ.get('JERSEY_MATCHING_OFF', '0') == '1'
        _valid_str = _os_vn.environ.get('VALID_NUMBERS', '')
        if _valid_str:
            try:
                _valid_set = eval('{' + _valid_str + '}')
            except Exception:
                _valid_set = set()
            for _d in detections:
                _dn = getattr(_d, 'jersey_number', None)
                if _dn is not None and _dn not in _valid_set:
                    _d.jersey_number = None
                    if not _match_off_a:
                        _d.conf = 0.0

        # 同帧重复号码清除
        _det_nums = [getattr(d, "jersey_number", None) for d in detections]
        _dup_nums = {n for n in _det_nums if n is not None and _det_nums.count(n) > 1}
        if _dup_nums:
            for _d in detections:
                if getattr(_d, "jersey_number", None) in _dup_nums:
                    _d.jersey_number = None
                    if not _match_off_a:
                        _d.conf = 0.0

        ''' Add newly detected tracklets to tracked_stracks'''
        unconfirmed = []
        tracked_stracks = []  # type: list[STrack]
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        ''' Step 2: First association, with high score detection boxes'''
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)

        # === Fix B: Track-level 号码重复 - 保留 number_conf 最高 ===
        _suppressed_jn = []
        _by_num = {}
        for _t in strack_pool:
            _jn = getattr(_t, "jersey_number", None)
            if _jn is None: continue
            _by_num.setdefault(_jn, []).append(_t)
        for _jn, _ts in _by_num.items():
            if len(_ts) > 1:
                _ts.sort(key=lambda t: getattr(t, "number_conf", 0.0), reverse=True)
                for _t in _ts[1:]:
                    _suppressed_jn.append((_t, _t.jersey_number))
                    _t.jersey_number = None

        # Associate with high score detection boxes
        num_iteration = 2
        init_expand_scale = 0.6
        expand_scale_step = 0.1

        for iteration in range(num_iteration):

            cur_expand_scale = init_expand_scale + expand_scale_step*iteration

            ious_dists = matching.eiou_distance(strack_pool, detections, cur_expand_scale)
            ious_dists_mask = (ious_dists > self.proximity_thresh)

            if self.args.with_reid:
                emb_dists = matching.embedding_distance(strack_pool, detections) / 2.0
                emb_dists[emb_dists > self.appearance_thresh] = 1.0
                emb_dists[ious_dists_mask] = 1.0
                dists = np.minimum(ious_dists, emb_dists)
            else:
                dists = ious_dists

            # === 号码代价加成（仅 Step 2 高分关联）===
            num_dists = matching.number_penalty_matrix(strack_pool, detections,
                                                      lambda_num=1.0,
                                                      eiou_dists=ious_dists)
            dists = dists + num_dists

            # 当号码代价矩阵非零时，对比 EIoU-only vs Final 匹配差异并保存变化帧
            if frame_img is not None and np.any(num_dists != 0) and len(strack_pool) and len(detections):
                _save_changed_matches(
                    frame_img, self.frame_id,
                    strack_pool, detections,
                    ious_dists,
                    dists,
                    match_thresh=self.args.match_thresh,
                    save_root=getattr(self, 'save_root', None)
                )

            matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.match_thresh)

            # 写入每帧轨迹匹配日志
            if len(strack_pool) and getattr(self, 'save_root', None):
                _write_match_log(
                    self.frame_id, iteration,
                    strack_pool, detections, u_track,
                    matches, ious_dists, num_dists, dists,
                    save_root=self.save_root
                )

            for itracked, idet in matches:
                track = strack_pool[itracked]
                det = detections[idet]
                if track.state == TrackState.Tracked:
                    track.update(detections[idet], self.frame_id)
                    activated_starcks.append(track)
                else:
                    track.re_activate(det, self.frame_id, new_id=False)
                    refind_stracks.append(track)

            strack_pool = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
            detections = [detections[i] for i in u_detection]

                # Fix B 恢复
        for _t, _orig in _suppressed_jn:
            _t.jersey_number = _orig

        ''' Step 3: Second association, with low score detection boxes'''
        if len(scores):
            inds_high = scores < self.args.track_high_thresh
            inds_low = scores > self.args.track_low_thresh
            inds_second = np.logical_and(inds_low, inds_high)
            dets_second = bboxes[inds_second]
            scores_second = scores[inds_second]
            if self.args.with_reid:
                features_second = embedding[inds_second]
        else:
            dets_second = []
            scores_second = []
            features_second = []

        # association the untrack to the low score detections
        if len(dets_second) > 0:
            '''Detections'''
            if self.args.with_reid:
                detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr), s, f) for
                                    (tlbr, s, f) in zip(dets_second, scores_second, features_second)]
            else:
                detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for
                                    (tlbr, s) in zip(dets_second, scores_second)]
        else:
            detections_second = []

        r_tracked_stracks = strack_pool
        dists = matching.eiou_distance(r_tracked_stracks, detections_second, expand=0.5)
        matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        '''Deal with unconfirmed tracks, usually tracks with only one beginning frame'''
        ious_dists = matching.eiou_distance(unconfirmed, detections, 0.5)
        ious_dists_mask = (ious_dists > self.proximity_thresh)

        if self.args.with_reid:
            emb_dists = matching.embedding_distance(unconfirmed, detections) / 2.0
            raw_emb_dists = emb_dists.copy()
            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        else:
            dists = ious_dists

        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        """ Step 4: Init new stracks"""
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.new_track_thresh:
                continue

            track.activate(self.kalman_filter, self.frame_id)
            activated_starcks.append(track)

        """ Step 5: Update state"""
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        """ Merge """
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        output_stracks = [track for track in self.tracked_stracks]

        return output_stracks


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb

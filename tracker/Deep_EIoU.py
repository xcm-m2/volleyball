import numpy as np
from collections import deque

from tracker import matching
from tracker.basetrack import BaseTrack, TrackState
from tracker.kalman_filter import KalmanFilter

from collections import defaultdict
from tracker.number_pipeline import recognize_number, recognize_number_v2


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
        self.number_recognition_count = 0
        self.number_conf = 0.0  # 新增：记录号码置信度

        # ====== 新增: 号码管理 ======
        self.number = None              # 确认后的号码 (str)
        self.number_confirmed = False   # 号码是否已确认
        self.number_votes = {}          # {号码text: [(conf, frame_id), ...]}
        self.number_confirm_threshold = 0.995  # 置信度阈值
        self.number_confirm_count = 2   # 需要至少2次相同结果才确认
        # ============================
        self.smooth_feat = None
        self.curr_feat = None
        if feat is not None:
            self.update_features(feat)
        self.features = deque([], maxlen=feat_history)
        self.features = []
        self.times = []
        self.alpha = 0.9

    def update_features(self, feat):
        feat /= np.linalg.norm(feat)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * \
                self.smooth_feat + (1 - self.alpha) * feat
        self.smooth_feat /= np.linalg.norm(self.smooth_feat)

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[6] = 0
            mean_state[7] = 0

        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance)

    def update_number(self, text, conf, frame_id):
        """
        号码投票机制:
        - 收集每次识别结果
        - 如果同一号码出现 >=2 次且置信度都 > 0.995，确认绑定
        """
        if text is None or conf is None:
            return

        if text not in self.number_votes:
            self.number_votes[text] = []
        self.number_votes[text].append((conf, frame_id))

        # 检查是否可以确认
        if not self.number_confirmed:
            for num, votes in self.number_votes.items():
                high_conf_votes = [v for v in votes if v[0]
                                   >= self.number_confirm_threshold]
                if len(high_conf_votes) >= self.number_confirm_count:
                    self.number = num
                    self.number_confirmed = True
                    print(f"[CONFIRMED] Track {self.track_id}: number={num} "
                          f"(votes={len(high_conf_votes)}, "
                          f"avg_conf={sum(v[0] for v in high_conf_votes)/len(high_conf_votes):.4f})")
                    break

    def try_recognize_and_vote(self, frame_img, frame_id, save_root=None):
        """在 activate/update/re_activate 中调用

        Args:
            save_root: 保存根目录，传递给 recognize_number_v2
        """
        if self.number_confirmed:
            return  # 已确认则不再识别

        # 控制识别频率 (每20帧一次，最多10次)
        # if frame_id % 20 != 0 or self.number_recognition_count >= 10:
        #     return

        result = recognize_number_v2(
            frame_img, self._tlwh, self.track_id, frame_id, save_root=save_root)
        self.number_recognition_count += 1

        if result is not None and len(result) >= 2:
            text, conf = result[0], result[1]
            if text is not None and conf is not None:
                self.update_number(text, conf, frame_id)
                # 更新 number_conf 用于显示
                self.number_conf = conf

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][6] = 0
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(
                multi_mean, multi_covariance)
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

    def activate(self, kalman_filter, frame_id, frame_img, save_root=None):
        """Start a new tracklet"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(
            self.tlwh_to_xywh(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.number_recognition_count = 0
        # 新版号码识别
        self.try_recognize_and_vote(frame_img, frame_id, save_root)

    def re_activate(self, new_track, frame_id, frame_img, save_root=None, new_id=False):
        # ... existing kalman update, feature update ...
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xywh(new_track.tlwh))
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
        # 新版号码识别
        self.try_recognize_and_vote(frame_img, frame_id, save_root=save_root)

    def update(self, new_track, frame_id, frame_img, save_root=None):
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
        # 新版号码识别
        self.try_recognize_and_vote(frame_img, frame_id, save_root=save_root)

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

        # ====== 新增: 全局号码注册表 ======
        self.number_registry = {}  # {number_str: track_id}
        self.save_root = None  # 在外部设置

    def update(self, output_results, embedding, frame_img):
        '''
        output_results : [x1,y1,x2,y2,score] type:ndarray
        embdding : [emb1,emb2,...] dim:512
        '''

        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(output_results):
            if output_results.shape[1] == 5:
                scores = output_results[:, 4]
                bboxes = output_results[:, :4]  # x1y1x2y2
            elif output_results.shape[1] == 7:
                scores = output_results[:, 4] * output_results[:, 5]
                bboxes = output_results[:, :4]  # x1y1x2y2
            else:
                raise ValueError('Wrong detection size {}'.format(
                    output_results.shape[1]))

            # Remove bad detections
            lowest_inds = scores > self.track_low_thresh
            bboxes = bboxes[lowest_inds]
            scores = scores[lowest_inds]

            # Find high threshold detections
            remain_inds = scores > self.args.track_high_thresh
            dets = bboxes[remain_inds]
            scores_keep = scores[remain_inds]

            if self.args.with_reid:
                embedding = embedding[lowest_inds]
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

        # Associate with high score detection boxes
        num_iteration = 2
        init_expand_scale = 0.7
        expand_scale_step = 0.1

        # 在 Deep_EIoU.update() 的 Step 2 匹配中，加入号码约束
        for iteration in range(num_iteration):
            cur_expand_scale = init_expand_scale + expand_scale_step * iteration
            ious_dists = matching.eiou_distance(
                strack_pool, detections, cur_expand_scale)
            ious_dists_mask = (ious_dists > self.proximity_thresh)

            if self.args.with_reid:
                emb_dists = matching.embedding_distance(
                    strack_pool, detections) / 2.0
                emb_dists[emb_dists > self.appearance_thresh] = 1.0
                emb_dists[ious_dists_mask] = 1.0
                dists = np.minimum(ious_dists, emb_dists)
            else:
                dists = ious_dists

            # ====== 新增: 号码约束 ======
            # 如果 track 已确认号码，禁止匹配到不同号码的 detection
            for i, track in enumerate(strack_pool):
                if track.number_confirmed and track.number is not None:
                    for j, det in enumerate(detections):
                        # 对 detection 做快速号码识别（可选，或者匹配后再校验）
                        # 这里主要防止已确认号码的 track 被错误匹配
                        pass  # 号码约束在匹配后校验更高效
            # =============================

            matches, u_track, u_detection = matching.linear_assignment(
                dists, thresh=self.args.match_thresh)

            # ====== 新增: 匹配后号码纠正 ======
            valid_matches = []
            rejected_track_indices = []
            rejected_det_indices = []

            for itracked, idet in matches:
                track = strack_pool[itracked]
                det = detections[idet]

                # 如果 track 已确认号码，校验匹配是否合理
                if track.number_confirmed and track.number is not None:
                    # 对新匹配的检测做一次快速号码识别
                    # (可选: 只在 re_activate 即从 lost 恢复时做校验)
                    if track.state != TrackState.Tracked:
                        # 从 lost 状态恢复 → 需要校验号码
                        det_result = recognize_number_v2(
                            frame_img, det.tlwh, track.track_id, self.frame_id)
                        if det_result is not None:
                            det_text, det_conf, _ = det_result
                            if det_text is not None and det_conf is not None and det_text != track.number and det_conf > 0.9:
                                # 号码不匹配，拒绝这个匹配
                                print(f"[REJECT] Track {track.track_id}(#{track.number}) "
                                      f"rejected det with #{det_text}")
                                rejected_track_indices.append(itracked)
                                rejected_det_indices.append(idet)
                                continue

                valid_matches.append((itracked, idet))

            # 处理有效匹配
            for itracked, idet in valid_matches:
                track = strack_pool[itracked]
                det = detections[idet]
                if track.state == TrackState.Tracked:
                    track.update(det, self.frame_id, frame_img,
                                 save_root=self.save_root)
                    activated_starcks.append(track)
                else:
                    track.re_activate(
                        det, self.frame_id, frame_img, save_root=self.save_root, new_id=False)
                    refind_stracks.append(track)

            # 被拒绝的 track 和 det 放回未匹配池
            u_track = list(u_track) + rejected_track_indices
            u_detection = list(u_detection) + rejected_det_indices
            # ================================

            strack_pool = [strack_pool[i]
                           for i in u_track if strack_pool[i].state == TrackState.Tracked]
            detections = [detections[i] for i in u_detection]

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
        dists = matching.eiou_distance(
            r_tracked_stracks, detections_second, expand=0.5)
        matches, u_track, u_detection_second = matching.linear_assignment(
            dists, thresh=0.5)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id, frame_img,
                             save_root=self.save_root)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, frame_img,
                                  save_root=self.save_root, new_id=False)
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
            emb_dists = matching.embedding_distance(
                unconfirmed, detections) / 2.0
            raw_emb_dists = emb_dists.copy()
            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        else:
            dists = ious_dists

        matches, u_unconfirmed, u_detection = matching.linear_assignment(
            dists, thresh=0.7)
        for itracked, idet in matches:
            unconfirmed[itracked].update(
                detections[idet], self.frame_id, frame_img, save_root=self.save_root)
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

            track.activate(self.kalman_filter, self.frame_id,
                           frame_img, save_root=self.save_root)
            activated_starcks.append(track)

        """ Step 5: Update state"""
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        """ Merge """
        self.tracked_stracks = [
            t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(
            self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(
            self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(
            self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(
            self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks)
        output_stracks = [track for track in self.tracked_stracks]

        # 在 update() 的 Merge 步骤之后
        # ====== 同步号码注册表 ======
        self.number_registry = {}
        for track in self.tracked_stracks:
            if track.number_confirmed and track.number is not None:
                if track.number in self.number_registry:
                    # 冲突! 两个 track 绑定了同一号码 → 保留更长的那个
                    existing_tid = self.number_registry[track.number]
                    existing_track = next(
                        (t for t in self.tracked_stracks if t.track_id == existing_tid), None)
                    if existing_track:
                        if track.tracklet_len > existing_track.tracklet_len:
                            self.number_registry[track.number] = track.track_id
                            existing_track.number_confirmed = False  # 取消较短 track 的确认
                        else:
                            track.number_confirmed = False
                else:
                    self.number_registry[track.number] = track.track_id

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

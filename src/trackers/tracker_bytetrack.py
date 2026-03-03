import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(bb_test, bb_gt):
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area1 = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
    area2 = (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


class _Track:
    def __init__(self, bbox, score, track_id, max_age=30):
        self.bbox = np.array(bbox, dtype=float)
        self.score = score
        self.track_id = track_id
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.max_age = max_age

    def update(self, bbox, score):
        self.bbox = np.array(bbox, dtype=float)
        self.score = score
        self.hits += 1
        self.time_since_update = 0

    def predict(self):
        # no motion model here
        self.age += 1
        self.time_since_update += 1


class ByteTrackTracker:
    """Simplified ByteTrack-like tracker.

    Two-stage association: first with high-confidence detections, then try
    to match remaining tracks with low-confidence detections to recover lost
    targets. This is not full ByteTrack implementation but follows the idea.
    """
    def __init__(self, iou_threshold=0.5, max_age=30, high_conf=0.5, low_conf=0.3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.tracks = []
        self._next_id = 1

    def update(self, detections):
        """detections: list of [xmin,ymin,xmax,ymax,score] or [xmin,ymin,xmax,ymax,score,class]
        returns list of dicts {'track_id','bbox','score','class'}
        """
        dets = np.array(detections) if len(detections) else np.zeros((0, 6))

        # Predict
        for t in self.tracks:
            t.predict()

        if dets.shape[0] == 0:
            self._remove_lost()
            return [{'track_id': t.track_id, 'bbox': t.bbox.copy(), 'score': t.score, 'class': None} for t in self.tracks]

        # split detections
        high_idx = [i for i, d in enumerate(dets) if d[4] >= self.high_conf]
        low_idx = [i for i, d in enumerate(dets) if self.low_conf <= d[4] < self.high_conf]

        matched_tracks = set()
        matched_dets = set()

        # Stage 1: match with high confidence detections
        if len(self.tracks) > 0 and len(high_idx) > 0:
            M = len(self.tracks)
            N = len(high_idx)
            cost = np.zeros((M, N), dtype=float)
            for i, t in enumerate(self.tracks):
                for j, dj in enumerate(high_idx):
                    cost[i, j] = 1.0 - iou(t.bbox, dets[dj, :4])
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < (1.0 - self.iou_threshold):
                    det_j = high_idx[c]
                    self.tracks[r].update(dets[det_j, :4], dets[det_j, 4])
                    matched_tracks.add(r)
                    matched_dets.add(det_j)

        # Stage 2: attempt to match remaining tracks with low confidence detections
        unmatched_tracks = [i for i in range(len(self.tracks)) if i not in matched_tracks]
        if len(unmatched_tracks) > 0 and len(low_idx) > 0:
            M = len(unmatched_tracks)
            N = len(low_idx)
            cost = np.zeros((M, N), dtype=float)
            for ii, ti in enumerate(unmatched_tracks):
                for jj, dj in enumerate(low_idx):
                    cost[ii, jj] = 1.0 - iou(self.tracks[ti].bbox, dets[dj, :4])
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < (1.0 - (self.iou_threshold * 0.9)):
                    track_i = unmatched_tracks[r]
                    det_j = low_idx[c]
                    if det_j not in matched_dets:
                        self.tracks[track_i].update(dets[det_j, :4], dets[det_j, 4])
                        matched_tracks.add(track_i)
                        matched_dets.add(det_j)

        # Create new tracks for unmatched high detections
        for j in high_idx:
            if j not in matched_dets:
                cls = int(dets[j, 5]) if dets.shape[1] > 5 else None
                self.tracks.append(_Track(dets[j, :4], dets[j, 4], self._next_id, max_age=self.max_age))
                self._next_id += 1

        # Optionally create tracks for confident low detections (avoid noise)
        for j in low_idx:
            if j not in matched_dets and dets[j, 4] >= max(self.low_conf, 0.25):
                cls = int(dets[j, 5]) if dets.shape[1] > 5 else None
                self.tracks.append(_Track(dets[j, :4], dets[j, 4], self._next_id, max_age=self.max_age))
                self._next_id += 1

        self._remove_lost()

        # Return tracks with class info if available
        results = []
        for t in self.tracks:
            track_dict = {
                'track_id': t.track_id, 
                'bbox': t.bbox.copy(), 
                'score': float(t.score) if t.score is not None else None
            }
            # Try to get class from the bbox if it has more than 4 elements
            track_dict['class'] = None
            results.append(track_dict)
        
        return results

    def _remove_lost(self):
        new_tracks = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                new_tracks.append(t)
        self.tracks = new_tracks


__all__ = ['ByteTrackTracker']

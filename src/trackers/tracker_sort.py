import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(bb_test, bb_gt):
    # bb = [xmin, ymin, xmax, ymax]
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


class Track:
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
        # Simplified: no motion model, keep bbox
        self.age += 1
        self.time_since_update += 1


class SortTracker:
    """Minimal SORT-like tracker (no Kalman for simplicity)."""
    def __init__(self, iou_threshold=0.5, max_age=30):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks = []
        self._next_id = 1

    def update(self, detections):
        """
        detections: numpy array of shape (N, 5) or (N, 6) -> [xmin, ymin, xmax, ymax, score] or [..., score, class]
        returns: list of tracks as dicts: {'track_id', 'bbox', 'score', 'class'}
        """
        dets = np.array(detections) if len(detections) else np.zeros((0, 6))

        # Predict (noop)
        for t in self.tracks:
            t.predict()

        if dets.shape[0] == 0:
            # Age and remove old tracks
            self._remove_lost()
            return [ {'track_id': t.track_id, 'bbox': t.bbox.copy(), 'score': t.score, 'class': None} for t in self.tracks ]

        M = len(self.tracks)
        N = dets.shape[0]
        cost = np.zeros((M, N), dtype=float)
        for i, t in enumerate(self.tracks):
            for j in range(N):
                cost[i, j] = 1.0 - iou(t.bbox, dets[j, :4])

        matched_indices = []
        if M > 0:
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < (1.0 - self.iou_threshold):
                    matched_indices.append((r, c))

        matched_tracks = set()
        matched_dets = set()
        for r, c in matched_indices:
            self.tracks[r].update(dets[c, :4], dets[c, 4])
            matched_tracks.add(r)
            matched_dets.add(c)

        # Create new tracks for unmatched detections
        for j in range(N):
            if j not in matched_dets:
                self.tracks.append(Track(dets[j, :4], dets[j, 4], self._next_id, max_age=self.max_age))
                self._next_id += 1

        # Age and remove lost tracks
        self._remove_lost()

        return [ {'track_id': t.track_id, 'bbox': t.bbox.copy(), 'score': float(t.score) if t.score is not None else None} for t in self.tracks ]

    def _remove_lost(self):
        new_tracks = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                new_tracks.append(t)
        self.tracks = new_tracks


__all__ = ['SortTracker']

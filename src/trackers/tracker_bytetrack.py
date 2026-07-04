import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """IoU vectorizado entre dos conjuntos de bboxes (MxN), sin loops de Python.
    Antes se calculaba con un doble for-loop llamando a iou() elemento a elemento,
    lo cual escala mal (M*N llamadas Python) cuando hay muchos tracks/detecciones."""
    b1 = np.expand_dims(bboxes1, 1)
    b2 = np.expand_dims(bboxes2, 0)

    xx1 = np.maximum(b1[..., 0], b2[..., 0])
    yy1 = np.maximum(b1[..., 1], b2[..., 1])
    xx2 = np.minimum(b1[..., 2], b2[..., 2])
    yy2 = np.minimum(b1[..., 3], b2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h

    area1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    area2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    union = area1 + area2 - inter

    with np.errstate(divide='ignore', invalid='ignore'):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


class _Track:
    def __init__(self, bbox, score, track_id, cls=None, max_age=30):
        self.bbox = np.array(bbox, dtype=float)
        self.score = score
        self.track_id = track_id
        self.cls = cls
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.max_age = max_age

    def update(self, bbox, score, cls=None):
        self.bbox = np.array(bbox, dtype=float)
        self.score = score
        # Conservar la última clase conocida si esta detección no trae clase
        if cls is not None:
            self.cls = cls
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
        has_class = dets.shape[1] > 5

        # Predict
        for t in self.tracks:
            t.predict()

        if dets.shape[0] == 0:
            self._remove_lost()
            return [{'track_id': t.track_id, 'bbox': t.bbox.copy(), 'score': t.score, 'class': t.cls}
                    for t in self.tracks]

        # split detections
        high_idx = [i for i, d in enumerate(dets) if d[4] >= self.high_conf]
        low_idx = [i for i, d in enumerate(dets) if self.low_conf <= d[4] < self.high_conf]

        matched_tracks = set()
        matched_dets = set()

        # Stage 1: match with high confidence detections (IoU vectorizado)
        if len(self.tracks) > 0 and len(high_idx) > 0:
            track_boxes = np.array([t.bbox for t in self.tracks])
            det_boxes = dets[high_idx, :4]
            cost = 1.0 - iou_batch(track_boxes, det_boxes)
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < (1.0 - self.iou_threshold):
                    det_j = high_idx[c]
                    cls = int(dets[det_j, 5]) if has_class else None
                    self.tracks[r].update(dets[det_j, :4], dets[det_j, 4], cls)
                    matched_tracks.add(r)
                    matched_dets.add(det_j)

        # Stage 2: attempt to match remaining tracks with low confidence detections
        unmatched_tracks = [i for i in range(len(self.tracks)) if i not in matched_tracks]
        if len(unmatched_tracks) > 0 and len(low_idx) > 0:
            track_boxes = np.array([self.tracks[ti].bbox for ti in unmatched_tracks])
            det_boxes = dets[low_idx, :4]
            cost = 1.0 - iou_batch(track_boxes, det_boxes)
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < (1.0 - (self.iou_threshold * 0.9)):
                    track_i = unmatched_tracks[r]
                    det_j = low_idx[c]
                    if det_j not in matched_dets:
                        cls = int(dets[det_j, 5]) if has_class else None
                        self.tracks[track_i].update(dets[det_j, :4], dets[det_j, 4], cls)
                        matched_tracks.add(track_i)
                        matched_dets.add(det_j)

        # Create new tracks for unmatched high detections
        for j in high_idx:
            if j not in matched_dets:
                cls = int(dets[j, 5]) if has_class else None
                self.tracks.append(_Track(dets[j, :4], dets[j, 4], self._next_id, cls=cls, max_age=self.max_age))
                self._next_id += 1

        # Optionally create tracks for confident low detections (avoid noise)
        for j in low_idx:
            if j not in matched_dets and dets[j, 4] >= max(self.low_conf, 0.25):
                cls = int(dets[j, 5]) if has_class else None
                self.tracks.append(_Track(dets[j, :4], dets[j, 4], self._next_id, cls=cls, max_age=self.max_age))
                self._next_id += 1

        self._remove_lost()

        # Return tracks with class info if available
        results = []
        for t in self.tracks:
            results.append({
                'track_id': t.track_id,
                'bbox': t.bbox.copy(),
                'score': float(t.score) if t.score is not None else None,
                'class': t.cls,
            })

        return results

    def _remove_lost(self):
        new_tracks = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                new_tracks.append(t)
        self.tracks = new_tracks


__all__ = ['ByteTrackTracker']

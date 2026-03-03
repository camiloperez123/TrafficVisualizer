try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DS_AVAILABLE = True
except Exception:
    DS_AVAILABLE = False

import numpy as np


class DeepSortWrapper:
    """Wrap deep_sort_realtime.DeepSort to provide the same minimal interface
    used by this project: update(detections) where detections is a list of
    [xmin,ymin,xmax,ymax,score]. Returns list of dicts {'track_id','bbox','score'}.
    """
    def __init__(self, max_age=30, embedder='mobilenet'):
        if not DS_AVAILABLE:
            raise RuntimeError('deep_sort_realtime not available')
        # create DeepSort instance; use default appearance descriptor
        self.ds = DeepSort(max_age=max_age)

    def update(self, detections):
        # deep_sort_realtime expects detections as np.array of [x1,y1,x2,y2,score]
        if len(detections) == 0:
            # call update with empty to let it age
            tracks = self.ds.update_tracks([], frame=None)
        else:
            dets = np.array(detections)
            tracks = self.ds.update_tracks(dets[:, :4].tolist(), dets[:, 4].tolist(), frame=None)

        out = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            l, t_, r, b = t.to_tlbr()
            out.append({'track_id': tid, 'bbox': [l, t_, r, b], 'score': None})
        return out


__all__ = ['DeepSortWrapper', 'DS_AVAILABLE']

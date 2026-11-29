"""Instance-ID multi-object IoU tracker with bounded missed detection age.

A lightweight baseline, not ByteTrack/DeepSORT. IDs are not guaranteed to survive
long occlusion or scene exit; record ID switches on labelled evaluation sequences.
"""
from dataclasses import dataclass
from typing import Tuple
from .geometry import bbox_iou, center

@dataclass(frozen=True)
class Detection:
    box: Tuple[float, float, float, float]   # normalized xyxy
    class_id: int
    class_name: str
    confidence: float

@dataclass
class Track:
    track_id: int
    box: tuple
    class_id: int
    class_name: str
    confidence: float
    last_seen_ns: int
    hits: int = 1
    missed: int = 0
    status: str = "active"
    velocity_xy: tuple = (0.0, 0.0)

class IoUTracker:
    def __init__(self, max_age_frames=20, min_hits=1, iou_threshold=0.20, smooth=0.4):
        self.tracks = {}
        self.next_id = 1
        self.max_age = int(max_age_frames)
        self.min_hits = int(min_hits)
        self.threshold = float(iou_threshold)
        self.smooth = float(smooth)
        if not 0 <= self.smooth <= 1 or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid tracker smoothing/IoU")

    def update(self, detections, timestamp_ns):
        """Call only once per NEW detection result, never per video display frame."""
        # Class-aware global greedy assignment over decreasing IoU.
        candidates = []
        for tid, tr in self.tracks.items():
            for j, det in enumerate(detections):
                if tr.class_id != det.class_id:
                    continue
                iou = bbox_iou(tr.box, det.box)
                if iou >= self.threshold:
                    candidates.append((iou, tid, j))
        assigned_ids, assigned_det = set(), set()
        for _, tid, j in sorted(candidates, reverse=True):
            if tid in assigned_ids or j in assigned_det:
                continue
            assigned_ids.add(tid); assigned_det.add(j)
            tr, det = self.tracks[tid], detections[j]
            old_c = center(tr.box)
            alpha = self.smooth
            tr.box = tuple(alpha*b + (1-alpha)*a for a,b in zip(tr.box, det.box))
            new_c = center(tr.box)
            tr.velocity_xy = (new_c[0] - old_c[0], new_c[1] - old_c[1])
            tr.confidence = det.confidence
            tr.class_name = det.class_name
            tr.last_seen_ns = timestamp_ns
            tr.hits += 1
            tr.missed = 0
            tr.status = "active"
        for tid, tr in list(self.tracks.items()):
            if tid not in assigned_ids:
                tr.missed += 1
                tr.status = "temporarily_missing"
                if tr.missed > self.max_age:
                    del self.tracks[tid]
        for j, det in enumerate(detections):
            if j not in assigned_det:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = Track(tid, tuple(det.box), det.class_id,
                                         det.class_name, det.confidence, timestamp_ns)
        return self.visible()

    def visible(self):
        return [tr for tr in self.tracks.values() if tr.status == "active" and tr.hits >= self.min_hits]

    def all_tracks(self):
        return list(self.tracks.values())

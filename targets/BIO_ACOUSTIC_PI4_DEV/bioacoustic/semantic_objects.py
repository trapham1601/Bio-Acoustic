"""Ánh xạ các lớp YOLOE bổ sung mới sang danh tính vật thể không gian ổn định."""
from dataclasses import replace

import numpy as np

from .detector import COCO_LABELS
from .geometry import bbox_iou
from .modern_surfaces import PROMPTS
from .scene import SceneManager
from .tracking import Detection, IoUTracker


EXTRA_AUDIO_CLASSES = {"fan": 1001, "shoe rack": 1002}
SEMANTIC_TRACK_OFFSET = 1_000_000
SEMANTIC_AUDIO_LABELS = tuple("fan" if label == "electric fan" else label for label in PROMPTS)
_ALL_AUDIO_CLASSES = {
    label: COCO_LABELS.index(label) if label in COCO_LABELS else 1100 + index
    for index, label in enumerate(SEMANTIC_AUDIO_LABELS)
}


def semantic_object_detections(regions, min_confidence=.50, classes=None):
    if classes is None:
        classes = EXTRA_AUDIO_CLASSES
    detections = []
    for region in regions:
        class_id = classes.get(region.label)
        if class_id is None or not np.isfinite(region.confidence) or region.confidence < min_confidence:
            continue
        mask = np.asarray(region.mask, dtype=bool)
        if mask.ndim != 2 or min(mask.shape) < 24 or np.count_nonzero(mask) < 64:
            continue
        height, width = mask.shape
        ys, xs = np.nonzero(mask)
        box = (float(xs.min() / width), float(ys.min() / height),
               float((xs.max() + 1) / width), float((ys.max() + 1) / height))
        detections.append(Detection(box, class_id, region.label, float(region.confidence)))
    return detections


class SemanticObjectScene:
    """Theo dõi từng đầu ra ngữ nghĩa thưa, sau đó hết hạn dấu hiệu dựa trên thời điểm thu ảnh."""

    def __init__(self, scene_config, max_age_s=2.0, max_depth_gap_ms=1200, include_all_labels=False):
        self.classes = _ALL_AUDIO_CLASSES if include_all_labels else EXTRA_AUDIO_CLASSES
        min_hits = 1 if include_all_labels else 2
        self.tracker = IoUTracker(max_age_frames=2, min_hits=min_hits, iou_threshold=.30, smooth=.4)
        self.scene = SceneManager(**scene_config)
        self.max_age_s = float(max_age_s)
        self.max_depth_gap_ns = int(max_depth_gap_ms * 1_000_000)
        self.last_sequence = None

    def project(self, result, depth_result, now_ns, primary_objects=(),
                frame_width=1280, frame_height=720):
        if result is None or not 0 <= now_ns - result.timestamp_ns <= self.max_age_s * 1e9:
            return []
        if result.sequence != self.last_sequence:
            self.tracker.update(semantic_object_detections(result.regions, classes=self.classes),
                                result.timestamp_ns)
            self.last_sequence = result.sequence

        depth_map = None
        if (depth_result is not None
                and 0 <= now_ns - depth_result.timestamp_ns <= self.max_age_s * 1e9
                and abs(depth_result.timestamp_ns - result.timestamp_ns) <= self.max_depth_gap_ns):
            depth_map = depth_result.map_01
        projected = self.scene.project(
            self.tracker.visible(), depth_map,
            frame_width=frame_width, frame_height=frame_height)
        objects = []
        for obj in projected:
            comparable = {obj.class_name}
            if obj.class_name == "table":
                comparable.add("dining table")
            if obj.class_name == "vehicle":
                comparable.update(("car", "bus", "truck", "motorcycle"))
            if any(other.class_name in comparable
                   and bbox_iou(other.bbox_xyxy_norm, obj.bbox_xyxy_norm) >= .50
                   for other in primary_objects):
                continue
            fields = {"track_id": SEMANTIC_TRACK_OFFSET + obj.track_id}
            if obj.relative_depth is None:
                fields.update(distance_band="UNKNOWN", depth_method="semantic_mask_2d_only",
                              proximity_strength=None)
            objects.append(replace(obj, **fields))
        return objects

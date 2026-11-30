"""Kết hợp *giả thuyết* thận trọng để tạo cảnh báo âm thanh độc lập.

Mã này không thể xác nhận lối đi an toàn, nhận diện tường chính xác hay đo khoảng cách theo mét.
Khi thiếu quan sát, hệ thống chủ động đánh dấu là không khả dụng, KHÔNG BAO GIỜ xem như ĐƯỜNG TRỐNG.
"""
from dataclasses import dataclass
import numpy as np
from .modern_surfaces import OBSTACLE_NAMES_VI

@dataclass(frozen=True)
class HazardAssessment:
    status: str  # Trạng thái nội bộ: POSSIBLE_OBSTRUCTION, PERCEPTION_UNAVAILABLE, UNCERTAIN.
    direction: str = 'UNKNOWN'
    source: str = 'NONE'
    label: str = 'unknown'


def metric_near_surface_hypothesis(depth_m, *, threshold_m=1.5,
                                   min_fraction=0.55, min_valid_fraction=0.80):
    """Bề mặt nhìn thấy có vẻ ở gần; đây không phải kết quả đo khoảng cách hay va chạm đã kiểm định.

    Vùng ROI phía trên/giữa giúp giảm nhận nhầm sàn. Vùng không hợp lệ vẫn
    không chắc chắn. Bản đồ độ sâu phẳng nhưng có vẻ gần vẫn có thể làm căn cứ cho cảnh báo bề mặt tạm thời.
    """
    if depth_m is None:
        return HazardAssessment('UNCERTAIN')
    a=np.asarray(depth_m,dtype=np.float32)
    if a.ndim != 2 or min(a.shape)<24:
        return HazardAssessment('UNCERTAIN')
    h,w=a.shape
    zones={'FRONT':(.37,.63),'LEFT':(.12,.37),'RIGHT':(.63,.88)}
    y0,y1=int(h*.30),int(h*.64)
    if y1 <= y0:
        return HazardAssessment('UNCERTAIN')
    for direction in ('FRONT','LEFT','RIGHT'):
        x0,x1=zones[direction]
        roi=a[y0:y1,int(w*x0):int(w*x1)]
        valid=np.isfinite(roi)&(roi>0.10)
        if roi.size == 0 or float(np.mean(valid))<min_valid_fraction:
            continue
        fraction=float(np.mean(roi[valid]<threshold_m))
        if fraction>=min_fraction:
            return HazardAssessment('POSSIBLE_OBSTRUCTION',direction,
                                    'METRIC_DEPTH_UNVERIFIED','near surface')
    return HazardAssessment('UNCERTAIN')


def decide_hazard(*, camera_reliable, semantic=None, metric_map=None,
                  relative=None, semantic_fresh=False, metric_fresh=False,
                  relative_fresh=False, corridor_candidate=False):
    """Không bao giờ trả kết quả AN TOÀN/THÔNG THOÁNG, kể cả khi đầu ra mô hình rỗng."""
    if not camera_reliable:
        return HazardAssessment('PERCEPTION_UNAVAILABLE',source='CAMERA')
    candidates=[]
    if (semantic_fresh and semantic is not None and
            getattr(semantic,'status',None)=='POSSIBLE_OBSTRUCTION'):
        candidates.append(HazardAssessment('POSSIBLE_OBSTRUCTION',semantic.direction,
                                           'SEGMENTATION_UNVERIFIED',semantic.label))
    if metric_fresh:
        est=metric_near_surface_hypothesis(metric_map)
        if (est.status=='POSSIBLE_OBSTRUCTION' and
                not (corridor_candidate and est.direction in ('LEFT','RIGHT'))):
            candidates.append(est)
    if (relative_fresh and relative is not None and
            getattr(relative,'status',None)=='POSSIBLE_OBSTRUCTION' and
            not (corridor_candidate and relative.direction in ('LEFT','RIGHT'))):
        candidates.append(HazardAssessment('POSSIBLE_OBSTRUCTION',relative.direction,
                                           'RELATIVE_DEPTH_UNCALIBRATED','surface'))
    if candidates:
        return max(candidates,key=lambda result:result.direction=='FRONT')
    if not (semantic_fresh or metric_fresh or relative_fresh):
        return HazardAssessment('PERCEPTION_UNAVAILABLE',source='MODELS_STALE')
    return HazardAssessment('UNCERTAIN',source='UNPROVEN_FREE_SPACE')


def hazard_speech(assessment):
    where={'FRONT':'phía trước','LEFT':'bên trái','RIGHT':'bên phải'}
    if assessment.status=='POSSIBLE_OBSTRUCTION':
        place=where.get(assessment.direction,'gần máy quay')
        kind=OBSTACLE_NAMES_VI.get(assessment.label,'vật cản')
        return f'Có thể có {kind} {place}. Dừng lại và kiểm tra bằng gậy.'
    if assessment.status=='PERCEPTION_UNAVAILABLE':
        return 'Không nhận biết được vật cản một cách đáng tin cậy. Dừng lại và kiểm tra bằng gậy.'
    return 'Chưa xác nhận được lối đi an toàn. Hãy kiểm tra bằng gậy.'


class VisualHazardLatch:
    """Tránh bỏ sót cảnh báo đang tiếp diễn chỉ vì mô hình bỏ lỡ một khung hình.

    Giữ cảnh báo trong thời gian ngắn là tín hiệu thận trọng, không xác nhận có tường hoặc lối đi thông thoáng.
    """
    def __init__(self, hold_s=2.0):
        self.hold_s=float(hold_s)
        self.last_possible=None
        self.last_possible_at=None

    def update(self, assessment, now, observed_at=None):
        if assessment.status=='POSSIBLE_OBSTRUCTION':
            self.last_possible=assessment
            self.last_possible_at=float(now if observed_at is None else observed_at)
            return assessment
        if assessment.status=='PERCEPTION_UNAVAILABLE':
            # Hình ảnh bị lỗi là trạng thái riêng và có mức ưu tiên cao hơn.
            self.last_possible=None
            self.last_possible_at=None
            return assessment
        if (self.last_possible is not None and self.last_possible_at is not None
                and 0 <= now-self.last_possible_at <= self.hold_s):
            return HazardAssessment('POSSIBLE_OBSTRUCTION',self.last_possible.direction,
                                    'RECENT_UNVERIFIED_HOLD',self.last_possible.label)
        self.last_possible=None
        self.last_possible_at=None
        return assessment

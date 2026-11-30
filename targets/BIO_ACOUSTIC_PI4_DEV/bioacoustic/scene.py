"""Mô hình hóa trạng thái cảnh chuẩn cho từng đối tượng."""
from dataclasses import dataclass
from typing import Optional
from .geometry import center, image_angle, size_band, qualitative_proximity, clamp
from .depth import sample_object_closeness
from .measurements import measure_object, ObjectMeasurements

@dataclass(frozen=True)
class SceneObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy_norm: tuple
    center_x_norm: float
    center_y_norm: float
    azimuth_deg: float
    elevation_deg: float
    relative_depth: Optional[float]
    depth_method: str
    distance_band: str
    velocity_xy: tuple
    last_seen_ns: int
    status: str
    depth_confidence: Optional[float] = None  # Không có độ tin cậy đã hiệu chuẩn.
    proximity_strength: Optional[float] = None  # Chỉ mã hóa âm thanh theo mức tương đối.
    apparent_motion: str = "UNKNOWN"  # Thay đổi biểu kiến theo camera, chưa hiệu chỉnh.
    measurements: Optional[ObjectMeasurements] = None

class SceneManager:
    def __init__(self, horizontal_fov_deg=70, vertical_fov_deg=43, depth_near=0.68, depth_mid=0.35,
                 proximity_mode="box", motion_threshold=0.22):
        self.hfov = horizontal_fov_deg
        self.vfov = vertical_fov_deg
        self.depth_near = float(depth_near)
        self.depth_mid = float(depth_mid)
        self.proximity_mode = proximity_mode
        self.motion_threshold = float(motion_threshold)
        self._history = {}

    def project(self, tracks, relative_map=None, frame_width=1280, frame_height=720,
                metric_depth_map_m=None, metric_depth_validated=False):
        scene=[]
        live_ids = {t.track_id for t in tracks}
        for stale in list(self._history):
            if stale not in live_ids: self._history.pop(stale,None)
        for tr in tracks:
            az,el=image_angle(tr.box,self.hfov,self.vfov)
            cx,cy=center(tr.box)
            depth=None
            method="bbox_size_proxy_only"
            band=size_band(tr.box)
            strength=None
            if self.proximity_mode == 'class_prior':
                band,strength,method=qualitative_proximity(tr.box,tr.class_name,self.hfov,self.vfov)
            elif self.proximity_mode != 'box':
                raise ValueError('proximity_mode không được hỗ trợ: ' + self.proximity_mode)
            motion='UNKNOWN'
            old=self._history.get(tr.track_id)
            if old is not None and strength is not None:
                old_strength,old_ns,old_class=old
                dt=(tr.last_seen_ns-old_ns)/1e9
                if old_class==tr.class_name and 0.15<=dt<=2.5:
                    delta=strength-old_strength
                    if delta>=self.motion_threshold: motion='APPARENT_CLOSER'
                    elif delta<=-self.motion_threshold: motion='APPARENT_FARTHER'
                # Giữ mốc tham chiếu cố định trong khoảng ngắn để biến đổi từ từ
                # thay đổi có thể vượt ngưỡng mà không bị nhiễu 30 FPS.
                if dt>2.5 or motion!='UNKNOWN':
                    self._history[tr.track_id]=(strength,tr.last_seen_ns,tr.class_name)
            elif strength is not None:
                self._history[tr.track_id]=(strength,tr.last_seen_ns,tr.class_name)
            if relative_map is not None:
                depth=sample_object_closeness(relative_map,tr.box)
                if depth is not None:
                    method="learned_ordinal_relative_depth"
                    band="NEAR" if depth>=self.depth_near else "MID" if depth>=self.depth_mid else "FAR"
                    strength=float(depth)
                    motion="UNKNOWN" # Đầu ra mô hình chuẩn hóa theo khung hình không thể chứng minh vật thể đang tiến lại gần.
            measurements=measure_object(tr.box, frame_width, frame_height,
                self.hfov, self.vfov, metric_depth_map_m, metric_depth_validated)
            scene.append(SceneObject(tr.track_id,tr.class_id,tr.class_name,tr.confidence,
                                     tr.box,cx,cy,az,el,depth,method,band,
                                     tr.velocity_xy,tr.last_seen_ns,tr.status,
                                     proximity_strength=strength,apparent_motion=motion,
                                     measurements=measurements))
        return scene

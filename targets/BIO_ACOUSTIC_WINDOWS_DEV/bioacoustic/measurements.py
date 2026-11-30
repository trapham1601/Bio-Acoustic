"""Diện tích chiếm chỗ 2D quan sát được và ước lượng 3D được kiểm soát chặt chẽ.

Không dùng độ sâu tương đối, ước lượng theo nhóm vật thể hay tỷ lệ khung bao
để biểu thị mét hoặc mét khối. Bản đồ độ sâu theo mét phải được kiểm định riêng
mới có thể ước lượng chiều rộng/chiều cao mặt trước; không thể tính thể tích vật thể.
"""
from dataclasses import dataclass
import math
from typing import Optional
import numpy as np
from .narration import NAMES


@dataclass(frozen=True)
class ObjectMeasurements:
    bbox_width_px: int
    bbox_height_px: int
    bbox_area_px2: int
    frame_area_percent: float
    angular_width_deg: float
    angular_height_deg: float
    image_footprint: str
    distance_m: Optional[float] = None
    estimated_front_width_m: Optional[float] = None
    estimated_front_height_m: Optional[float] = None
    volume_m3: Optional[float] = None
    metric_method: str = "UNAVAILABLE_NO_CALIBRATED_METRIC_DEPTH"
    volume_method: str = "UNAVAILABLE_SINGLE_VIEW_NO_3D_SHAPE"


def image_footprint(area_percent):
    """Chỉ là tỷ lệ diện tích chiếm trong ẢNH, không phải kích thước vật thể ngoài đời."""
    if area_percent < 1.0:
        return "SMALL_IN_IMAGE"
    if area_percent < 10.0:
        return "MEDIUM_IN_IMAGE"
    return "LARGE_IN_IMAGE"


def _angles(box, hfov, vfov):
    if not 0 < hfov < 180 or not 0 < vfov < 180:
        raise ValueError("Trường nhìn của máy quay phải nằm trong khoảng (0, 180) độ.")
    x1, y1, x2, y2 = box
    hx = math.tan(math.radians(hfov) / 2)
    hy = math.tan(math.radians(vfov) / 2)
    left = math.atan((2*x1-1)*hx)
    right = math.atan((2*x2-1)*hx)
    top = math.atan((1-2*y1)*hy)
    bottom = math.atan((1-2*y2)*hy)
    return math.degrees(right-left), math.degrees(top-bottom)


def measure_object(box, frame_width, frame_height, hfov_deg, vfov_deg,
                   metric_depth_map_m=None, metric_depth_validated=False):
    """Báo cáo diện tích pixel thực; chỉ ước lượng theo mét khi có bản đồ độ sâu theo mét đã được phê duyệt.

    Kích thước mặt trước là phép chiếu phối cảnh của hình chữ nhật tại khoảng cách
    ước lượng trung vị, không phải kích thước vật lý đo được. Khung bao có thể
    chứa cả nền hoặc bị cắt mất phần vật thể đang bị che khuất.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Kích thước khung hình phải là số dương.")
    if len(box) != 4 or not all(np.isfinite(box)):
        raise ValueError("Khung bao phải có bốn giá trị hữu hạn đã chuẩn hóa.")
    x1, y1, x2, y2 = map(float, box)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Khung giới hạn phải là xyxy đã chuẩn hóa và có diện tích dương.")
    width_px = max(1, int(round((x2-x1)*frame_width)))
    height_px = max(1, int(round((y2-y1)*frame_height)))
    area_px = width_px * height_px
    fraction = (x2-x1) * (y2-y1)
    area_pct = 100.0 * fraction
    aw, ah = _angles(box, hfov_deg, vfov_deg)
    base = dict(bbox_width_px=width_px, bbox_height_px=height_px,
                bbox_area_px2=area_px, frame_area_percent=area_pct,
                angular_width_deg=aw, angular_height_deg=ah,
                image_footprint=image_footprint(area_pct))
    if metric_depth_map_m is None:
        return ObjectMeasurements(**base)
    if not metric_depth_validated:
        raise ValueError("Độ sâu theo mét phải lấy từ nguồn đã xác thực/hiệu chuẩn.")
    z = np.asarray(metric_depth_map_m, dtype=np.float32)
    if z.shape != (frame_height, frame_width):
        raise ValueError("Kích thước bản đồ độ sâu theo mét phải khớp chính xác với ảnh máy quay.")
    # Dùng vùng 40% bên trong để giảm lẫn nền; cách này vẫn
    # không đảm bảo độ sâu chỉ của tiền cảnh/vật thể nếu không phân đoạn ảnh.
    cx, cy = (x1+x2)/2, (y1+y2)/2
    hw, hh = (x2-x1)*0.20, (y2-y1)*0.20
    xa = max(0, int((cx-hw)*frame_width))
    xb = min(frame_width, max(xa+1, int(math.ceil((cx+hw)*frame_width))))
    ya = max(0, int((cy-hh)*frame_height))
    yb = min(frame_height, max(ya+1, int(math.ceil((cy+hh)*frame_height))))
    values = z[ya:yb, xa:xb]
    finite = values[np.isfinite(values) & (values > 0)]
    if finite.size < 4 or finite.size < 0.6*values.size:
        return ObjectMeasurements(**base, metric_method="UNAVAILABLE_INVALID_METRIC_DEPTH")
    distance_m = float(np.median(finite))
    # Ở khoảng cách Z, kích thước chiếu qua mô hình lỗ kim tâm máy quay phụ thuộc vào góc.
    # Đây chỉ là ước tính hình chữ nhật bao quanh mặt trước, KHÔNG phải kích thước
    # của vật thể 3D được quan sát đầy đủ.
    projected_width_m = (x2-x1)*2*math.tan(math.radians(hfov_deg)/2)*distance_m
    projected_height_m = (y2-y1)*2*math.tan(math.radians(vfov_deg)/2)*distance_m
    return ObjectMeasurements(**base, distance_m=distance_m,
        estimated_front_width_m=projected_width_m,
        estimated_front_height_m=projected_height_m,
        metric_method="APPROX_FRONT_FACE_VALIDATED_METRIC_MAP")


def preview_measurement_lines(obj):
    """Văn bản lớp phủ đơn giản, phân biệt kích thước ảnh với kích thước ngoài đời."""
    depth=(f"Độ sâu tương đối={obj.relative_depth:.2f}" if obj.relative_depth is not None
           else "Độ sâu: chưa có")
    label=NAMES.get(obj.class_name,obj.class_name)
    main=f"{label} Mã={obj.track_id} {depth}"
    m=getattr(obj, "measurements", None)
    if m is None:
        return main, "Kích thước trên ảnh: chưa có"
    footprint={"SMALL_IN_IMAGE":"nhỏ trên ảnh",
               "MEDIUM_IN_IMAGE":"vừa trên ảnh",
               "LARGE_IN_IMAGE":"lớn trên ảnh"}.get(m.image_footprint,"")
    return main, (f"Kích thước trên ảnh {m.bbox_width_px}x{m.bbox_height_px}px "
                  f"({m.frame_area_percent:.1f}%) / {footprint}")


def measurement_record(obj):
    """Báo cáo máy đọc được, ghi rõ null cho các đại lượng chưa đo."""
    m=getattr(obj, "measurements", None)
    if m is None:
        return None
    return {'id': obj.track_id, 'class': obj.class_name,
        'direction_deg':round(obj.azimuth_deg,1),
        'depth_relative_01':round(obj.relative_depth,3) if obj.relative_depth is not None else None,
        'relative_band':obj.distance_band if obj.relative_depth is not None else 'UNAVAILABLE',
        'bbox_width_px':m.bbox_width_px, 'bbox_height_px':m.bbox_height_px,
        'bbox_area_px2':m.bbox_area_px2,
        'frame_area_percent':round(m.frame_area_percent,2),
        'angular_width_deg':round(m.angular_width_deg,2),
        'angular_height_deg':round(m.angular_height_deg,2),
        'image_footprint':m.image_footprint, 'distance_m':m.distance_m,
        'physical_volume_m3':m.volume_m3,
        'metric_method':m.metric_method, 'volume_method':m.volume_method}

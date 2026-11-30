"""*Ước tính* theo kích thước vật lý từ mô hình đơn mắt, không phải khoảng cách đã chứng nhận."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class EstimatedObjectGeometry:
    surface_depth_m_unverified:object
    visible_width_m_unverified:object
    visible_height_m_unverified:object
    volume_m3:object=None
    status:str='MODEL_ESTIMATE_UNCALIBRATED'


def estimate_object_geometry(box_xyxy_norm, metric_map_m, fov_h_deg=70.0,
                             fov_v_deg=43.0, min_valid=.6):
    """Kích thước hình chữ nhật mặt trước theo mô hình lỗ kim, KHÔNG phải kích thước 3D đầy đủ của vật thể."""
    import math
    z=np.asarray(metric_map_m,dtype=np.float32)
    if z.ndim!=2:return EstimatedObjectGeometry(None,None,None,status='INVALID_DEPTH')
    h,w=z.shape
    x1,y1,x2,y2=map(float,box_xyxy_norm)
    if not (0<=x1<x2<=1 and 0<=y1<y2<=1):return EstimatedObjectGeometry(None,None,None,status='INVALID_BOX')
    # Dùng 40% trung tâm khung YOLO để giảm nhiễu nền, nhưng không loại bỏ hoàn toàn.
    xa=max(0,int(w*(.7*x1+.3*x2)))
    xb=min(w,max(xa+1,int(w*(.3*x1+.7*x2))+1))
    ya=max(0,int(h*(.7*y1+.3*y2)))
    yb=min(h,max(ya+1,int(h*(.3*y1+.7*y2))+1))
    crop=z[ya:yb,xa:xb]
    mask=np.isfinite(crop)&(crop>0)
    if not crop.size or mask.sum()<4 or np.mean(mask)<min_valid:
        return EstimatedObjectGeometry(None,None,None,status='INVALID_DEPTH')
    distance=float(np.median(crop[mask]))
    width=2*distance*math.tan(math.radians(fov_h_deg)/2)*(x2-x1)
    height=2*distance*math.tan(math.radians(fov_v_deg)/2)*(y2-y1)
    return EstimatedObjectGeometry(distance,width,height)

"""Giả thuyết thận trọng về vật cản thị giác dày đặc trên bản đồ độ sâu *tương đối*.

Đây KHÔNG phải phân đoạn tường, phép đo khoảng cách, tránh va chạm hay
chứng nhận khoảng trống. Trạng thái NO_INDICATION không bao giờ có nghĩa là 'đường đi thông thoáng'.
Mục đích sử dụng phù hợp duy nhất là chẩn đoán kỹ thuật có giám sát.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class PathObservation:
    status: str               # POSSIBLE_OBSTRUCTION, NO_INDICATION, UNKNOWN
    direction: str            # FRONT, LEFT, RIGHT, UNKNOWN là các hướng nội bộ.
    near_fraction: Optional[float]
    source: str = 'RELATIVE_DEPTH_UNCALIBRATED'


@dataclass(frozen=True)
class CorridorObservation:
    status: str               # PAIRED_SIDE_SURFACES_CANDIDATE, UNKNOWN là các trạng thái nội bộ.
    left_contrast: Optional[float]
    right_contrast: Optional[float]
    supporting_bands: int = 0
    source: str = 'RELATIVE_DEPTH_UNCALIBRATED'


def corridor_hypothesis(depth_map, *, orientation_rate_dps=None,
                        max_orientation_rate_dps=18.0):
    """Tìm bề mặt có vẻ gần ở hai bên và vùng giữa có vẻ xa hơn.

    Đây chỉ là dấu hiệu phối cảnh; độ sâu tương đối không có đơn vị mét và
    không thể chứng minh vùng giữa trống hay tính bề rộng hành lang.
    """
    if depth_map is None:
        return CorridorObservation('UNKNOWN', None, None)
    a=np.asarray(depth_map,dtype=np.float32)
    if a.ndim!=2 or min(a.shape)<32:
        return CorridorObservation('UNKNOWN',None,None)
    finite=np.isfinite(a)
    if float(np.mean(finite))<.85:
        return CorridorObservation('UNKNOWN',None,None)
    values=a[finite]
    if (not np.all((values>=-1e-5)&(values<=1+1e-5)) or
            float(np.percentile(values,95)-np.percentile(values,5))<.1):
        return CorridorObservation('UNKNOWN',None,None)
    if orientation_rate_dps is not None:
        if (not np.isfinite(orientation_rate_dps) or
                float(orientation_rate_dps)>max_orientation_rate_dps):
            return CorridorObservation('UNKNOWN',None,None)
    h,w=a.shape
    contrasts=[]
    for y0,y1 in ((.27,.39),(.40,.52),(.53,.65)):
        ya,yb=int(h*y0),int(h*y1)
        left=a[ya:yb,int(w*.08):int(w*.36)]
        centre=a[ya:yb,int(w*.40):int(w*.60)]
        right=a[ya:yb,int(w*.64):int(w*.92)]
        if min(left.size,centre.size,right.size)==0:
            continue
        if min(float(np.mean(np.isfinite(tile))) for tile in (left,centre,right))<.85:
            continue
        left_near=float(np.nanmedian(left));centre_near=float(np.nanmedian(centre))
        right_near=float(np.nanmedian(right))
        contrasts.append((left_near-centre_near,right_near-centre_near,
                          left_near,right_near,centre_near))
    if len(contrasts)<2:
        return CorridorObservation('UNKNOWN',None,None)
    supporting=[row for row in contrasts
                if row[0]>=.08 and row[1]>=.08 and row[2]>=.58 and row[3]>=.58 and row[4]<.92]
    left=float(np.median([row[0] for row in contrasts]))
    right=float(np.median([row[1] for row in contrasts]))
    if len(supporting)<2:
        return CorridorObservation('UNKNOWN',left,right,len(supporting))
    return CorridorObservation('PAIRED_SIDE_SURFACES_CANDIDATE',left,right,len(supporting))


def depth_obstruction_hypothesis(depth_map, *, high_closeness=0.72,
                                 min_fraction=0.58, min_valid_ratio=0.85):
    """Kiểm tra vùng trên/giữa ảnh máy quay để tìm bề mặt lớn có vẻ ở gần.

    Sàn thường có vẻ gần ở *phần dưới* ảnh; vì vậy phần tư dưới cùng
    bị loại bỏ. Góc nằm ngoài trường nhìn có thể bị bỏ sót. Bản đồ phẳng được xem là
    UNKNOWN, không phải bằng chứng hành lang an toàn. Mức gần tuyệt đối không có ý nghĩa
    vì Depth Anything V2 chuẩn hóa riêng theo từng khung hình.
    """
    if depth_map is None:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    a = np.asarray(depth_map, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] < 24 or a.shape[1] < 24:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    finite = np.isfinite(a)
    if np.mean(finite) < min_valid_ratio:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    valid = a[finite]
    if not np.all((valid >= -1e-5) & (valid <= 1+1e-5)):
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    if float(np.percentile(valid, 95) - np.percentile(valid, 5)) < 0.1:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    h, w = a.shape
    # Không xác định được mặt đất, sàn, tường, ô cửa hoặc khoảng trống thực tế.
    y0, y1 = int(h * .24), int(h * .64)
    zones = {'FRONT': (.39, .61), 'LEFT': (.16, .39), 'RIGHT': (.61, .84)}
    fractions = {}
    for direction, (x0, x1) in zones.items():
        tile=a[y0:y1, int(w*x0):int(w*x1)]
        valid_pixels=np.isfinite(tile)
        if not tile.size or float(np.mean(valid_pixels))<min_valid_ratio:
            fractions[direction]=0.0
        else:
            fractions[direction]=float(np.mean(tile[valid_pixels]>=high_closeness))
    # Ưu tiên vùng giữa; “góc” bên chỉ là vật cản bên *có thể có*.
    for direction in ('FRONT','LEFT','RIGHT'):
        if fractions[direction]>=min_fraction:
            return PathObservation('POSSIBLE_OBSTRUCTION',direction,fractions[direction])
    return PathObservation('NO_INDICATION','UNKNOWN',max(fractions.values()))


class PathObstructionMonitor:
    """Lọc các phỏng đoán nhiễu; không bao giờ nâng kết quả chưa chắc chắn thành THÔNG THOÁNG."""
    def __init__(self, required_frames=2):
        if required_frames < 1: raise ValueError('required_frames phải là số dương.')
        self.required_frames=int(required_frames)
        self.last_key=None
        self.count=0
        self.current=PathObservation('UNKNOWN','UNKNOWN',None)

    def update(self, depth_map):
        obs=depth_obstruction_hypothesis(depth_map)
        key=(obs.status,obs.direction)
        self.count=self.count+1 if key==self.last_key else 1
        self.last_key=key
        if obs.status=='POSSIBLE_OBSTRUCTION' and self.count<self.required_frames:
            self.current=PathObservation('UNKNOWN','UNKNOWN',None)
        else:
            self.current=obs
        return self.current

    def invalidate(self):
        self.last_key=None
        self.count=0
        self.current=PathObservation('UNKNOWN','UNKNOWN',None)
        return self.current


def path_speech(observation):
    """Không khẳng định đã nhận diện tường hoặc kết luận lối đi thông thoáng."""
    if observation.status == 'POSSIBLE_OBSTRUCTION':
        where={'FRONT':'phía trước','LEFT':'bên trái','RIGHT':'bên phải'}.get(observation.direction,'gần máy quay')
        return f'Có thể có vật cản {where}. Không xác định được khoảng cách. Hãy dừng và kiểm tra bằng gậy.'
    return None

"""Chuyển góc tương đối theo máy quay, không định vị cố định theo tọa độ thế giới."""
import math


def clamp(x, low, high):
    return max(low, min(high, float(x)))


def bbox_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + bb - inter)


def normalize_box(box, width, height):
    if width <= 0 or height <= 0:
        raise ValueError("Kích thước ảnh phải là số dương.")
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = clamp(x1 / width, 0, 1), clamp(x2 / width, 0, 1)
    y1, y2 = clamp(y1 / height, 0, 1), clamp(y2 / height, 0, 1)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Khung bao bị suy biến.")
    return x1, y1, x2, y2


def center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def image_angle(box, horizontal_fov_deg=70.0, vertical_fov_deg=43.0):
    """Ánh xạ tâm khung giới hạn đã chuẩn hóa theo mô hình lỗ kim; giả định tâm quang học ở 0,5."""
    x, y = center(box)
    hf = math.radians(float(horizontal_fov_deg))
    vf = math.radians(float(vertical_fov_deg))
    az = math.degrees(math.atan((2*x-1) * math.tan(hf / 2)))
    el = math.degrees(math.atan((1-2*y) * math.tan(vf / 2)))
    return az, el


def size_proxy(box):
    """Căn bậc hai tỷ lệ diện tích, KHÔNG phải độ sâu đơn mắt theo mét hay do mô hình học."""
    return math.sqrt(max(0.0, (box[2]-box[0])*(box[3]-box[1])))


def size_band(box, near=0.22, mid=0.09):
    value = size_proxy(box)
    return "NEAR" if value >= near else "MID" if value >= mid else "FAR"

# Kích thước vật thể *minh họa điển hình*; KHÔNG phải kích thước đo được, hiệu chuẩn hoặc
# thay cho cảm biến khoảng cách thật. Phối cảnh và tư thế vật thể làm thay đổi bbox.
# Các giá trị chỉ dùng có chủ ý cho nhóm âm thanh định tính, không bao giờ dùng làm mét.
APPROX_OBJECT_SPAN = {
    'person': ('height', 1.7), 'bicycle': ('height', 1.1),
    'car': ('width', 1.8), 'truck': ('width', 2.5),
    'bus': ('width', 2.5), 'motorcycle': ('height', 1.15),
    'dog': ('height', 0.65), 'cat': ('height', 0.3),
    'chair': ('height', 0.85), 'bench': ('width', 1.5),
}


def qualitative_proximity(box, class_name, hfov=70, vfov=43):
    """Trả về (mức tương đối, dấu hiệu gần biểu kiến, phương pháp), không bao giờ trả khoảng cách đo bằng mét.

    Lớp đã biết dùng ước lượng kích thước thô. Lớp chưa biết chỉ dùng diện tích khung bao.
    Trong cả hai trường hợp, kích thước biểu kiến vẫn không chắc chắn; lớp/tư thế/vật che khuất có thể làm sai
    dấu hiệu gần/vừa/xa và dấu hiệu này *không được* dùng để tạo cảnh báo va chạm.
    """
    from math import tan, radians
    w=max(1e-5,float(box[2]-box[0]))
    h=max(1e-5,float(box[3]-box[1]))
    if class_name in APPROX_OBJECT_SPAN:
        axis, span = APPROX_OBJECT_SPAN[class_name]
        angular = (w*2*tan(radians(hfov)/2) if axis=='width' else
                   h*2*tan(radians(vfov)/2))
        approx_scale=span/max(angular,0.01)  # Tỷ lệ kích thước không có đơn vị.
        # Các ngưỡng chỉ tạo ra *nhóm định tính thô*. Chúng KHÔNG phải đơn vị mét.
        band='NEAR' if approx_scale<3 else 'MID' if approx_scale<8 else 'FAR'
        strength=clamp((9-approx_scale)/8,0,1)
        return band, strength, 'uncalibrated_class_size_prior'
    proxy=size_proxy(box)
    band=size_band(box)
    return band,clamp(proxy/.48,0,1),'uncalibrated_box_area_proxy'

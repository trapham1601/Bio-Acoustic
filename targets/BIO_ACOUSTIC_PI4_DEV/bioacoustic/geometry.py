"""Camera-relative angle conversion, not world-locked spatial positioning."""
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
        raise ValueError("Image dimensions must be positive")
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = clamp(x1 / width, 0, 1), clamp(x2 / width, 0, 1)
    y1, y2 = clamp(y1 / height, 0, 1), clamp(y2 / height, 0, 1)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Degenerate bbox")
    return x1, y1, x2, y2


def center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def image_angle(box, horizontal_fov_deg=70.0, vertical_fov_deg=43.0):
    """Pinhole mapping of normalized box centre; assumes optical centre at 0.5."""
    x, y = center(box)
    hf = math.radians(float(horizontal_fov_deg))
    vf = math.radians(float(vertical_fov_deg))
    az = math.degrees(math.atan((2*x-1) * math.tan(hf / 2)))
    el = math.degrees(math.atan((1-2*y) * math.tan(vf / 2)))
    return az, el


def size_proxy(box):
    """Square-root area fraction, NOT metric or learned monocular depth."""
    return math.sqrt(max(0.0, (box[2]-box[0])*(box[3]-box[1])))


def size_band(box, near=0.22, mid=0.09):
    value = size_proxy(box)
    return "NEAR" if value >= near else "MID" if value >= mid else "FAR"

# Typical *illustrative* object dimensions; NOT measured sizes, calibration or
# a substitute for real range sensors. Perspective and object pose change bbox.
# Values are deliberately used only for qualitative audio bands, never metres.
APPROX_OBJECT_SPAN = {
    'person': ('height', 1.7), 'bicycle': ('height', 1.1),
    'car': ('width', 1.8), 'truck': ('width', 2.5),
    'bus': ('width', 2.5), 'motorcycle': ('height', 1.15),
    'dog': ('height', 0.65), 'cat': ('height', 0.3),
    'chair': ('height', 0.85), 'bench': ('width', 1.5),
}


def qualitative_proximity(box, class_name, hfov=70, vfov=43):
    """Return (ordinal band, apparent-closeness cue, method), never metric range.

    Known classes use coarse size priors. Unknown classes use box area only.
    In both cases apparent size is ambiguous; class/pose/occlusion can invalidate
    the ordinal near/mid/far cue and *must not* drive collision warnings.
    """
    from math import tan, radians
    w=max(1e-5,float(box[2]-box[0]))
    h=max(1e-5,float(box[3]-box[1]))
    if class_name in APPROX_OBJECT_SPAN:
        axis, span = APPROX_OBJECT_SPAN[class_name]
        angular = (w*2*tan(radians(hfov)/2) if axis=='width' else
                   h*2*tan(radians(vfov)/2))
        approx_scale=span/max(angular,0.01)  # dimensionless-ish size ratio
        # Thresholds produce only *coarse qualitative bands*. They are NOT metres.
        band='NEAR' if approx_scale<3 else 'MID' if approx_scale<8 else 'FAR'
        strength=clamp((9-approx_scale)/8,0,1)
        return band, strength, 'uncalibrated_class_size_prior'
    proxy=size_proxy(box)
    band=size_band(box)
    return band,clamp(proxy/.48,0,1),'uncalibrated_box_area_proxy'

"""Depth Anything V2 Small (ONNX) relative-disparity integration.

The output represents scene-relative *ordinal* closeness, not distance in metres.
For guidance or collision avoidance, independent sensors and validation are needed.
"""
from pathlib import Path
import numpy as np
from .onnx_cpu import CancellableOnnxModel, cpu_session_options


def normalize_relative_map(raw, near_is_large=True):
    data = np.asarray(raw, dtype=np.float32).squeeze()
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError(f"Expected finite 2D depth map, got {data.shape}")
    p5, p95 = np.percentile(data, [5, 95])
    if p95 <= p5 + 1e-7:
        # A flat map has no useful spatial ordering; this is NOT a known mid-range.
        return np.full_like(data, np.nan)
    out = np.clip((data - p5) / (p95 - p5), 0, 1)
    return out if near_is_large else 1 - out


def sample_object_closeness(map_01, box):
    """Median of object central region; None for unavailable/flat maps."""
    arr = np.asarray(map_01)
    if arr.ndim != 2:
        raise ValueError("Invalid relative closeness map shape")
    h, w = arr.shape
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = max((x2 - x1) * 0.20, 1 / w), max((y2 - y1) * 0.20, 1 / h)
    a, b = max(0, int((cx - dx) * w)), min(w, int(np.ceil((cx + dx) * w)))
    c, d = max(0, int((cy - dy) * h)), min(h, int(np.ceil((cy + dy) * h)))
    if b <= a or d <= c: return None
    valid = arr[c:d, a:b]
    valid = valid[np.isfinite(valid)]
    if valid.size == 0: return None
    return float(np.median(valid))


def depth_anything_v2_input(frame_bgr, width=518, height=518):
    """Letterbox RGB with ImageNet normalization; keep aspect before ONNX.

    Returns float32 NCHW and crop geometry (x0,y0,x1,y1) in network pixels.
    518 is divisible by the DINOv2 patch size (14). Do not change to 256.
    """
    import cv2
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected BGR frame with three channels")
    h, w = frame_bgr.shape[:2]
    if h < 1 or w < 1 or width % 14 or height % 14:
        raise ValueError("Invalid frame or DINOv2 input dimensions (must be multiples of 14)")
    scale = min(width / w, height / h)
    rw = max(1, min(width, int(round(w * scale))))
    rh = max(1, min(height, int(round(h * scale))))
    x0, y0 = (width-rw)//2, (height-rh)//2
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((height,width,3), dtype=np.float32)
    # RGB zero padding corresponds to the border color used for the input.
    canvas[y0:y0+rh,x0:x0+rw] = resized.astype(np.float32) / 255.0
    mean = np.array([0.485,0.456,0.406], np.float32)
    std = np.array([0.229,0.224,0.225], np.float32)
    normalized = (canvas - mean) / std
    nchw = np.ascontiguousarray(normalized.transpose(2,0,1)[None])
    return nchw,(x0,y0,x0+rw,y0+rh)


def restore_closeness(prediction, crop, original_hw, net_hw, near_is_large=True):
    """Align predicted disparity with source image, then normalize relative scale."""
    import cv2
    raw=np.asarray(prediction,dtype=np.float32).squeeze()
    if raw.ndim!=2 or not np.isfinite(raw).all():
        raise ValueError("Depth inference must output finite 2D disparity")
    net_h,net_w=net_hw
    if raw.shape != (net_h,net_w):
        raw=cv2.resize(raw,(net_w,net_h),interpolation=cv2.INTER_CUBIC)
    x0,y0,x1,y1=crop
    portion=raw[y0:y1,x0:x1]
    if portion.size == 0: raise ValueError("Empty depth unletterbox crop")
    h,w=original_hw
    aligned=cv2.resize(portion,(w,h),interpolation=cv2.INTER_CUBIC)
    return normalize_relative_map(aligned,near_is_large)


class MonocularDepthONNX(CancellableOnnxModel):
    """Verified-format adapter for Depth Anything V2 Small ONNX.

    Using other ONNX exports requires separate verification of preprocessing,
    orientation and output tensor. Does not provide calibrated metres.
    """
    def __init__(self, path, providers=None, input_width=518, input_height=518,
                 near_is_large=True, model_family="depth_anything_v2_small", require_cuda=False, *, cpu_threads=None):
        if model_family != "depth_anything_v2_small":
            raise ValueError("Unsupported unvalidated depth model_family: "+str(model_family))
        import onnxruntime as ort
        self.path=Path(path)
        if not self.path.is_file(): raise FileNotFoundError(f"No depth ONNX model: {path}")
        if require_cuda and hasattr(ort,"preload_dlls"):
            try: ort.preload_dlls()
            except Exception as exc: raise RuntimeError("Depth CUDA preload failed: "+str(exc)) from exc
        available=ort.get_available_providers()
        if require_cuda and "CUDAExecutionProvider" not in available:
            raise RuntimeError("Depth needs CUDAExecutionProvider on Windows (RTX mode)")
        requested=providers or ['CPUExecutionProvider']
        selected=[p for p in requested if p in available]
        if not selected: raise RuntimeError(f"No requested ONNX provider available; available={available}")
        if cpu_threads is not None and (require_cuda or selected[0] != "CPUExecutionProvider"):
            raise ValueError("cpu_threads requires CPUExecutionProvider")
        if require_cuda:
            selected=["CUDAExecutionProvider"]
            so=ort.SessionOptions()
            so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session=ort.InferenceSession(str(self.path),sess_options=so,providers=selected)
        elif cpu_threads is not None:
            options = cpu_session_options(ort, cpu_threads)
            self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=selected)
        else:
            self.session=ort.InferenceSession(str(self.path), providers=selected)
        self.provider=self.session.get_providers()[0]
        if require_cuda and self.provider!="CUDAExecutionProvider":
            raise RuntimeError("Depth model failed to initialize on CUDA")
        inputs=self.session.get_inputs()
        if len(inputs)!=1 or len(inputs[0].shape)!=4:
            raise ValueError("Depth Anything V2 requires one NCHW input")
        self.input_name=inputs[0].name
        shape=inputs[0].shape
        if isinstance(shape[0],int) and shape[0]!=1:
            raise ValueError("Unexpected depth batch size")
        if isinstance(shape[1],int) and shape[1]!=3:
            raise ValueError("Unexpected depth channel count")
        self.height=shape[2] if isinstance(shape[2],int) else int(input_height)
        self.width=shape[3] if isinstance(shape[3],int) else int(input_width)
        if self.height%14 or self.width%14:
            raise ValueError("Depth model input dimensions must be multiples of 14")
        self.near_is_large=bool(near_is_large)

    def infer(self, frame_bgr):
        inputs,crop=depth_anything_v2_input(frame_bgr,self.width,self.height)
        raw=self._run_onnx({self.input_name:inputs})[0]
        return restore_closeness(raw,crop,frame_bgr.shape[:2],(self.height,self.width),self.near_is_large)

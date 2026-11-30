"""Tích hợp độ lệch tương đối từ Depth Anything V2 Small (ONNX).

Đầu ra biểu thị mức gần *tương đối* trong cảnh, không phải khoảng cách tính bằng mét.
Cần cảm biến độc lập và kiểm định riêng nếu dùng để hỗ trợ dẫn đường hoặc tránh va chạm.
"""
from pathlib import Path
import numpy as np
from .onnx_cpu import CancellableOnnxModel, cpu_session_options


def normalize_relative_map(raw, near_is_large=True):
    data = np.asarray(raw, dtype=np.float32).squeeze()
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError(f"Cần bản đồ độ sâu hai chiều gồm các giá trị hữu hạn, nhận được {data.shape}")
    p5, p95 = np.percentile(data, [5, 95])
    if p95 <= p5 + 1e-7:
        # Bản đồ phẳng không có thứ tự không gian hữu ích; KHÔNG có nghĩa là đã biết vùng tầm trung.
        return np.full_like(data, np.nan)
    out = np.clip((data - p5) / (p95 - p5), 0, 1)
    return out if near_is_large else 1 - out


def sample_object_closeness(map_01, box):
    """Trung vị vùng giữa của vật thể; trả về None nếu bản đồ không khả dụng hoặc phẳng."""
    arr = np.asarray(map_01)
    if arr.ndim != 2:
        raise ValueError("Kích thước bản đồ mức gần tương đối không hợp lệ.")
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
    """Thêm viền cho ảnh RGB và chuẩn hóa theo ImageNet; giữ nguyên tỷ lệ ảnh trước khi đưa vào ONNX.

    Trả về dữ liệu float32 NCHW và hình học vùng cắt (x0,y0,x1,y1) theo pixel của đầu vào mạng.
    518 chia hết cho kích thước ô DINOv2 (14). Không đổi thành 256.
    """
    import cv2
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Cần khung hình BGR có ba kênh.")
    h, w = frame_bgr.shape[:2]
    if h < 1 or w < 1 or width % 14 or height % 14:
        raise ValueError("Khung hình hoặc kích thước đầu vào DINOv2 không hợp lệ (phải chia hết cho 14).")
    scale = min(width / w, height / h)
    rw = max(1, min(width, int(round(w * scale))))
    rh = max(1, min(height, int(round(h * scale))))
    x0, y0 = (width-rw)//2, (height-rh)//2
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((height,width,3), dtype=np.float32)
    # Phần đệm RGB bằng 0 tương ứng với màu viền dùng ở đầu vào.
    canvas[y0:y0+rh,x0:x0+rw] = resized.astype(np.float32) / 255.0
    mean = np.array([0.485,0.456,0.406], np.float32)
    std = np.array([0.229,0.224,0.225], np.float32)
    normalized = (canvas - mean) / std
    nchw = np.ascontiguousarray(normalized.transpose(2,0,1)[None])
    return nchw,(x0,y0,x0+rw,y0+rh)


def restore_closeness(prediction, crop, original_hw, net_hw, near_is_large=True):
    """Căn chỉnh độ lệch ước tính theo ảnh nguồn, sau đó chuẩn hóa thang đo tương đối."""
    import cv2
    raw=np.asarray(prediction,dtype=np.float32).squeeze()
    if raw.ndim!=2 or not np.isfinite(raw).all():
        raise ValueError("Suy luận độ sâu phải trả về bản đồ độ lệch 2D có giá trị hữu hạn.")
    net_h,net_w=net_hw
    if raw.shape != (net_h,net_w):
        raw=cv2.resize(raw,(net_w,net_h),interpolation=cv2.INTER_CUBIC)
    x0,y0,x1,y1=crop
    portion=raw[y0:y1,x0:x1]
    if portion.size == 0: raise ValueError("Vùng cắt ảnh sau khi bỏ viền độ sâu bị rỗng.")
    h,w=original_hw
    aligned=cv2.resize(portion,(w,h),interpolation=cv2.INTER_CUBIC)
    return normalize_relative_map(aligned,near_is_large)


class MonocularDepthONNX(CancellableOnnxModel):
    """Bộ chuyển đổi đã xác minh định dạng cho Depth Anything V2 Small ONNX.

    Các bản ONNX xuất khác cần được xác minh riêng về tiền xử lý,
    chiều ảnh và tensor đầu ra. Mô-đun không cung cấp khoảng cách mét đã hiệu chuẩn.
    """
    def __init__(self, path, providers=None, input_width=518, input_height=518,
                 near_is_large=True, model_family="depth_anything_v2_small", require_cuda=False, *, cpu_threads=None):
        if model_family != "depth_anything_v2_small":
            raise ValueError("model_family của mô hình độ sâu chưa được kiểm chứng hoặc không được hỗ trợ: "+str(model_family))
        import onnxruntime as ort
        self.path=Path(path)
        if not self.path.is_file(): raise FileNotFoundError(f"Không tìm thấy mô hình độ sâu ONNX: {path}")
        if require_cuda and hasattr(ort,"preload_dlls"):
            try: ort.preload_dlls()
            except Exception as exc: raise RuntimeError("Nạp trước mô hình độ sâu CUDA thất bại: "+str(exc)) from exc
        available=ort.get_available_providers()
        if require_cuda and "CUDAExecutionProvider" not in available:
            raise RuntimeError("Mô hình độ sâu cần CUDAExecutionProvider trên Windows (chế độ RTX).")
        requested=providers or ['CPUExecutionProvider']
        selected=[p for p in requested if p in available]
        if not selected: raise RuntimeError(f"Không có bộ thực thi ONNX được yêu cầu; hiện có={available}")
        if cpu_threads is not None and (require_cuda or selected[0] != "CPUExecutionProvider"):
            raise ValueError("cpu_threads chỉ dùng được với CPUExecutionProvider")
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
            raise RuntimeError("Không thể khởi tạo mô hình độ sâu trên CUDA.")
        inputs=self.session.get_inputs()
        if len(inputs)!=1 or len(inputs[0].shape)!=4:
            raise ValueError("Depth Anything V2 cần một đầu vào NCHW.")
        self.input_name=inputs[0].name
        shape=inputs[0].shape
        if isinstance(shape[0],int) and shape[0]!=1:
            raise ValueError("Kích thước lô đầu ra độ sâu không như dự kiến.")
        if isinstance(shape[1],int) and shape[1]!=3:
            raise ValueError("Số kênh đầu ra độ sâu không như dự kiến.")
        self.height=shape[2] if isinstance(shape[2],int) else int(input_height)
        self.width=shape[3] if isinstance(shape[3],int) else int(input_width)
        if self.height%14 or self.width%14:
            raise ValueError("Kích thước đầu vào mô hình độ sâu phải chia hết cho 14.")
        self.near_is_large=bool(near_is_large)

    def infer(self, frame_bgr):
        inputs,crop=depth_anything_v2_input(frame_bgr,self.width,self.height)
        raw=self._run_onnx({self.input_name:inputs})[0]
        return restore_closeness(raw,crop,frame_bgr.shape[:2],(self.height,self.width),self.near_is_large)

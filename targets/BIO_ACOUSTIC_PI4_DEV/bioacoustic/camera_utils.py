"""Thương lượng chế độ máy quay và kiểm tra khung hình; chỉ đưa ra gợi ý chẩn đoán, không khẳng định đã khắc phục sự cố."""
import cv2
import numpy as np


BACKENDS = {"auto": "CAP_ANY", "dshow": "CAP_DSHOW", "msmf": "CAP_MSMF", "v4l2": "CAP_V4L2"}
_LUMA_BGR = np.array([[0.114, 0.587, 0.299]], dtype=np.float32)


def capture_backend(cv2, name):
    """Chọn cơ chế kết nối đã chỉ định; không tự ý thay thế nếu cơ chế đó không được hỗ trợ."""
    key = str(name or "auto").lower()
    if key not in BACKENDS:
        raise ValueError(f"Cơ chế kết nối máy quay {name!r} không được hỗ trợ; các lựa chọn: {', '.join(BACKENDS)}")
    attr = BACKENDS[key]
    if not hasattr(cv2, attr):
        raise ValueError(f"OpenCV không hỗ trợ cơ chế kết nối máy quay {attr}")
    return getattr(cv2, attr)


def request_camera_mode(cap, cfg, cv2):
    """Thử MJPG trước khi đặt độ phân giải/FPS; bước này cần thiết với một số máy quay USB.

    Thiết bị có thể từ chối các thiết lập. Luôn kiểm tra chế độ thực tế sau đó.
    """
    fourcc = str(cfg.get("fourcc", "") or "").upper()
    if fourcc:
        if len(fourcc) != 4 or not fourcc.isascii():
            raise ValueError("camera.fourcc phải gồm chính xác bốn ký tự ASCII.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["height"]))
    cap.set(cv2.CAP_PROP_FPS, int(cfg.get("target_fps", 30)))
    if cfg.get("buffer_size") is not None and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, int(cfg["buffer_size"]))


def actual_camera_mode(cap, cv2):
    def value(prop):
        try: return float(cap.get(getattr(cv2, prop)))
        except (AttributeError, TypeError, ValueError): return None
    mode = {
        "width": value("CAP_PROP_FRAME_WIDTH"),
        "height": value("CAP_PROP_FRAME_HEIGHT"),
        "fps_reported_by_driver": value("CAP_PROP_FPS"),
    }
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        mode["fourcc"] = ''.join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
    except (AttributeError, TypeError, ValueError):
        mode["fourcc"] = None
    try: mode["backend"] = cap.getBackendName()
    except Exception: mode["backend"] = None
    return mode


def can_retrieve_directshow_frames(cap, mode):
    if (mode.get("backend") == "DSHOW" and callable(getattr(cap, "grab", None))
            and callable(getattr(cap, "retrieve", None))):
        return True
    return False


def read_camera_frame(cap, directshow=False):
    if not directshow:
        return cap.read()
    # OpenCV read() có thể trả về ảnh đã cấp phát dù DirectShow
    # lấy ảnh bị lỗi. Kiểm tra cả hai kết quả trước khi nhận khung hình.
    return cap.retrieve() if cap.grab() else (False, None)


def frame_size_matches_request(image, cfg):
    """Ưu tiên kích thước điểm ảnh thực thay vì kích thước do trình điều khiển công bố.

    Máy quay có thể chấp nhận yêu cầu đổi chế độ nhưng vẫn xuất khung hình có
    kích thước khác. Kiểm tra nghiêm ngặt là tùy chọn để các cấu hình chẩn đoán cũ vẫn hoạt động.
    """
    if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
        return False
    return (int(image.shape[1]) == int(cfg["width"]) and
            int(image.shape[0]) == int(cfg["height"]))


def measured_frame_rate(timestamps):
    """Đo số khung hình máy quay thực nhận mỗi giây, không dùng CAP_PROP_FPS do trình điều khiển báo."""
    if len(timestamps) < 2:
        return None
    elapsed = float(timestamps[-1] - timestamps[0])
    return (len(timestamps) - 1) / elapsed if elapsed > 0 else None


def frame_health(image):
    """Ước lượng độ sáng nhanh trên ảnh thu nhỏ. Nhãn 'trống' chỉ là nghi vấn."""
    if image is None or not hasattr(image, "shape") or image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Khung hình màu từ máy quay cần có kích thước H x W x 3.")
    h, w = image.shape[:2]
    sample = image[::max(1,h//48), ::max(1,w//64), :3].astype(np.float32)
    if image.dtype == np.uint8 and sample.size:
        luma = cv2.transform(sample, _LUMA_BGR)
        avg, deviation = cv2.meanStdDev(luma)
        mean, std = float(avg[0, 0]), float(deviation[0, 0])
        if abs(mean - 4.0) > 0.0001 and abs(std - 4.0) > 0.0001:
            return _luma_status(mean, std)
    # Giữ nguyên cách làm tròn số thực hiện có ở ngưỡng khung hình tối.
    gray = 0.114 * sample[..., 0] + 0.587 * sample[..., 1] + 0.299 * sample[..., 2]
    return _luma_status(float(gray.mean()), float(gray.std()))


def _luma_status(mean, std):
    return {"mean_luma": round(mean,2), "std_luma": round(std,2),
            "suspected_blank_or_dark": bool(mean < 4.0 and std < 4.0)}


def recovery_camera_profiles(config):
    """Các chế độ dự phòng được sắp thứ tự cho một máy quay RGB.

    Máy quay đã mở và FPS do trình điều khiển công bố không đồng nghĩa ảnh nhận được dùng được.
    Chế độ người dùng chọn luôn được thử đầu tiên. Chỉ dò chỉ số thiết bị khác
    khi cấu hình cho phép rõ ràng.
    """
    original = dict(config)
    profiles = []
    seen = set()

    def add(device, backend, fourcc):
        candidate = dict(original, device=int(device), backend=backend, fourcc=fourcc)
        key = (candidate['device'], candidate['backend'], candidate['fourcc'],
               candidate['width'], candidate['height'], candidate.get('target_fps', 30))
        if key not in seen:
            seen.add(key)
            profiles.append(candidate)

    device = int(original.get('device', 0))
    backend = original.get('backend', 'auto')
    fourcc = original.get('fourcc', '')
    add(device, backend, fourcc)
    if not original.get('auto_recover', False):
        return profiles

    # Một số trình điều khiển Windows từ chối thương lượng MJPG được yêu cầu.
    # Thử chế độ không nén khác, cơ chế kết nối khác, cuối cùng mới thử các chỉ số USB khác.
    if backend in ('dshow', 'msmf', 'auto'):
        add(device, 'dshow', 'YUY2')
        add(device, 'msmf', 'MJPG')
        add(device, 'msmf', 'YUY2')
        add(device, 'dshow', '')
        add(device, 'msmf', '')
    for other in original.get('fallback_devices', [1, 2]):
        other = int(other)
        if other == device or other < 0:
            continue
        add(other, backend, fourcc)
        if backend in ('dshow', 'msmf', 'auto'):
            add(other, 'dshow', 'YUY2')
            add(other, 'msmf', 'MJPG')
            add(other, 'msmf', 'YUY2')
            add(other, 'dshow', '')
            add(other, 'msmf', '')
    return profiles


def camera_mode_mismatch(requested, actual):
    """Trình điều khiển có thể báo sai width/height/fourcc; thông tin này chỉ để tham khảo."""
    if not actual:
        return False
    for key in ('width', 'height'):
        value = actual.get(key)
        if value and abs(float(value) - float(requested[key])) >= 1:
            return True
    return False

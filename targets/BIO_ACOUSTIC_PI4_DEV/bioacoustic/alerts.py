"""Âm báo trạng thái thiết bị có thể kiểm tra tự động.

Đây là thông báo trạng thái hệ thống, KHÔNG phải phân loại nguy cơ giao thông.
Các âm này vẫn phải nghe được ngay cả khi YOLO không phát hiện vật thể.
"""
import numpy as np

# sự kiện: (thời điểm bắt đầu tính bằng giây, tần số Hz, thời lượng giây)
PATTERNS = {
    "BOOT": ((0.00, 600, .16),),
    "READY": ((0.00, 600, .12), (.20, 880, .16)),
    "CAMERA_MISSING": ((0.00, 330, .14), (.24, 330, .14), (.48, 330, .14)),
    "CAMERA_DARK": ((0.00, 440, .17), (.30, 330, .24)),
    "CAMERA_SLOW": ((0.00, 350, .12), (.22, 350, .12), (.44, 250, .24)),
    "DETECTOR_STALE": ((0.00, 520, .16), (.26, 280, .20)),
    "DEPTH_STALE": ((0.00, 390, .16), (.25, 390, .16), (.50, 550, .18)),
}


def status_earcon(state, start_sample, n, sample_rate, level=0.11):
    """Tạo âm báo hệ thống hai kênh có âm lượng giới hạn, không gây tiếng lách cách."""
    if state not in PATTERNS:
        raise ValueError("Loại cảnh báo không xác định: " + str(state))
    if not 0 <= level <= .2:
        raise ValueError("Mức âm báo phải nằm trong khoảng 0 đến 0,2.")
    if n <= 0 or sample_rate < 8000:
        raise ValueError("Tham số bộ đệm âm thanh không hợp lệ.")
    t = (np.arange(n, dtype=np.float64) + start_sample) / sample_rate
    signal = np.zeros(n, dtype=np.float64)
    for start, freq, duration in PATTERNS[state]:
        elapsed = t - start
        mask = (elapsed >= 0) & (elapsed < duration)
    # Dùng bao Hann làm mượt để không phát tiếng lách cách lúc bắt đầu hoặc kết thúc.
        e = np.clip(elapsed / duration, 0, 1)
        signal += mask * np.sin(2 * np.pi * freq * elapsed) * np.sin(np.pi * e) ** 2
    signal = np.clip(signal * level, -0.2, 0.2)
    return np.column_stack((signal, signal)).astype(np.float32)


class HealthState:
    """Máy trạng thái thu hình/nhận diện và theo dõi tình trạng thiết bị hỗ trợ."""

    def __init__(self, stale_after_s=1.0, dark_after_s=2.0):
        self.stale_after_s = float(stale_after_s)
        self.dark_after_s = float(dark_after_s)
        self.dark_since = None
        self.current = "BOOT"

    def update(self, now, last_frame_at, last_detection_at, dark=False, slow=False):
        if last_frame_at is None or now - last_frame_at > self.stale_after_s:
            state = "CAMERA_MISSING"
            self.dark_since = None
        elif dark:
            if self.dark_since is None:
                self.dark_since = now
            state = "CAMERA_DARK" if now - self.dark_since >= self.dark_after_s else self.current
            if state == "CAMERA_MISSING":
                state = "BOOT"
        elif slow:
            self.dark_since = None
            state = "CAMERA_SLOW"
        else:
            self.dark_since = None
            state = "DETECTOR_STALE" if (last_detection_at is None or
                     now - last_detection_at > self.stale_after_s) else "READY"
        changed = state != self.current
        self.current = state
        return state, changed

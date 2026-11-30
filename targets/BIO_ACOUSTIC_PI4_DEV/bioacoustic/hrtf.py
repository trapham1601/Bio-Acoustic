"""Bộ đọc tệp SOFA SimpleFreeFieldHRIR đi kèm, có nội suy bộ lọc.

Phép nội suy là xấp xỉ kỹ thuật; khả năng định vị chủ quan bằng âm thanh chưa được kiểm định.
"""
from pathlib import Path
import numpy as np

class SofaHRTF:
    def __init__(self, path, output_rate=48000, elevation_deg=0.0,
                 azimuth_sign=1.0, output_gain=1.0):
        import h5py
        from scipy.signal import resample_poly
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Thiếu tệp SOFA: {p}")
        with h5py.File(p, "r") as h:
            for name in ("Data.IR", "Data.SamplingRate", "SourcePosition"):
                if name not in h:
                    raise ValueError(f"Thiếu trường {name} trong SOFA")
            ir = np.asarray(h["Data.IR"], dtype=np.float32)
            sr = np.asarray(h["Data.SamplingRate"]).reshape(-1)
            pos = np.asarray(h["SourcePosition"])
            typ = h["SourcePosition"].attrs.get("Type", "spherical")
            units = h["SourcePosition"].attrs.get("Units", "degree, degree, metre")
        def decoded(x):
            return x.decode(errors="replace") if isinstance(x, bytes) else str(x)
        self.coordinate_type = decoded(typ)
        self.coordinate_units = decoded(units)
        if self.coordinate_type.lower() != "spherical":
            raise ValueError(f"Chỉ hỗ trợ tọa độ cầu: {self.coordinate_type}")
        if ir.ndim != 3 or ir.shape[1] != 2:
            raise ValueError(f"Cần Data.IR [vị trí, 2 tai, mẫu], nhận được {ir.shape}")
        if pos.ndim != 2 or pos.shape[0] != ir.shape[0] or pos.shape[1] < 2:
            raise ValueError(f"SOFA positions/IR incompatible: {pos.shape} vs {ir.shape}")
        if not np.isfinite(ir).all() or not np.isfinite(pos).all() or len(sr) < 1:
            raise ValueError("Tệp SOFA chứa giá trị không hợp lệ.")
        source_rate = int(round(float(sr[0])))
        target_rate = int(output_rate)
        if source_rate < 1000 or target_rate < 1000:
            raise ValueError("Tần số lấy mẫu SOFA không hợp lệ.")
        if source_rate != target_rate:
            from math import gcd
            factor = gcd(source_rate, target_rate)
            ir = resample_poly(ir, target_rate // factor, source_rate // factor, axis=-1)
    # Chỉ dùng một hệ số âm lượng chung để giữ lại chênh lệch mức âm giữa hai tai.
        # IR HRTF SOFA có biên độ nhỏ; việc này KHÔNG chuẩn hóa riêng từng tai
        # riêng rẽ vì sẽ làm mất cảm nhận phương hướng.
        self.output_gain=float(output_gain)
        if not np.isfinite(self.output_gain) or not 0.1<=self.output_gain<=40:
            raise ValueError('hrtf.output_gain phải nằm trong khoảng [0,1; 40].')
        self.ir = np.asarray(ir, dtype=np.float32) * self.output_gain
        self.az = ((pos[:, 0] * float(azimuth_sign) + 180) % 360) - 180
        self.el = pos[:, 1]
        self.sample_rate = target_rate
        self.elevation = float(elevation_deg)

    def filters(self, azimuth_deg, elevation_deg=None, neighbours=3):
        el = self.elevation if elevation_deg is None else float(elevation_deg)
        a = float(azimuth_deg)
        da = np.abs((self.az-a+180) % 360 - 180)
        distance = np.hypot(da, (self.el - el))
        if not np.isfinite(distance).all():
            raise ValueError("Góc phương vị/cao độ được yêu cầu không hợp lệ.")
        k = max(1, min(int(neighbours), len(distance)))
        idx = np.argpartition(distance, k-1)[:k]
        if min(distance[idx]) <= 1e-8:
            idx = np.array([int(idx[np.argmin(distance[idx])])])
            weights = np.array([1.0])
        else:
            weights = 1 / np.maximum(distance[idx], 0.25)**2
            weights /= weights.sum()
        filt = np.tensordot(weights, self.ir[idx], axes=(0,0))
        return np.asarray(filt[0], dtype=np.float32), np.asarray(filt[1], dtype=np.float32)

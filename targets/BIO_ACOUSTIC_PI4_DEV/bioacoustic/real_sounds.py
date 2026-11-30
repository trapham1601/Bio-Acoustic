"""Phát bản ghi có giấy phép theo từng nguồn, lặp theo đối tượng, không dùng tiếng bíp tổng hợp.

Âm thanh là dấu hiệu nhân tạo gắn với *lớp được máy quay nhận diện*; mã này không
khẳng định đó là âm thanh thực tế của vật thể. Không dùng âm thanh này để dẫn đường.
"""
import json
from pathlib import Path
from math import gcd
import numpy as np
from scipy.signal import resample_poly

# Âm thanh biểu trưng đã ghi, được chọn theo các lớp vật thể nhận diện.
SOUND_FILES = {
    'car': 'car_engine.wav',
    'bus': 'bus_engine.wav',
    'motorcycle': 'motorcycle_engine.wav',
    'person': 'footsteps.wav',
    'bicycle': 'bicycle_bell.wav',
    'dog': 'dog_bark.wav',
    'cat': 'cat_meow.wav',
    'fan': 'fan_wind.wav',
    'refrigerator': 'refrigerator_hum.wav',
    'bottle': 'bottle_rattle.wav',
    'shoe rack': 'wood_knock.wav',
    'shelf': 'wood_knock.wav',
    'bookcase': 'wood_knock.wav',
    'cabinet': 'wood_knock.wav',
    'table': 'wood_knock.wav',
    'car horn': 'car_horn.wav',
    'truck': 'bus_engine.wav',
    'vehicle': 'car_engine.wav',
    'warning contact': 'wood_knock.wav',
}
GAP_SECONDS = {
    'person': 2.5, 'car': 2.0, 'vehicle': 2.0, 'truck': 2.5, 'bus': 2.5,
    'motorcycle': 2.0, 'bicycle': 3.5, 'dog': 3.5, 'cat': 3.5,
    'fan': 2.5, 'refrigerator': 4.0, 'bottle': 6.0, 'shoe rack': 5.0, 'shelf': 5.0, 'bookcase': 5.0,
    'cabinet': 5.0, 'table': 5.0, 'car horn': 12.0,
}
TRACKING_DEFAULT_GAP_SECONDS = 2.2
TRACKING_GAP_SECONDS = {
    'person': 1.2, 'car': 1.5, 'vehicle': 1.5, 'truck': 1.8, 'bus': 1.8,
    'motorcycle': 1.5, 'bicycle': 1.8, 'dog': 2.5, 'cat': 2.5,
    'fan': 1.8, 'refrigerator': 2.5, 'bottle': 2.3,
    'shoe rack': 2.5, 'shelf': 2.5, 'bookcase': 2.5, 'cabinet': 2.5,
    'table': 2.5, 'car horn': 8.0, 'doorbell': 6.0,
    'electric kettle': 2.2, 'vacuum cleaner': 1.8, 'washing machine': 2.2,
}
CLIP_SECONDS = {
    'person': 2.6, 'car': 4.0, 'vehicle': 4.0, 'truck': 4.0, 'bus': 4.0,
    'motorcycle': 3.0, 'fan': 3.0, 'refrigerator': 3.0, 'bottle': .65, 'shoe rack': .8, 'shelf': .8,
    'bookcase': .8, 'cabinet': .8, 'table': .8, 'car horn': .7,
}



def read_recording_catalog(folder):
    catalog = {}
    for path in sorted(Path(folder).glob("catalog_*.json")):
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        for entry in document["recordings"]:
            label = entry["label"]
            name = entry["filename"]
            if label in catalog:
                raise ValueError(f"Nhãn bản thu bị trùng trong danh mục: {label!r}")
            if Path(name).name != name or not name.casefold().endswith(".wav"):
                raise ValueError(f"Tên tệp bản thu không hợp lệ cho {label!r}: {name!r}")
            catalog[label] = entry
    return catalog


class RealSoundLibrary:
    """Nạp bản thu mono khi khởi động, ngoài callback âm thanh thời gian thực."""
    def __init__(self, folder, target_rate=48000, required=('car', 'person', 'bicycle', 'dog', 'cat', 'motorcycle')):
        import soundfile as sf
        self.target_rate = int(target_rate)
        self.recordings = {}
        self.onsets = {}
        root = Path(folder)
        self.catalog_metadata = read_recording_catalog(root)
        paths = {label: root / filename for label, filename in SOUND_FILES.items()}
        paths.update({
            label: root / "catalog" / entry["filename"]
            for label, entry in self.catalog_metadata.items()
        })
        for label, path in paths.items():
            if not path.is_file():
                if label in self.catalog_metadata:
                    raise FileNotFoundError(f"Thiếu bản thu trong danh mục cho {label!r}: {path}")
                continue
            data, rate = sf.read(str(path), dtype='float32', always_2d=True)
            if data.ndim != 2 or not data.size or not np.isfinite(data).all() or rate < 4000:
                raise ValueError(f'Bản thu âm không hợp lệ: {path}')
            mono = np.mean(data, axis=1).astype(np.float32)
            if rate != self.target_rate:
                factor = gcd(int(rate), self.target_rate)
                mono = resample_poly(mono, self.target_rate//factor, int(rate)//factor).astype(np.float32)
            if len(mono) < 400 or np.max(np.abs(mono)) < 1e-5:
                raise ValueError(f'Bản thu âm rỗng hoặc im lặng: {path}')
            # Rút ngắn đoạn âm thanh môi trường quá dài để giới hạn bộ nhớ và thời lượng lặp.
            mono = mono[:round(self.target_rate * CLIP_SECONDS.get(label, 12))]
            peak = float(np.max(np.abs(mono)))
            mono = (mono / max(peak, .1) * .6).astype(np.float32)
            # Ranh giới chuyển tiếp mềm tránh gián đoạn khi lặp bản thu.
            fade = min(len(mono)//6, int(self.target_rate*0.03))
            if fade:
                mono[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
                mono[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            self.recordings[label] = mono
            self.onsets[label] = self._onset_bounds(mono)
        missing = sorted(set(required) - set(self.recordings))
        if missing:
            raise FileNotFoundError(
                f'Chưa cài bản ghi âm cho các nhóm {missing}. '
                'Chạy INSTALL_GPU_AND_SOUNDS.cmd khi có Internet. '
                'Không tự động thay bằng tiếng bíp.')

    def _onset_bounds(self, samples):
        # Bỏ đoạn mở đầu yên lặng nhưng giữ lại vài mili giây trước tiếng phát sinh chính.
        window = max(1, round(self.target_rate * .006))
        count = len(samples) // window
        if count:
            peaks = np.max(np.abs(samples[:count * window].reshape(count, window)), axis=1)
            audible = np.flatnonzero(peaks >= max(float(peaks.max()) * .07, .0002))
            if audible.size:
                start = max(0, (int(audible[0]) - 1) * window)
                return start, min(len(samples) - start, round(1.2 * self.target_rate))
        return 0, min(len(samples), round(1.2 * self.target_rate))

    def one_shot_length(self, label):
        return self.onsets[label][1]

    def one_shot(self, label, position, length):
        start, clip_length = self.onsets[label]
        out = np.zeros(length, dtype=np.float32)
        available = min(length, clip_length - position)
        if available <= 0:
            return out
        offset = start + position
        out[:available] = self.recordings[label][offset:offset + available]
        fade = min(round(self.target_rate * .025), clip_length // 3)
        if fade:
            remaining = clip_length - 1 - position - np.arange(available)
            out[:available] *= np.minimum(1, remaining / fade)
        if label in ("car", "vehicle") and "car horn" in self.onsets:
            # Động cơ phát mô phỏng báo vật thể trước. Tiếp theo là một tiếng còi thật ở âm lượng nhỏ.
            horn_start, horn_count = self.onsets["car horn"]
            horn_offset = round(self.target_rate * .62)
            first = max(0, horn_offset - position)
            last = min(available, horn_offset + horn_count - position)
            if last > first:
                offset = horn_start + position + first - horn_offset
                taper = np.clip((clip_length - position - 1 - np.arange(first, last))
                                / max(fade, 1), 0, 1)
                out[first:last] += .32 * self.recordings["car horn"][offset:offset + last - first] * taper
        return out

    def available(self):
        return sorted(self.recordings)

    def notification(self, position, length, starts=(0.0,)):
        """Mẫu tiếp xúc ngắn đã ghi dùng cho cảnh báo thiết bị và vật cản."""
        sample = self.recordings.get('warning contact')
        if sample is None:
            return np.zeros(length, dtype=np.float32)
        length_samples = min(len(sample), round(self.target_rate * .18))
        out = np.zeros(length, dtype=np.float32)
        for start in starts:
            index = np.arange(length, dtype=np.int64) + int(position) - round(start * self.target_rate)
            valid = (index >= 0) & (index < length_samples)
            out[valid] += sample[index[valid]]
        return out

    def source(self, class_name, position, length, gap_seconds=None, start_offset=0):
        """Lấy mẫu âm thanh mono float32 liên tục, chèn khoảng lặng giữa các đoạn động vật hoặc chuông."""
        a = self.recordings.get(class_name)
        if a is None:
            return np.zeros(length, dtype=np.float32)
        start = min(len(a) - 1, max(0, int(start_offset)))
        segment_length = len(a) - start
        gap = GAP_SECONDS.get(class_name, 0) if gap_seconds is None else gap_seconds
        silence = round(max(0.0, float(gap))*self.target_rate)
        period = segment_length + silence
        ix = (np.arange(length, dtype=np.int64)+int(position))%period
        valid = ix < segment_length
        out = np.zeros(length, dtype=np.float32)
        out[valid] = a[start + ix[valid]]
        if class_name in ('car', 'bus', 'truck', 'vehicle') and 'car horn' in self.recordings:
            # Thỉnh thoảng phát tiếng còi đã thu để nhận diện âm thanh xe, cách nhau lâu.
            horn = self.recordings['car horn']
            horn_index = (np.arange(length, dtype=np.int64) + int(position)) % (24 * self.target_rate)
            horn_index -= 7 * self.target_rate
            active = (horn_index >= 0) & (horn_index < len(horn))
            out[active] += .45 * horn[horn_index[active]]
        return out

    def tracking_source(self, class_name, position, length):
        """Lặp bản thu vật thể căn theo thời điểm phát âm, xen khoảng nghỉ nhỏ để bám theo."""
        return self.source(class_name, position, length,
                           TRACKING_GAP_SECONDS.get(class_name, TRACKING_DEFAULT_GAP_SECONDS),
                           self.onsets.get(class_name, (0, 0))[0])

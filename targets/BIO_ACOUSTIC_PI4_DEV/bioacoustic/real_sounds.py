"""Licensed recording playback with per-source looping, no synthetic class beeps.

An audio icon is an artificial cue for a *visually detected class*: this code
never claims it is the live noise of that physical object. Do not use for navigation.
"""
import json
from pathlib import Path
from math import gcd
import numpy as np
from scipy.signal import resample_poly

# Recorded auditory icons selected for recognized object classes.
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
                raise ValueError(f"Duplicate recording catalog label: {label!r}")
            if Path(name).name != name or not name.casefold().endswith(".wav"):
                raise ValueError(f"Invalid recording filename for {label!r}: {name!r}")
            catalog[label] = entry
    return catalog


class RealSoundLibrary:
    """Load mono recordings at startup, outside the real-time audio callback."""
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
                    raise FileNotFoundError(f"Catalog recording for {label!r} is missing: {path}")
                continue
            data, rate = sf.read(str(path), dtype='float32', always_2d=True)
            if data.ndim != 2 or not data.size or not np.isfinite(data).all() or rate < 4000:
                raise ValueError(f'Invalid recorded sound: {path}')
            mono = np.mean(data, axis=1).astype(np.float32)
            if rate != self.target_rate:
                factor = gcd(int(rate), self.target_rate)
                mono = resample_poly(mono, self.target_rate//factor, int(rate)//factor).astype(np.float32)
            if len(mono) < 400 or np.max(np.abs(mono)) < 1e-5:
                raise ValueError(f'Empty or silent recorded sound: {path}')
            # Shorten very long ambient clips to bounded memory and loop duration.
            mono = mono[:round(self.target_rate * CLIP_SECONDS.get(label, 12))]
            peak = float(np.max(np.abs(mono)))
            mono = (mono / max(peak, .1) * .6).astype(np.float32)
            # A soft boundary prevents discontinuity when looping a recording.
            fade = min(len(mono)//6, int(self.target_rate*0.03))
            if fade:
                mono[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
                mono[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            self.recordings[label] = mono
            self.onsets[label] = self._onset_bounds(mono)
        missing = sorted(set(required) - set(self.recordings))
        if missing:
            raise FileNotFoundError(
                f'Chua cai ban ghi am cho cac nhom {missing}. '
                'Chay INSTALL_GPU_AND_SOUNDS.cmd khi co Internet. '
                'Khong tu dong thay bang tieng bip.')

    def _onset_bounds(self, samples):
        # Skip quiet lead-in while keeping a few milliseconds before the actual attack.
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
            # The engine identifies the object first. A quiet real horn follows once.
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
        """Short recorded contact pattern for device and obstruction alerts."""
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
        """Get continuous mono float32 samples; quiet gaps between animal/bell clips."""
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
            # Occasional recorded horn identifies the vehicle icon, with long gaps.
            horn = self.recordings['car horn']
            horn_index = (np.arange(length, dtype=np.int64) + int(position)) % (24 * self.target_rate)
            horn_index -= 7 * self.target_rate
            active = (horn_index >= 0) & (horn_index < len(horn))
            out[active] += .45 * horn[horn_index[active]]
        return out

    def tracking_source(self, class_name, position, length):
        """Repeat an onset-aligned object recording with a quiet tracking gap."""
        return self.source(class_name, position, length,
                           TRACKING_GAP_SECONDS.get(class_name, TRACKING_DEFAULT_GAP_SECONDS),
                           self.onsets.get(class_name, (0, 0))[0])

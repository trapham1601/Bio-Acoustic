"""Tùy chọn nhận diện sự kiện âm thanh môi trường bằng YAMNet với tần suất thấp.

Mô-đun này chỉ phân loại âm thanh từ micrô, không nhận diện
vật thể phát ra âm thanh hay hướng nguồn âm; âm thanh thu được không bao giờ ghi xuống đĩa.
"""
from collections import deque
from dataclasses import dataclass
from math import gcd
from pathlib import Path
import queue
import threading
import time

import numpy as np


MODEL_RATE = 16000
MODEL_SAMPLES = int(MODEL_RATE * 0.96)
FRAME_LENGTH = 400
FRAME_STEP = 160
FFT_LENGTH = 512
MEL_BANDS = 64
CLASS_COUNT = 521


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def yamnet_log_mel(waveform, sample_rate):
    """Tạo một khối log-mel YAMNet `[1, 1, 96, 64]` từ âm thanh PCM của micrô."""
    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if sample_rate <= 0 or audio.size == 0:
        raise ValueError("Cần cửa sổ âm thanh và tần số lấy mẫu lớn hơn 0.")
    if not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, copy=False)
    if sample_rate != MODEL_RATE:
        from scipy.signal import resample_poly
        divisor = gcd(int(sample_rate), MODEL_RATE)
        audio = resample_poly(audio, MODEL_RATE // divisor, int(sample_rate) // divisor).astype(np.float32)
    if audio.size > MODEL_SAMPLES:
        audio = audio[-MODEL_SAMPLES:]
    elif audio.size < MODEL_SAMPLES:
        audio = np.pad(audio, (0, MODEL_SAMPLES - audio.size))

    # YAMNet đệm khung STFT cuối: một đoạn 0,96 giây, 16 kHz có
    # ceil(15360 / 160) == 96 bước, không phải 97.
    frame_count = (MODEL_SAMPLES + FRAME_STEP - 1) // FRAME_STEP
    starts = np.arange(frame_count, dtype=np.int64) * FRAME_STEP
    needed = int(starts[-1] + FRAME_LENGTH)
    if audio.size < needed:
        audio = np.pad(audio, (0, needed - audio.size))
    offsets = np.arange(FRAME_LENGTH, dtype=np.int64)
    frames = audio[starts[:, None] + offsets[None, :]]
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(FRAME_LENGTH) / FRAME_LENGTH)).astype(np.float32)
    spectrum = np.fft.rfft(frames * window[None, :], n=FFT_LENGTH, axis=1)
    power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag).astype(np.float32)

    frequencies = np.fft.rfftfreq(FFT_LENGTH, d=1.0 / MODEL_RATE)
    mel_edges = _mel_to_hz(np.linspace(_hz_to_mel(125.0), _hz_to_mel(7500.0), MEL_BANDS + 2))
    lower = mel_edges[:-2][None, :]
    center = mel_edges[1:-1][None, :]
    upper = mel_edges[2:][None, :]
    freq = frequencies[:, None]
    rising = (freq - lower) / np.maximum(center - lower, 1e-12)
    falling = (upper - freq) / np.maximum(upper - center, 1e-12)
    weights = np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)
    mel = power @ weights
    features = np.log(np.maximum(mel, 0.0) + 0.001).astype(np.float32)
    if features.shape != (96, MEL_BANDS):
        raise ValueError(f"Kích thước đặc trưng YAMNet không như dự kiến: {features.shape}")
    return features[None, None, :, :]


class YamnetEventClassifier:
    def __init__(self, model_path, labels_path, *, intra_op_threads=1, session=None):
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.external_weights = self.model_path.with_name("yamnet.data")
        if not self.model_path.is_file() or not self.labels_path.is_file() or not self.external_weights.is_file():
            raise FileNotFoundError("Phải cài đủ YAMNet ONNX, trọng số yamnet.data đặt cạnh và labels.txt.")
        self.labels = tuple(line.strip() for line in self.labels_path.read_text(encoding="utf-8-sig").splitlines()
                            if line.strip())
        if len(self.labels) != CLASS_COUNT:
            raise ValueError(f"YAMNet cần {CLASS_COUNT} nhãn, nhưng chỉ tìm thấy {len(self.labels)}")
        if session is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, int(intra_op_threads))
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        self.session = session
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"YAMNet phải có một đầu vào, nhưng tìm thấy {len(inputs)}")
        self.input_name = inputs[0].name
        shape = tuple(inputs[0].shape)
        expected = (1, 1, 96, 64)
        if len(shape) != 4 or any(isinstance(value, int) and value != want
                                  for value, want in zip(shape, expected)):
            raise ValueError(f"Đầu vào YAMNet ONNX phải có dạng {expected}, got {shape}")
        self.provider = self.session.get_providers()[0]

    def predict(self, waveform, sample_rate):
        patch = yamnet_log_mel(waveform, sample_rate)
        raw = np.asarray(self.session.run(None, {self.input_name: patch})[0], dtype=np.float32).reshape(-1)
        if raw.size != CLASS_COUNT or not np.all(np.isfinite(raw)):
            raise ValueError(f"YAMNet trả về vector điểm có kích thước không hợp lệ {raw.size}")
        return np.clip(raw, 0.0, 1.0)


@dataclass(frozen=True)
class AudioEvent:
    event_id: str
    label: str
    phrase_vi: str
    confidence: float
    observed_at: float


class AudioEventMonitor:
    """Thu âm bằng micrô với bộ nhớ giới hạn và giám sát sự kiện trên luồng xử lý riêng."""
    def __init__(self, model_path, labels_path, rules, on_event, *, device=None,
                 sample_rate=48000, analysis_interval_s=0.48, window_s=0.96,
                 cooldown_s=8.0, min_event_gap_s=1.5, intra_op_threads=1,
                 sounddevice_module=None, classifier=None):
        if sample_rate != 0 and (sample_rate < MODEL_RATE or sample_rate > 96000):
            raise ValueError("sample_rate của micrô phải là 0 (dùng mặc định thiết bị) hoặc từ 16000 đến 96000 Hz.")
        if not 0.25 <= analysis_interval_s <= 2.0 or not 0.96 <= window_s <= 2.0:
            raise ValueError("Cửa sổ hoặc khoảng phân tích micrô không hợp lệ.")
        if cooldown_s < 1 or min_event_gap_s < 0:
            raise ValueError("Thời gian chờ giữa các sự kiện micrô không hợp lệ.")
        self.classifier = classifier or YamnetEventClassifier(
            model_path, labels_path, intra_op_threads=intra_op_threads)
        self.rules = self._prepare_rules(rules, self.classifier.labels, cooldown_s)
        if not self.rules:
            raise ValueError("Cần ít nhất một quy tắc sự kiện micrô.")
        self.on_event = on_event
        self.device = device
        self.sample_rate = int(sample_rate)
        self._use_device_rate = self.sample_rate == 0
        self.analysis_interval_s = float(analysis_interval_s)
        self.window_s = float(window_s)
        self.window_samples = int(round(self.sample_rate * self.window_s))
        self.min_event_gap_s = float(min_event_gap_s)
        self.sounddevice_module = sounddevice_module
        self.stream = None
        self.thread = None
        self.stop_flag = threading.Event()
        self.chunks = queue.Queue(maxsize=32)
        self.recent = deque()
        self.recent_samples = 0
        self.started = False
        self.error = None
        self.callback_status = None
        self.processed_windows = 0
        self.emitted_events = 0
        self.dropped_chunks = 0
        self.last_event = None
        self.last_event_at = None
        self._states = {rule["id"]: {"hits": 0, "below": 0, "active": False,
                                     "last_emitted": float("-inf")} for rule in self.rules}

    @staticmethod
    def _prepare_rules(rules, labels, default_cooldown):
        index_by_name = {name.casefold(): index for index, name in enumerate(labels)}
        prepared = []
        seen = set()
        for rule in rules:
            event_id = str(rule.get("id", "")).strip()
            model_labels = rule.get("labels", [])
            if not event_id or event_id in seen or not isinstance(model_labels, list) or not model_labels:
                raise ValueError("Mỗi quy tắc micrô cần mã định danh riêng và ít nhất một nhãn mô hình.")
            seen.add(event_id)
            try:
                indices = tuple(index_by_name[str(name).casefold()] for name in model_labels)
            except KeyError as exc:
                raise ValueError(f"Không tìm thấy nhãn YAMNet trong labels.txt: {exc.args[0]}") from exc
            threshold = float(rule.get("threshold", 0.55))
            confirm = int(rule.get("confirm_windows", 2))
            cooldown = float(rule.get("cooldown_s", default_cooldown))
            phrase = str(rule.get("phrase_vi", "")).strip()
            if not 0 < threshold <= 1 or confirm < 1 or cooldown < 1 or not phrase:
                raise ValueError(f"Quy tắc sự kiện micrô không hợp lệ: {event_id}")
            prepared.append({"id": event_id, "label": str(rule.get("label", event_id)),
                             "phrase_vi": phrase, "indices": indices,
                             "threshold": threshold, "confirm_windows": confirm,
                             "cooldown_s": cooldown})
        return tuple(prepared)

    def start(self):
        if self.started:
            return
        sd = self.sounddevice_module
        if sd is None:
            import sounddevice as sd
        self.sounddevice_module = sd
        if self._use_device_rate:
            selected = self.device
            if selected is None:
                default_devices = sd.default.device
                selected = default_devices[0] if isinstance(default_devices, (tuple, list)) else default_devices
            if selected is None or (isinstance(selected, (int, np.integer)) and int(selected) < 0):
                raise RuntimeError("Chưa chọn micrô mặc định; hãy chọn bằng --list-audio-input-devices.")
            info = sd.query_devices(selected)
            self.sample_rate = int(round(float(info["default_samplerate"])))
            self.device = selected
            if not MODEL_RATE <= self.sample_rate <= 96000:
                raise RuntimeError(f"Tần số mặc định {self.sample_rate} Hz của micrô nằm ngoài phạm vi được hỗ trợ")
            self.window_samples = int(round(self.sample_rate * self.window_s))
        self.stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                     blocksize=max(256, self.sample_rate // 40), device=self.device,
                                     callback=self._audio_callback)
        self.stream.start()
        self.thread = threading.Thread(target=self._run, name="audio-event-yamnet", daemon=True)
        self.thread.start()
        self.started = True

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            self.callback_status = str(status)
        try:
            samples = np.asarray(indata[:, 0], dtype=np.float32).copy()
            self.chunks.put_nowait(samples)
        except queue.Full:
            try:
                self.chunks.get_nowait()
            except queue.Empty:
                pass
            self.dropped_chunks += 1
            try:
                self.chunks.put_nowait(samples)
            except queue.Full:
                self.dropped_chunks += 1

    def _remember(self, samples):
        self.recent.append(samples)
        self.recent_samples += samples.size
        while self.recent and self.recent_samples > self.window_samples:
            excess = self.recent_samples - self.window_samples
            first = self.recent[0]
            if first.size <= excess:
                self.recent.popleft()
                self.recent_samples -= first.size
            else:
                self.recent[0] = first[excess:]
                self.recent_samples -= excess

    def _gate(self, scores, now):
        rising = []
        for rule in self.rules:
            score = float(np.max(scores[list(rule["indices"])]))
            state = self._states[rule["id"]]
            if score >= rule["threshold"]:
                state["hits"] += 1
                state["below"] = 0
                if state["hits"] >= rule["confirm_windows"] and not state["active"]:
                    state["active"] = True
                    if now - state["last_emitted"] >= rule["cooldown_s"]:
                        rising.append((score, rule, state))
            else:
                state["hits"] = 0
                state["below"] += 1
                if state["below"] >= 2:
                    state["active"] = False
        if not rising or (self.last_event_at is not None and now - self.last_event_at < self.min_event_gap_s):
            return None
        score, rule, state = max(rising, key=lambda item: item[0])
        state["last_emitted"] = now
        self.last_event_at = now
        return AudioEvent(rule["id"], rule["label"], rule["phrase_vi"], score, now)

    def _run(self):
        next_inference = 0.0
        while not self.stop_flag.is_set():
            try:
                chunk = self.chunks.get(timeout=0.1)
            except queue.Empty:
                continue
            self._remember(chunk)
            now = time.monotonic()
            if self.recent_samples < self.window_samples or now < next_inference:
                continue
            window = np.concatenate(tuple(self.recent))[-self.window_samples:]
            next_inference = now + self.analysis_interval_s
            try:
                scores = self.classifier.predict(window, self.sample_rate)
                self.processed_windows += 1
                event = self._gate(scores, now)
                if event is not None:
                    self.last_event = event.event_id
                    self.emitted_events += 1
                    self.on_event(event)
            except Exception as exc:
                self.error = str(exc)
                self.request_stop()

    def request_stop(self):
        self.stop_flag.set()
        stream = self.stream
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass

    def close(self):
        self.request_stop()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=5.0)
        if self.stream is not None:
            try:
                self.stream.close()
            except Exception:
                pass
        self.started = False

    def diagnostics(self):
        return {"enabled": True, "started": self.started,
                "worker_alive": bool(self.thread and self.thread.is_alive()),
                "provider": self.classifier.provider,
                "sample_rate": self.sample_rate,
                "input_device": str(self.device) if self.device is not None else "default",
                "audio_persisted": False,
                "processed_windows": self.processed_windows,
                "emitted_events": self.emitted_events,
                "dropped_chunks": self.dropped_chunks,
                "last_event": self.last_event,
                "callback_status": self.callback_status,
                "error": self.error}

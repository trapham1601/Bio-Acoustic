"""Đọc tiếng Việt ngoại tuyến bằng Piper và trình thông dịch riêng của dự án."""
import base64
from contextlib import suppress
import hashlib
from io import BytesIO
import json
import math
import platform
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import wave


ROOT = Path(__file__).resolve().parents[1]
PIPER_PYTHON = (ROOT / ".venv-piper" / "Scripts" / "python.exe"
                if sys.platform == "win32" else ROOT / ".venv-piper" / "bin" / "python")
VOICE = ROOT / "models" / "vi_VN-vais1000-medium.onnx"
PHRASE_CACHE = ROOT / "assets" / "piper_phrase_cache"
MAX_CACHED_WAV_BYTES = 256 * 1024


def is_installed():
    return all(path.is_file() for path in (PIPER_PYTHON, VOICE, VOICE.with_suffix(".onnx.json")))


def _is_linux_arm64():
    return sys.platform == "linux" and platform.machine().lower() in ("aarch64", "arm64")


def has_phrase_cache():
    return _is_linux_arm64() and (PHRASE_CACHE / "manifest.json").is_file()


def startup_timeout_s():
    """Thời hạn sẵn sàng của tiến trình, có thêm thời gian cho ARM64 khởi động chậm."""
    return 90.0 if _is_linux_arm64() else 6.5


class PiperSpeech:
    """Giữ mô hình giọng đọc ONNX đã nạp và phát lời nói trên thiết bị âm thanh đã cấu hình."""

    playback = None
    _startup_deadline = None

    def __init__(self, device, sample_rate, volume, stop_flag, playback=None):
        self.device = device
        self.playback = playback
        self.sample_rate = int(sample_rate)
        self.volume = min(0.35, max(0.0, float(volume)))
        self.stop_flag = stop_flag
        self.process = None
        self.reader = None
        self.last_output_at = None
        if playback is None:
            import sounddevice as sd

            sd.check_output_settings(device=device, channels=2, dtype="float32",
                                     samplerate=self.sample_rate)
            self._start_process()
            self._wait_for_startup(float("inf"))

    def _start_process(self):
        if not is_installed():
            raise RuntimeError("Thiếu bộ chạy Piper tiếng Việt hoặc giọng đọc.")
        responses = queue.Queue()
        process = subprocess.Popen(
            [str(PIPER_PYTHON), "-I", "-u", str(Path(__file__).resolve()), str(VOICE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.responses, self.process = responses, process
        self._startup_deadline = time.monotonic() + startup_timeout_s()
        self.reader = threading.Thread(target=self._read_responses, args=(process, responses),
                                       name="piper-responses", daemon=True)
        try:
            self.reader.start()
        except Exception:
            self.close()
            raise

    def _wait_for_startup(self, play_before):
        startup_deadline = self._startup_deadline
        if startup_deadline is None:
            return True
        timeout = min(play_before, startup_deadline) - time.monotonic()
        try:
            ready = self._response(timeout, close_on_timeout=False)
            if ready.get("ready") != "vi_VN":
                raise RuntimeError("Piper không khởi tạo được giọng tiếng Việt đã cấu hình.")
        except TimeoutError:
            if time.monotonic() < startup_deadline:
                # Yêu cầu này đã cũ. Để tiến trình con tiếp tục làm nóng cho câu tiếp theo.
                return False
            self.close()
            raise
        except Exception:
            self.close()
            raise
        self._startup_deadline = None
        return True

    @staticmethod
    def _read_responses(process, responses):
        try:
            for line in process.stdout:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("Piper phải trả về một đối tượng.")
                responses.put(value)
        except (OSError, ValueError) as exc:
            responses.put({"error": str(exc), "stream_failed": True})
        finally:
            responses.put({"error": "Tiến trình Piper đã đóng luồng phản hồi.", "stream_failed": True})

    def _response(self, timeout, *, close_on_timeout=True):
        deadline = time.monotonic() + timeout
        while not self.stop_flag.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if close_on_timeout:
                    self.close()
                raise TimeoutError(f"Piper không phản hồi trong vòng {timeout:g} giây")
            try:
                response = self.responses.get(timeout=min(remaining, .15))
            except queue.Empty:
                continue
            if "error" in response:
                if response.get("stream_failed"):
                    self.close()
                raise RuntimeError(response["error"])
            return response
        raise RuntimeError("Luồng nền đọc lời đang dừng.")

    @staticmethod
    def _decode_pcm(wav):
        import numpy as np

        with wave.open(BytesIO(wav), "rb") as pcm:
            if pcm.getnchannels() != 1 or pcm.getsampwidth() != 2:
                raise ValueError("Piper phải trả về âm thanh PCM mono 16-bit.")
            source_rate = pcm.getframerate()
            frames = pcm.getnframes()
            payload = pcm.readframes(frames)
        if len(payload) != 2 * frames:
            raise ValueError("Dữ liệu PCM của Piper bị cắt cụt.")
        samples = np.frombuffer(payload, dtype="<i2")
        if samples.size == 0 or not np.any(samples):
            raise ValueError("Piper không tạo ra mẫu âm thanh lời nói nào.")
        return samples, source_rate

    def _cached_pcm(self, phrase):
        if not _is_linux_arm64():
            return None
        key = hashlib.sha256(phrase.encode("utf-8")).hexdigest()
        try:
            with (PHRASE_CACHE / f"{key}.wav").open("rb") as file:
                wav = file.read(MAX_CACHED_WAV_BYTES + 1)
            if len(wav) > MAX_CACHED_WAV_BYTES:
                raise ValueError("Câu lưu trong bộ nhớ đệm vượt quá giới hạn kích thước.")
            return self._decode_pcm(wav)
        except FileNotFoundError:
            return None
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            print("TTS_CACHE_REJECTED", key, str(exc), flush=True)
            return None

    def _request_wave(self, phrase, play_before):
        if time.monotonic() >= play_before or self.stop_flag.is_set():
            return None
        try:
            if self.process is None or self.process.poll() is not None:
                self.close()
                self._start_process()
            if not self._wait_for_startup(play_before):
                return None
            if time.monotonic() >= play_before or self.stop_flag.is_set():
                return None
            request = json.dumps(phrase).encode("ascii") + b"\n"
            self.process.stdin.write(request)
            self.process.stdin.flush()
            response = self._response(min(150.0 if _is_linux_arm64() else 8.0,
                                          play_before - time.monotonic()))
        except TimeoutError:
            if time.monotonic() >= play_before:
                return None
            raise
        except OSError:
            self.close()
            raise
        if time.monotonic() >= play_before or self.stop_flag.is_set():
            return None
        return base64.b64decode(response["wav"], validate=True)

    def speak(self, text):
        import numpy as np
        from scipy.signal import resample_poly

        play_before = getattr(text, "play_before", float("inf"))
        if time.monotonic() >= play_before or self.stop_flag.is_set():
            return False
        if self.volume == 0:
            raise RuntimeError("Mức âm lượng đầu ra giọng nói bằng 0.")
        phrase = str(text)
        pcm = self._cached_pcm(phrase)
        if pcm is None:
            wav = self._request_wave(phrase, play_before)
            if wav is None:
                return False
            pcm = self._decode_pcm(wav)
        samples, source_rate = pcm
        audio = samples.astype(np.float32) * (self.volume / 32768.0)
        if source_rate != self.sample_rate:
            common = math.gcd(self.sample_rate, source_rate)
            audio = resample_poly(audio, self.sample_rate // common, source_rate // common)
        stereo = np.repeat(audio[:, None], repeats=2, axis=1)
        if time.monotonic() >= play_before or self.stop_flag.is_set():
            return False
        if self.playback is not None:
            output_at = self.playback(stereo, play_before, self.stop_flag)
            if output_at is None:
                return False
            self.last_output_at = output_at
            return True

        import sounddevice as sd

        with sd.OutputStream(device=self.device, channels=2, samplerate=self.sample_rate,
                             dtype="float32") as stream:
            output_at = time.monotonic()
            if output_at >= play_before or self.stop_flag.is_set():
                return False
            self.last_output_at = output_at
            for start in range(0, len(stereo), 1024):
                if self.stop_flag.is_set():
                    return False
                if stream.write(stereo[start:start + 1024]):
                    raise RuntimeError("Luồng âm thanh giọng nói bị thiếu dữ liệu.")
        return True

    def close(self):
        process, reader = self.process, self.reader
        self.process, self.reader = None, None
        self._startup_deadline = None
        if process is None:
            return
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    process.kill()
                process.wait()
        with suppress(OSError):
            process.stdin.close()
        if reader is not None and reader.ident is not None:
            reader.join(timeout=0.5)
        if reader is None or not reader.is_alive():
            process.stdout.close()


def _serve(model_path):
    from piper.voice import PiperVoice

    config_path = Path(model_path).with_suffix(".onnx.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if _is_linux_arm64():
        import onnxruntime as ort
        from piper.config import PiperConfig

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(str(model_path), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        voice = PiperVoice(session=session, config=PiperConfig.from_dict(config))
    else:
        voice = PiperVoice.load(model_path, use_cuda=False)
    locale = config["language"]["code"]
    print(json.dumps({"ready": locale}), flush=True)
    for line in sys.stdin.buffer:
        try:
            text = json.loads(line)
            output = BytesIO()
            with wave.open(output, "wb") as pcm:
                voice.synthesize_wav(text, pcm)
            response = {"wav": base64.b64encode(output.getvalue()).decode("ascii")}
        except Exception as exc:
            response = {"error": str(exc)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    _serve(sys.argv[1])

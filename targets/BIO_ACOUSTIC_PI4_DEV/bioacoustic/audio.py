"""Âm thanh hai tai độc lập theo từng vật thể, dùng bản ghi thực và hàm phát an toàn.

Âm thanh tổng hợp biểu thị nhóm vật thể đã nhận diện; hệ thống không ghi âm
hoặc tái tạo âm thanh thật do vật thể phát ra. Âm thanh KHÔNG dùng để dẫn đường.
"""
from contextlib import suppress
from dataclasses import dataclass
import platform
import queue
import sys
import threading
import time
import numpy as np
from scipy.signal import fftconvolve, lfilter
from .alerts import PATTERNS, status_earcon
from .hazard_audio import VALID as HAZARD_STATES, DIRECTIONS as HAZARD_DIRECTIONS, warning_wave

# Mỗi nhóm ngữ nghĩa có âm sắc riêng; không khẳng định âm thanh giống ngoài đời.
CATEGORY_FREQ = {"person":590,"car":350,"bus":295,"truck":280,
                 "bicycle":760,"motorcycle":430,"dog":840,"cat":920,
                 "chair":510,"door":660,"traffic light":690}


def frequency_for_class(class_name):
    if class_name in CATEGORY_FREQ:
        return CATEGORY_FREQ[class_name]
    # Dùng ánh xạ ổn định, có thể chuyển giữa hệ thống thay vì hash() ngẫu nhiên theo từng tiến trình của Python.
    return 400 + (sum((i+1)*ord(ch) for i,ch in enumerate(class_name)) % 450)

@dataclass
class _Voice:
    track_id: int
    class_name: str
    azimuth_deg: float
    elevation_deg: float
    target_gain: float
    gain: float = 0.0
    sample_index: int = 0
    history: object = None
    filters: object = None
    filter_direction: tuple | None = None
    target_filters: object = None
    proximity_strength: float = 0.5
    apparent_motion: str = "UNKNOWN"
    lowpass_state: float = 0.0
    distance_band: str = "MID"

@dataclass
class _RecordingEncounter:
    first_seen: float
    last_seen: float
    played: bool = False


class SpatialAudioMixer:
    """Bộ kết xuất theo khối có thể kiểm tra ngoại tuyến; chuyển tiếp HRTF được làm mượt trong miền bộ lọc.

    Hàm này KHÔNG được gọi từ callback thiết bị. Mỗi mã theo dõi có một nguồn âm.
    """
    BAND_GAIN = {"NEAR":0.09, "MID":0.055, "FAR":0.030, "UNKNOWN":0.035}
    BAND_PRIORITY = {"NEAR":0,"MID":1,"FAR":2}

    def __init__(self, hrtf, max_sources=4, blocksize=1024, cue_period_s=1.5,
                 cue_duration_s=0.18, volume=0.7, sound_style="earcon",
                 real_sounds_dir=None, recording_gain=12.0, recording_mode="loop"):
        self.hrtf=hrtf
        self.blocksize=int(blocksize)
        self.max_sources=int(max_sources)
        self.period=max(1,int(cue_period_s*hrtf.sample_rate))
        self.duration=max(1,int(cue_duration_s*hrtf.sample_rate))
        self.volume=float(volume)
        self.sound_style=str(sound_style)
        self.recording_gain = float(recording_gain)
        if not np.isfinite(self.recording_gain) or not 0 < self.recording_gain <= 32:
            raise ValueError("recording_gain phải nằm trong khoảng (0, 32].")
        if self.sound_style not in ("earcon", "sonic_scene", "real_samples"):
            raise ValueError("sound_style phải là earcon, sonic_scene hoặc real_samples.")
        if recording_mode not in ("loop", "on_detection", "tracking"):
            raise ValueError("recording_mode phải là loop, on_detection hoặc tracking.")
        self.recording_mode = str(recording_mode)
        self.play_on_detection = self.sound_style == "real_samples" and recording_mode == "on_detection"
        self.track_sound_with_object = self.sound_style == "real_samples" and recording_mode == "tracking"
        self._recording_encounters = {}
        self.recording_starts = 0
        self.last_recording_class = None
        self.sound_library=None
        if self.sound_style=="real_samples":
            from .real_sounds import RealSoundLibrary
            self.sound_library=RealSoundLibrary(real_sounds_dir, hrtf.sample_rate)
        self.recorded_alerts = bool(self.sound_library is not None and
                                   'warning contact' in self.sound_library.recordings)
        self._voices={}
        self._lock=threading.Lock()
        self.rendered_blocks=0
        self.nonzero_rendered_blocks=0
        self._alert_state=None
        self._alert_started_at=0
        self._total_samples=0
        self.alert_transitions=0
        self._repeat_interval_s=6.0
        self._visual_hazard_started_at=0
        self._visual_hazard="UNCERTAIN"
        self._visual_hazard_direction="UNKNOWN"
        self.hazard_transitions=0
        self.hazard_nonzero_blocks=0
        if self.blocksize<128 or self.max_sources<1 or not 0 <= self.volume <= 1:
            raise ValueError("Cấu hình bộ trộn âm thanh không hợp lệ.")
        positions = np.arange(1, self.blocksize + 1)
        self._gain_ramps = {
            attack: 1 - np.exp(-positions / (attack * hrtf.sample_rate))
            for attack in (.008, .06)
        }
        self._filter_blend = 1 - np.exp(-self.blocksize / (.08 * hrtf.sample_rate))

    def update_scene(self, objects):
        """Cập nhật cảnh hiện tại. Không thao tác thiết bị âm thanh hay học máy tại đây."""
        candidates=[o for o in objects if o.status == "active"]
        if self.sound_library is not None:
            candidates = [obj for obj in candidates if obj.class_name in self.sound_library.recordings]
        candidates.sort(key=lambda o:(self.BAND_PRIORITY.get(o.distance_band,3),-o.confidence,o.track_id))
        with self._lock:
            selected = (self._select_one_shot_sources(candidates) if self.play_on_detection
                        else candidates[:self.max_sources])
            wanted=set()
            for obj in selected:
                tid=obj.track_id; wanted.add(tid)
                closeness=getattr(obj,'proximity_strength',None)
                # Không xem chỉ số ước lượng từ pixel là phép đo vật lý.
                closeness=0.5 if closeness is None else float(np.clip(closeness,0,1))
                target=self.BAND_GAIN.get(obj.distance_band,0.02) * self.volume
                if self.sound_style == 'real_samples':
                    target *= self.recording_gain
                target *= (0.82 + 0.35*closeness)
                if getattr(obj,'apparent_motion','UNKNOWN')=='APPARENT_CLOSER':
                    target *= 1.1
                if tid not in self._voices:
                    self._voices[tid]=_Voice(tid,obj.class_name,obj.azimuth_deg,obj.elevation_deg,target,
                                            proximity_strength=closeness,
                                            apparent_motion=getattr(obj,"apparent_motion","UNKNOWN"),
                                            distance_band=obj.distance_band)
                    if self.track_sound_with_object:
                        self.recording_starts += 1
                        self.last_recording_class = obj.class_name
                else:
                    voice=self._voices[tid]
                    if voice.class_name != obj.class_name and self.track_sound_with_object:
                        voice.sample_index = 0
                        voice.lowpass_state = 0.0
                        voice.history = None
                        self.recording_starts += 1
                        self.last_recording_class = obj.class_name
                    voice.class_name=obj.class_name
                    voice.azimuth_deg=obj.azimuth_deg
                    voice.elevation_deg=obj.elevation_deg
                    voice.target_gain=target
                    voice.proximity_strength=closeness
                    voice.apparent_motion=getattr(obj,"apparent_motion","UNKNOWN")
                    voice.distance_band=obj.distance_band
            for tid,v in self._voices.items():
                if tid not in wanted:
                    v.target_gain=0.0  # Giảm âm lượng dần thay vì cắt đột ngột.

    def _select_one_shot_sources(self, candidates):
        now = time.monotonic()
        rearm = 4.0
        fresh = 1.35
        encounters = self._recording_encounters
        for key, encounter in tuple(encounters.items()):
            if now - encounter.last_seen >= rearm:
                del encounters[key]
        pending = []
        continuing = []
        for obj in candidates:
            key = obj.track_id, obj.class_name
            state = encounters.get(key)
            if state is None:
                state = encounters[key] = _RecordingEncounter(now, now)
            state.last_seen = now
            voice = self._voices.get(obj.track_id)
            if voice is not None and voice.class_name == obj.class_name:
                continuing.append(obj)
            elif voice is None and not state.played and now - state.first_seen <= fresh:
                pending.append((obj, state))

        # Giữ âm báo đang phát ở đúng vị trí không gian trong lúc đoạn âm thanh ngắn vang lên.
        # Phát hiện mới có thể chờ ngắn để tới lượt nếu vật thể vẫn còn trong ảnh.
        free = max(0, self.max_sources - len(self._voices))
        started = pending[:free]
        for obj, state in started:
            state.played = True
            self.recording_starts += 1
            self.last_recording_class = obj.class_name
        return continuing + [obj for obj, _ in started]

    def set_health_state(self, new_state):
        """Chuyển kiểu thông báo dành cho người nhìn được và không nhìn được."""
        if new_state not in PATTERNS:
            raise ValueError("Trạng thái sức khỏe hệ thống không được hỗ trợ.")
        with self._lock:
            if self._alert_state != new_state:
                self._alert_state = new_state
                self._alert_started_at = self._total_samples
                self.alert_transitions += 1

    def set_visual_hazard(self, status, direction="UNKNOWN"):
        """Trạng thái cảnh báo liên tục độc lập, tách khỏi luồng TTS/YOLO."""
        if status not in HAZARD_STATES or direction not in HAZARD_DIRECTIONS:
            raise ValueError("Trạng thái nguy cơ thị giác không được hỗ trợ.")
        with self._lock:
            if (status,direction)!=(self._visual_hazard,self._visual_hazard_direction):
                self.hazard_transitions+=1
                if status != self._visual_hazard:
                    self._visual_hazard_started_at=self._total_samples
                self._visual_hazard=status
                self._visual_hazard_direction=direction

    def diagnostic(self):
        with self._lock:
            return {"active_track_ids":sorted(self._voices),
                    "nonzero_rendered_blocks":self.nonzero_rendered_blocks,
                    "rendered_blocks":self.rendered_blocks,
                    "health_state":self._alert_state,
                    "health_transitions":self.alert_transitions,
                    "visual_hazard":self._visual_hazard,
                    "hazard_direction":self._visual_hazard_direction,
                    "hazard_transitions":self.hazard_transitions,
                    "hazard_nonzero_blocks":self.hazard_nonzero_blocks,
                    "recorded_alerts": self.recorded_alerts,
                    "recording_gain": self.recording_gain,
                    "recording_mode": self.recording_mode,
                    "tracking_audio": self.track_sound_with_object,
                    "recording_starts": self.recording_starts,
                    "last_recording_class": self.last_recording_class,
                    "object_sound_classes": sorted({v.class_name for v in self._voices.values()})}

    def _recorded_warning(self, n):
        """Tín hiệu tiếp xúc đã ghi được phát thưa, cùng âm lượng tổng với vật thể."""
        sr = self.hrtf.sample_rate
        status = self._visual_hazard
        offset = self._total_samples - self._visual_hazard_started_at
        if status == 'UNCERTAIN':
            return np.zeros((n, 2), np.float32)
        period = round(sr * (6 if status == 'POSSIBLE_OBSTRUCTION' else 12))
        position = offset % period
        starts = (0., .24) if status == 'POSSIBLE_OBSTRUCTION' else (0., .24, .48)
        contact = self.sound_library.notification(position, n, starts)
        pan = {'LEFT': (1., .38), 'RIGHT': (.38, 1.)}.get(
            self._visual_hazard_direction, (1., 1.))
        return (contact[:, None] * np.asarray(pan) * self.volume * .30).astype(np.float32)

    def _recorded_status(self, n):
        sr = self.hrtf.sample_rate
        offset = self._total_samples - self._alert_started_at
        state = self._alert_state
        if state is None:
            return np.zeros((n, 2), np.float32)
        if state == 'READY':
            # Chỉ phát nhịp báo tiếp xúc nhỏ khi cảnh yên tĩnh.
            if self._voices or self._visual_hazard != 'UNCERTAIN' or offset < 30 * sr:
                return np.zeros((n, 2), np.float32)
            offset %= 30 * sr
            level = .10
        elif state == 'BOOT':
            level = .18
        else:
            # Tín hiệu lỗi hình ảnh độc lập đã bao phủ trạng thái này.
            if self._visual_hazard != 'UNCERTAIN':
                return np.zeros((n, 2), np.float32)
            offset %= 12 * sr
            level = .25
        signal = self.sound_library.notification(offset, n)
        return np.repeat(signal[:, None], 2, axis=1) * self.volume * level

    def _sonic_object_wave(self, voice, x):
        """Âm hiệu nhóm dễ nhận biết nhưng không phải âm thanh thực, KHÔNG phải bản tái tạo âm trường.

        Âm duy trì nhẹ khi vật thể có vẻ gần để người dùng có thể theo dõi bằng tai
        ngay cả khi hệ thống không đọc thông báo. HRTF và bộ lọc khoảng cách tạo riêng
        các dấu hiệu phương hướng và độ gần.
        """
        sr=float(self.hrtf.sample_rate)
        t=x/sr
        name=voice.class_name
        if name in ('car','bus','truck','motorcycle'):
            base={'car':122,'bus':91,'truck':83,'motorcycle':190}[name]
            mod=1.0+0.035*np.sin(2*np.pi*3.4*t)
            phase=2*np.pi*base*t
            wave=(np.sin(phase) + .42*np.sin(2*phase)+.17*np.sin(3*phase))*mod/1.59
        elif name=='person':
            phase=np.mod(t*1.65,1.)
            pulse=np.exp(-36*phase)+.68*np.exp(-43*np.mod(phase-.23,1.))
            wave=pulse*(np.sin(2*np.pi*510*t)+.35*np.sin(2*np.pi*930*t))
        elif name=='bicycle':
            phase=np.mod(t*1.15,1.)
            bell=np.exp(-7.5*phase)
            wave=bell*(.75*np.sin(2*np.pi*770*t)+.25*np.sin(2*np.pi*1155*t))
        elif name in ('dog','cat'):
            phase=np.mod(t*1.4,1.)
            pulses=np.exp(-17*phase)+0.7*np.exp(-19*np.mod(phase-.24,1.))
            freq=390 if name=='dog' else 670
            wave=pulses*(np.sin(2*np.pi*freq*t)+.25*np.sin(2*np.pi*freq*1.5*t))
        else:
            freq=frequency_for_class(name)
            wave=(np.sin(2*np.pi*freq*t)+.22*np.sin(4*np.pi*freq*t))/1.22
        # Nhịp riêng biểu thị khoảng cách. Âm nền liên tục cho phương tiện và vật thể;
        # Các nhịp âm thanh theo nhóm (bước chân/tiếng chuông) tạo khoảng nghỉ tự nhiên.
        rate={'NEAR':2.2,'MID':1.2,'FAR':0.7}.get(voice.distance_band,1.2)
        shimmer=0.63 + 0.30*np.sin(2*np.pi*rate*t)**2
        return wave*shimmer

    def _render_voice(self, voice, n):
        sr=self.hrtf.sample_rate
        taps=int(self.hrtf.ir.shape[-1])
        if voice.history is None:
            voice.history=np.zeros(max(0,taps-1),dtype=np.float32)
        direction = (voice.azimuth_deg, voice.elevation_deg)
        if direction != voice.filter_direction:
            voice.target_filters = np.stack(self.hrtf.filters(*direction))
            voice.filter_direction = direction
        target = voice.target_filters
        if voice.filters is None:
            voice.filters = target
        else:
            # Làm mượt ở mọi khối, kể cả sau khi vị trí không còn thay đổi.
            blend = self._filter_blend if n == self.blocksize else 1 - np.exp(-n / (.08 * sr))
            voice.filters = (1 - blend) * voice.filters + blend * target
        if self.sound_style == 'real_samples':
            if self.play_on_detection:
                play = self.sound_library.one_shot
            elif self.track_sound_with_object:
                play = self.sound_library.tracking_source
            else:
                play = self.sound_library.source
            oscillator = play(voice.class_name, voice.sample_index, n)
            gate = 1.0
        else:
            x = np.arange(n, dtype=np.float64) + voice.sample_index
            if self.sound_style == 'sonic_scene':
                oscillator = self._sonic_object_wave(voice, x)
                gate = 1.0
            else:
                freq = frequency_for_class(voice.class_name)
                phase = 2 * np.pi * freq * x / sr
                position = np.mod(x, self.period)
                progress = np.minimum(position / self.duration, 1.0)
                gate = np.where(position < self.duration, np.sin(np.pi * progress)**2, 0.0)
                oscillator = np.sin(phase) + 0.2 * np.sin(2 * phase)
        # Tăng âm nhanh giữ được tiếng va chạm ngắn. Âm lượng giảm vẫn mềm mại.
        attack = .008 if (self.play_on_detection or self.track_sound_with_object) and voice.target_gain > voice.gain else .06
        gain_mix = (self._gain_ramps[attack] if n == self.blocksize
                    else 1 - np.exp(-np.arange(1, n + 1) / (attack * sr)))
        gains=voice.gain+(voice.target_gain-voice.gain)*gain_mix
        signal=(oscillator*gate*gains).astype(np.float32)
        if self.sound_style in ('sonic_scene','real_samples'):
            # Vật thể có vẻ gần hơn sẽ có họa âm sáng hơn. Các vật thể được xử lý độc lập.
            # trạng thái lọc thông thấp bậc một tránh tiếng lách cách giữa các khối.
            cutoff = ({'NEAR':8000,'MID':5000,'FAR':3000,'UNKNOWN':5000}
                      if self.sound_style == 'real_samples' else
                      {'NEAR':3400,'MID':1600,'FAR':690}).get(voice.distance_band,1400)
            alpha=1-np.exp(-2*np.pi*cutoff/sr)
            filtered, zi=lfilter([alpha],[1,-(1-alpha)],signal,zi=[voice.lowpass_state])
            voice.lowpass_state=float(zi[0]);signal=filtered.astype(np.float32)
        voice.gain=float(gains[-1]); voice.sample_index+=n
        x_full=np.concatenate((voice.history,signal))
        # Biến đổi tín hiệu mono một lần rồi đưa qua bộ lọc của cả hai tai.
        stereo = fftconvolve(x_full[None, :], voice.filters, mode="full", axes=-1)
        left, right = stereo[:, taps-1:taps-1+n]
        voice.history=x_full[-(taps-1):].copy() if taps>1 else np.array([],dtype=np.float32)
        if self.sound_style in ('sonic_scene','real_samples'):
            # Bổ sung ILD nhẹ để dễ nhận biết hướng bên, vì
            # nếu không, âm mô phỏng động cơ tần số thấp khó phân biệt giữa hai tai.
            # Đây là phần hỗ trợ tổng hợp bổ sung cho các IR HRTF đã đo.
            side=np.sin(np.radians(np.clip(voice.azimuth_deg,-70,70)))
            left *= (1 - 0.30*side)
            right *= (1 + 0.30*side)
        return np.column_stack((left,right)).astype(np.float32)

    def render(self, n=None):
        n=self.blocksize if n is None else int(n)
        if n<=0: raise ValueError("Độ dài khối phải là số dương.")
        out=np.zeros((n,2),dtype=np.float32)
        with self._lock:
            for tid,voice in list(self._voices.items()):
                if voice.gain<2e-5 and voice.target_gain==0:
                    del self._voices[tid]
                    continue
                out+=self._render_voice(voice,n)
                if (self.play_on_detection
                        and voice.sample_index >= self.sound_library.one_shot_length(voice.class_name)):
                    del self._voices[tid]
            # Thông báo trạng thái ngắn vẫn hoạt động khi chưa nhận ra vật thể.
            # Lặp cảnh báo lỗi, không lặp tín hiệu hoạt động/khởi động.
            alert_offset = self._total_samples - self._alert_started_at
            if self._alert_state in ("CAMERA_MISSING", "CAMERA_DARK", "CAMERA_SLOW", "DETECTOR_STALE", "DEPTH_STALE"):
                alert_offset %= max(1, int(self.hrtf.sample_rate*self._repeat_interval_s))
            elif self._alert_state=="READY":
                # Nhịp báo nhẹ mỗi 30 giây: thiết bị không thể âm thầm lỗi
                # và báo hiệu vẫn khỏe mạnh dù không có vật thể trong tầm nhìn.
                alert_offset %= int(self.hrtf.sample_rate*30)
            if self.recorded_alerts:
                out += self._recorded_status(n)
            elif self._alert_state is not None:
                out += status_earcon(self._alert_state, alert_offset, n, self.hrtf.sample_rate)
            # Cảnh báo riêng vẫn hoạt động khi thiếu tệp WAV vật thể hoặc tệp bị im lặng
            # cả khi tính năng đọc văn bản của hệ điều hành đang bận, nhưng không xác nhận người dùng đã nghe thấy.
            hazard = (self._recorded_warning(n) if self.recorded_alerts else
                      warning_wave(self._visual_hazard,self._visual_hazard_direction,
                                   self._total_samples-self._visual_hazard_started_at,n,self.hrtf.sample_rate))
            if np.max(np.abs(hazard)) > 1e-6:
                self.hazard_nonzero_blocks+=1
            out += hazard
            self._total_samples += n
            self.rendered_blocks+=1
            if np.max(np.abs(out)) > 1e-6:
                self.nonzero_rendered_blocks+=1
    # Giới hạn mềm biên độ trong +/-0,8 để tránh âm thanh bất ngờ khi đeo tai nghe.
        return (0.8*np.tanh(out/0.8)).astype(np.float32)

    def active_ids(self):
        with self._lock:
            return sorted(self._voices)


def find_output_device(preferred_name, sample_rate):
    """Chọn đầu ra tương thích theo tên, ưu tiên WASAPI trên Windows."""
    import sounddevice as sd

    devices = sd.query_devices()
    host_apis = sd.query_hostapis()
    matches = [
        index for index, device in enumerate(devices)
        if device["max_output_channels"] >= 2
        and preferred_name.casefold() in device["name"].casefold()
    ]
    matches.sort(key=lambda index: "WASAPI" not in host_apis[devices[index]["hostapi"]]["name"])
    for index in matches:
        try:
            sd.check_output_settings(device=index, channels=2, dtype="float32", samplerate=sample_rate)
        except sd.PortAudioError:
            continue
        return index
    return None


@dataclass
class _SpeechPlayback:
    samples: np.ndarray
    play_before: float
    stop_flag: threading.Event
    started_at: float | None = None
    last_progress_at: float | None = None
    delivered_frames: int = 0
    cancelled: bool = False


class AudioOutput:
    """Kết xuất âm thanh không gian trước, rồi trộn lời đọc đã sẵn sàng trong callback thiết bị."""

    SPEECH_STALL_SECONDS = 2.0
    def __init__(self,mixer,queue_depth=None,device=None):
        self.mixer=mixer
        if queue_depth is None:
            queue_depth = 3 if getattr(mixer, "play_on_detection", False) else 4
        self.device=device
        self.device_info=None
        self.blocks=queue.Queue(maxsize=max(2,int(queue_depth)))
        self.running=False
        self.worker=None
        self.stream=None
        self.underruns=0
        self.device_status_events=0
        self.callbacks=0
        self.audible_callbacks=0  # Mẫu âm khác 0 đã được gửi tới luồng của hệ điều hành; điều này không chứng minh con người nghe thấy âm.
        self.peak_callback_sample=0.0
        self.last_prepare_error=None
        self.last_nonzero_callback_at=None
        self.last_callback_at=None
        self.speech_callbacks=0
        self._speech=None

    def diagnostics(self):
        return {"callbacks":self.callbacks,"nonzero_callbacks":self.audible_callbacks,
                "peak_callback_sample":round(self.peak_callback_sample,6),
                "underruns":self.underruns,"device_status_events":self.device_status_events,
                "worker_error":self.last_prepare_error,
                "speech_callbacks":self.speech_callbacks,
                "seconds_since_nonzero_callback":round(time.monotonic()-self.last_nonzero_callback_at,2)
                    if self.last_nonzero_callback_at is not None else None,
                "stream_active":bool(self.stream is not None and self.stream.active)}

    def _callback(self,outdata,frames,time_info,status):
        now = time.monotonic()
        self.last_callback_at = now
        self.callbacks+=1
        if status: self.device_status_events+=1
        try:
            block = self.blocks.get_nowait()
        except queue.Empty:
            block = None
        if block is None or len(block) != frames:
            outdata.fill(0)
            self.underruns += 1
        else:
            outdata[:] = block

        playback = self._speech
        if (playback is not None and not playback.cancelled and not playback.stop_flag.is_set()
                and (playback.started_at is not None or now < playback.play_before)):
            offset = playback.delivered_frames
            count = min(frames, len(playback.samples) - offset)
            if count > 0:
                # Lời đọc đã sẵn sàng vẫn có thể tiếp tục dù khối này không kết xuất được âm thanh không gian.
                speech = outdata[:count]
                speech *= 0.12
                speech += playback.samples[offset:offset + count]
                np.clip(speech, -0.8, 0.8, out=speech)
                if playback.started_at is None:
                    playback.started_at = now
                playback.last_progress_at = now
                playback.delivered_frames += count
                self.speech_callbacks += 1

        peak=float(np.max(np.abs(outdata)))
        self.peak_callback_sample=max(self.peak_callback_sample,peak)
        if peak>1e-6:
            self.audible_callbacks+=1
            self.last_nonzero_callback_at=now

    def play_speech(self, samples, play_before, stop_flag):
        """Chờ luồng hiện tại nhận đủ các khối âm thanh hoặc câu đọc hết hạn."""
        if stop_flag.is_set() or time.monotonic() >= play_before:
            return None
        if not self.running or self._speech is not None:
            raise RuntimeError("Đầu ra âm thanh dùng chung chưa sẵn sàng để phát lời đọc.")
        playback = _SpeechPlayback(samples, play_before, stop_flag)
        self._speech = playback
        try:
            while self.running and not stop_flag.is_set():
                if playback.delivered_frames == len(samples):
                    return playback.started_at
                now = time.monotonic()
                if playback.started_at is None:
                    if now >= play_before:
                        return None
                elif now - (playback.last_progress_at or playback.started_at) > self.SPEECH_STALL_SECONDS:
                    raise RuntimeError("Luồng âm thanh dùng chung đã ngừng nhận mẫu lời đọc.")
                stop_flag.wait(0.01)
            return None
        finally:
            playback.cancelled = True
            self._speech = None

    def _prepare(self):
        try:
            while self.running:
                if self.blocks.full():
                    time.sleep(0.001)
                    continue
                item=self.mixer.render()
                try: self.blocks.put_nowait(item)
                except queue.Full: pass
        except Exception as exc:
            self.last_prepare_error = repr(exc)
            self.running = False
            print("AUDIO_RENDER_FAILED",self.last_prepare_error,flush=True)

    def start(self):
        if self.running: return
        import sounddevice as sd  # Thư viện phụ thuộc tùy chọn, chỉ cần trên thiết bị thật.
        try:
            self.device_info=sd.query_devices(self.device,kind='output')
            sd.check_output_settings(device=self.device,channels=2,
                samplerate=self.mixer.hrtf.sample_rate,dtype='float32')
            print("AUDIO_OUTPUT_OPENING",self.device_info.get('name','unknown'),
                  "device=",self.device,"kênh=2 Hz=",self.mixer.hrtf.sample_rate,flush=True)
        except Exception as exc:
            raise RuntimeError("Không có đầu ra âm thanh 2 kênh 48 kHz dùng được. Thử --list-audio-devices và --audio-device: " + str(exc)) from exc
        self.running=True
        try:
            self.blocks = queue.Queue(maxsize=self.blocks.maxsize)
            for _ in range(self.blocks.maxsize):
                self.blocks.put_nowait(self.mixer.render())
            self.worker=threading.Thread(target=self._prepare,name="audio-render",daemon=True)
            self.worker.start()
            self.stream=sd.OutputStream(samplerate=self.mixer.hrtf.sample_rate,
                channels=2,blocksize=self.mixer.blocksize,dtype="float32",callback=self._callback,device=self.device)
            self.stream.start()
            print("AUDIO_OUTPUT_STARTED",self.device_info.get('name','unknown'),flush=True)
        except Exception:
            with suppress(Exception):
                self.close()
            raise

    def close(self):
        self.running=False
        stream, self.stream = self.stream, None
        try:
            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()
        finally:
            if self.worker is not None:
                self.worker.join(timeout=2)
                self.worker=None

class _QueuedText(str):
    """Câu đang chờ hết hạn khi cảnh tạo ra câu đó đã cũ."""

    def __new__(cls, text, track_id, created_at=None):
        obj = str.__new__(cls, text)
        obj.track_id = track_id
        obj.created_at = time.monotonic() if created_at is None else created_at
        return obj


class _UrgentText(_QueuedText):
    """Cảnh báo ưu tiên từ một nguồn."""


class _IdentityText(_QueuedText):
    """Tên lớp của vật thể vừa xuất hiện trong tầm nhìn."""


class TTSWorker:
    """Lời đọc tuần tự, giới hạn yêu cầu gần đây và có khoảng nghỉ sau mỗi câu."""

    def __init__(self, enabled=False, max_pending=8, min_interval_s=2.5):
        self.enabled=enabled
        self.requests=queue.Queue(maxsize=max(1, int(max_pending)))
        self.stop_flag=threading.Event()
        self.thread=None
        self.min_interval=float(min_interval_s)
        self.min_silence_s=8.0
        self.synthesis_timeout_s=150.0 if sys.platform == "linux" and platform.machine().lower() in ("aarch64", "arm64") else 12.0
        self.last_spoken=float("-inf")
        self.last_by_id={}
        self.initialized=threading.Event()
        self.initialization_error=None
        self.voice_name=None
        self.spoken_count=0
        self.expired_count=0
        self.dropped_count=0
        self.speech_error=None
        self.device=None
        self.sample_rate=48000
        self.volume=0.35
        self.playback=None
        self._request_lock=threading.Lock()
        self._speaking=False
        self.identity_spoken_count=0
        self.identity_start_ms=None

    def diagnostics(self):
        return {"enabled":self.enabled,"initialized":self.initialized.is_set(),
                "initialization_error":self.initialization_error,
                "selected_voice":self.voice_name,"spoken_count":self.spoken_count,
                "last_error":self.speech_error,"queued":self.requests.qsize(),
                "expired_requests":self.expired_count,
                "dropped_requests":self.dropped_count,"speaking":self._speaking,
                "queue_capacity":self.requests.maxsize,
                "identity_spoken_count":self.identity_spoken_count,
                "last_identity_submit_to_output_ms":self.identity_start_ms,
                "minimum_silence_s":self.min_silence_s}

    def start(self):
        if self.enabled and self.thread is None:
            self.thread=threading.Thread(target=self._run,name="tts-serialized",daemon=True)
            self.thread.start()

    def _enqueue(self, track_id, text, urgent, identity=False):
        if not self.enabled:
            return False
        text = str(text).strip()
        if not text:
            return False
        now = time.monotonic()
        with self._request_lock:
            if (not urgent and
                    now-self.last_by_id.get(track_id, float("-inf")) < self.min_interval):
                return False
            pending = []
            duplicate = False
            while True:
                try:
                    item = self.requests.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    continue
                same_track = getattr(item, "track_id", None) == track_id
                same_text = str(item) == text
                if same_text:
                    duplicate = True
                if same_track and urgent and isinstance(item, _UrgentText) and not same_text:
                    self.dropped_count += 1
                    continue
                pending.append(item)
            if duplicate:
                for item in pending:
                    self.requests.put_nowait(item)
                return True
            if len(self.last_by_id) > 256:
                self.last_by_id = {key: value for key, value in self.last_by_id.items()
                                   if now-value < 120}
            if len(pending) >= self.requests.maxsize:
                if urgent:
                    replace_index = next((index for index in range(len(pending)-1, -1, -1)
                                          if not isinstance(pending[index], _UrgentText)), None)
                    if replace_index is None:
                        self.dropped_count += 1
                        for item in pending:
                            self.requests.put_nowait(item)
                        return False
                    pending.pop(replace_index)
                    self.dropped_count += 1
                else:
                    self.dropped_count += 1
                    for item in pending:
                        self.requests.put_nowait(item)
                    return False
            self.last_by_id[track_id] = now
            if urgent:
                current = _UrgentText(text, track_id, now)
                pending.insert(0, current)
            elif identity:
                pending.append(_IdentityText(text, track_id, now))
            else:
                pending.append(_QueuedText(text, track_id, now))
            for item in pending:
                self.requests.put_nowait(item)
            return True

    def announce(self, track_id, text):
        return self._enqueue(track_id, text, urgent=False)

    def announce_urgent(self, track_id, text):
        return self._enqueue(track_id, text, urgent=True)

    def announce_identity(self, label, text):
        return self._enqueue(label, text, urgent=False, identity=True)

    def cancel(self, track_id):
        with self._request_lock:
            pending = []
            while True:
                try:
                    item = self.requests.get_nowait()
                except queue.Empty:
                    break
                if getattr(item, "track_id", None) != track_id:
                    pending.append(item)
            for item in pending:
                try:
                    self.requests.put_nowait(item)
                except queue.Full:
                    break

    def _next_request(self):
        while not self.stop_flag.is_set():
            with self._request_lock:
                with self.requests.mutex:
                    urgent_waiting=bool(self.requests.queue and
                                        isinstance(self.requests.queue[0],_UrgentText))
            delay = (0.0 if urgent_waiting else
                     self.min_silence_s - (time.monotonic()-self.last_spoken))
            if delay > 0:
                self.stop_flag.wait(min(delay, .2))
                continue
            with self._request_lock:
                try:
                    item = self.requests.get_nowait()
                except queue.Empty:
                    pass
                else:
                    if item is None:
                        return None
                    # Yêu cầu đã nhận được giữ trong hàng FIFO cho tới khi đọc. Thời gian chờ
                    # Không chiếm thời gian Piper cần để tổng hợp xong câu.
                    item.play_before = time.monotonic() + self.synthesis_timeout_s
                    self._speaking = True
                    return item
            self.stop_flag.wait(.02)
        return None

    def _run(self):
        try:
            import sys
            from . import piper_tts
            if piper_tts.is_installed() or (
                    self.playback is not None and piper_tts.has_phrase_cache()):
                options = {"playback": self.playback} if self.playback is not None else {}
                engine = piper_tts.PiperSpeech(
                    self.device, self.sample_rate, self.volume, self.stop_flag, **options)
                speak, stop = engine.speak, engine.close
                self.voice_name = "Piper vi_VN-vais1000-medium"
            else:
                if self.playback is not None:
                    raise RuntimeError("Cài Piper hoặc khôi phục bộ nhớ đệm giọng đọc tiếng Việt.")
                import pyttsx3
                engine = pyttsx3.init()
                voices = engine.getProperty("voices") or []
                vi = next((voice for voice in voices if any(
                    tag in str(value).lower().replace("_", "-")
                    for value in (getattr(voice, "name", ""), voice.id, getattr(voice, "languages", []))
                    for tag in ("vietnam", "vi-vn", "tiếng việt")
                )), None)
                if vi is not None:
                    engine.setProperty("voice", vi.id)
                elif sys.platform == "win32":
                    engine.stop()
                    raise RuntimeError("Cài bộ chạy Piper tiếng Việt và giọng đọc cục bộ, hoặc cài giọng tiếng Việt cho Windows.")
                self.voice_name = vi.name if vi is not None else "MẶC ĐỊNH (chưa xác nhận hỗ trợ tiếng Việt)"

                def speak(text):
                    engine.say(text)
                    engine.runAndWait()

                stop = engine.stop
            print('TTS_ENGINE_READY',self.voice_name,flush=True)
            self.initialized.set()
        except Exception as exc:
            self.initialization_error=repr(exc)
            self.enabled=False
            self.initialized.set()
            print("TTS_UNAVAILABLE",self.initialization_error,flush=True)
            return
        try:
            while not self.stop_flag.is_set():
                item = self._next_request()
                if item is None: break
                try:
                    played = speak(item)
                    if self.stop_flag.is_set():
                        break
                    if played is False:
                        self.expired_count += 1
                        self.speech_error = None
                        continue
                    self.spoken_count+=1
                    if isinstance(item, _IdentityText):
                        self.identity_spoken_count += 1
                        output_at = getattr(engine, "last_output_at", None)
                        if output_at is not None:
                            self.identity_start_ms = round((output_at - item.created_at) * 1000, 1)
                    self.last_spoken=time.monotonic()
                    self.speech_error=None
                except Exception as exc:
                    if self.stop_flag.is_set():
                        break
                    self.speech_error=repr(exc)
                    print("TTS_FAILED",self.speech_error,flush=True)
                finally:
                    with self._request_lock:
                        self._speaking = False
        finally:
            try: stop()
            except Exception: pass

    def close(self):
        self.stop_flag.set()
        if self.thread:
            try: self.requests.put_nowait(None)
            except queue.Full: pass
        if self.thread: self.thread.join(timeout=2)
        self.thread=None

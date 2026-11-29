"""Capture/detection/depth workers with latest-only buffers and diagnostic stats."""
from dataclasses import dataclass
import threading
import time
from collections import deque
from .depth import MonocularDepthONNX
from .camera_utils import (capture_backend, request_camera_mode, actual_camera_mode, can_retrieve_directshow_frames, read_camera_frame,
                           frame_health, recovery_camera_profiles, camera_mode_mismatch,
                           frame_size_matches_request, measured_frame_rate)

@dataclass(frozen=True)
class Frame:
    sequence: int
    timestamp_ns: int
    image_bgr: object
    generation: int = 0

@dataclass(frozen=True)
class DetectionsResult:
    sequence: int
    timestamp_ns: int
    detections: tuple
    inference_ms: float
    generation: int = 0

@dataclass(frozen=True)
class DepthResult:
    sequence: int
    timestamp_ns: int
    map_01: object
    inference_ms: float
    metric_map_m: object = None
    generation: int = 0

class StageMeter:
    def __init__(self, capacity=300, budget_s=None):
        self.times=deque(maxlen=capacity)
        self.durations=deque(maxlen=capacity)
        self.count=0
        self.dropped=0
        self.budget_s = float(budget_s) if budget_s is not None else None
        if self.budget_s is not None and self.budget_s <= 0:
            raise ValueError("Stage deadline must be positive")
        self.deadline_misses = 0
        self.maximum_latency_ms = 0.0
        self.lock=threading.Lock()

    def record(self, duration_s=0, drop=0):
        with self.lock:
            self.times.append(time.perf_counter())
            self.durations.append(duration_s*1000)
            self.maximum_latency_ms = max(self.maximum_latency_ms, duration_s * 1000)
            if self.budget_s is not None and duration_s > self.budget_s:
                self.deadline_misses += 1
            self.count+=1
            self.dropped+=max(0,drop)

    def _rate(self):
        if len(self.times) < 2:
            return 0
        elapsed = self.times[-1] - self.times[0]
        return round((len(self.times) - 1) / elapsed, 2) if elapsed > 0 else 0

    def processed(self):
        with self.lock:
            return self.count

    def recent_hz(self):
        with self.lock:
            return self._rate()

    def snapshot(self):
        import numpy as np

        with self.lock:
            count, dropped = self.count, self.dropped
            rate = self._rate()
            durations = list(self.durations)
            deadline_misses = self.deadline_misses
            maximum_latency_ms = self.maximum_latency_ms
        p50, p95 = (map(float, np.percentile(durations, [50, 95]))
                    if durations else (None, None))
        return {"processed": count, "recent_hz": rate,
                "latency_ms_p50": round(p50, 2) if p50 is not None else None,
                "latency_ms_p95": round(p95, 2) if p95 is not None else None,
                "skipped_sequence_numbers": dropped,
                "deadline_budget_ms": self.budget_s * 1000 if self.budget_s is not None else None,
                "deadline_misses": deadline_misses,
                "maximum_latency_ms": round(maximum_latency_ms, 2)}

class LatestBuffer:
    def __init__(self):
        self._changed = threading.Condition()
        self._value = None

    def put(self, item):
        with self._changed:
            self._value = item
            self._changed.notify_all()

    def get(self):
        with self._changed:
            return self._value

    def wait_for(self, predicate, timeout):
        with self._changed:
            if self._changed.wait_for(lambda: predicate(self._value), timeout=timeout):
                return self._value
            return None

class CameraCapture:
    """Capture with bounded, observable recovery from invalid camera inputs.

    This is fault recovery, NOT proof the camera is safe for navigation.
    Only a frame containing real image information can end recovery.
    """
    def __init__(self, config):
        self.cfg=config
        self.latest=LatestBuffer()
        self.meter=StageMeter()
        self.stop_flag=threading.Event()
        self.thread=None
        self.errors=0
        self.reconnects=0
        self.camera_mode=None
        self.frame_health=None
        self.last_frame_received_at=None
        self.active_profile=None
        self.recovery_attempts=0
        self.recovery_reason=None
        self.observed_resolution=None
        self.usable_frame_seen=False
        self.driver_mode_mismatch=False
        self.frame_size_mismatch=False
        self.observed_capture_fps=None
        self.frame_timestamps=deque(maxlen=32)
        self.capture_generation=0

    def _invalidate_frames(self):
        # The next valid frame cannot share in-flight model state with this stream.
        if self.latest.get() is not None:
            self.capture_generation += 1
            self.latest.put(None)
        self.usable_frame_seen=False

    def status(self):
        """Driver-reported capture mode is NOT the measured frame rate."""
        received_at = self.last_frame_received_at
        observed_fps = self.observed_capture_fps
        age = (time.monotonic()-received_at)*1000 if received_at is not None else None
        return {"errors":self.errors, "reconnects":self.reconnects,
                "actual_mode":self.camera_mode, "frame_health":self.frame_health,
                "last_frame_age_ms":round(age,1) if age is not None else None,
                "active_profile":{k:self.active_profile.get(k) for k in
                                  ('device','backend','width','height','target_fps','fourcc')}
                                  if self.active_profile else None,
                "recovery_attempts":self.recovery_attempts,
                "recovery_reason":self.recovery_reason,
                "observed_resolution":self.observed_resolution,
                "driver_mode_mismatch":self.driver_mode_mismatch,
                "frame_size_mismatch":self.frame_size_mismatch,
                "observed_capture_fps":round(observed_fps,2) if observed_fps is not None else None,
                "minimum_usable_fps":self.cfg.get("minimum_usable_fps", 5),
                "strict_frame_size":bool(self.cfg.get("strict_frame_size",False)),
                "usable_frame_seen":self.usable_frame_seen}

    def start(self):
        if self.thread: return
        self.thread=threading.Thread(target=self._run,name="camera-capture",daemon=True)
        self.thread.start()

    def _run(self):
        import cv2
        import json
        cap=None
        profiles=recovery_camera_profiles(self.cfg)
        index=0
        seq=0
        dark_streak=0
        slow_streak=0
        selected_reported=False
        profile_started_at=None
        low_fps_since=None
        while not self.stop_flag.is_set():
            try:
                if cap is None or not cap.isOpened():
                    profile=profiles[index]
                    backend=capture_backend(cv2,profile.get('backend','auto'))
                    cap=cv2.VideoCapture(profile.get('device',0),backend)
                    if not cap.isOpened():
                        raise RuntimeError('Camera could not open')
                    request_camera_mode(cap,profile,cv2)
                    self.active_profile=profile
                    self.camera_mode=actual_camera_mode(cap,cv2)
                    directshow=can_retrieve_directshow_frames(cap,self.camera_mode)
                    prior_signature=None
                    last_change_at=None
                    self.driver_mode_mismatch=camera_mode_mismatch(profile,self.camera_mode)
                    self.reconnects+=1
                    self._invalidate_frames()
                    self.last_frame_received_at=None
                    self.frame_health=None
                    self.observed_resolution=None
                    self.observed_capture_fps=None
                    self.frame_size_mismatch=False
                    self.frame_timestamps.clear()
                    dark_streak=0
                    slow_streak=0
                    very_slow_streak=0
                    mismatch_streak=0
                    selected_reported=False
                    profile_started_at=time.monotonic()
                    low_fps_since=None
                    print('CAMERA_OPENED',json.dumps({
                        'device':profile.get('device',0),
                        'requested':{k:profile.get(k) for k in
                                     ('backend','width','height','target_fps','fourcc')},
                        'driver_reported':self.camera_mode,
                        'mode_mismatch':self.driver_mode_mismatch},
                        ensure_ascii=False),flush=True)
                start=time.monotonic()
                ok,image=read_camera_frame(cap,directshow)
                duration=time.monotonic()-start
                if self.stop_flag.is_set():
                    break
                if not ok or image is None:
                    raise RuntimeError('Camera read failed')
                if getattr(image, 'ndim', 0) != 3 or not image.size or image.shape[2] != 3:
                    raise RuntimeError('Camera returned an invalid BGR frame')
                if directshow:
                    signature=image[::8,::8].tobytes()
                    now=time.monotonic()
                    if signature==prior_signature:
                        if now-last_change_at >= 1.2:
                            raise RuntimeError('DirectShow is repeating a frozen frame')
                        continue
                    prior_signature=signature
                    last_change_at=now
                health=frame_health(image)
                self.frame_health=health
                self.observed_resolution={'width':int(image.shape[1]),
                                          'height':int(image.shape[0])}
                self.frame_size_mismatch=(bool(self.cfg.get('strict_frame_size',False)) and
                                          not frame_size_matches_request(image,profile))
                now_frame=time.monotonic()
                self.last_frame_received_at=now_frame
                self.frame_timestamps.append(now_frame)
                self.observed_capture_fps=measured_frame_rate(self.frame_timestamps)
                seq+=1
                bad_frame=health['suspected_blank_or_dark'] or self.frame_size_mismatch
                self.meter.record(duration)
                dark_streak = dark_streak+1 if health['suspected_blank_or_dark'] else 0
                mismatch_streak = mismatch_streak+1 if self.frame_size_mismatch else 0
                min_fps=float(self.cfg.get('minimum_usable_fps',5))
                low_fps=(len(self.frame_timestamps)>=8 and
                         self.observed_capture_fps is not None and
                         self.observed_capture_fps < min_fps)
                # A handful of delayed frames is not enough to re-open the camera.
                # Starting YOLO/depth can saturate CPU temporarily; give the profile
                # time to warm up and require a sustained measured-FPS failure.
                warmup=float(self.cfg.get('recovery_slow_warmup_s',3.5))
                hold=float(self.cfg.get('recovery_low_fps_hold_s',2.5))
                if low_fps and profile_started_at is not None and now_frame-profile_started_at >= warmup:
                    if low_fps_since is None:
                        low_fps_since=now_frame
                else:
                    low_fps_since=None
                sustained_low_fps=(low_fps_since is not None and now_frame-low_fps_since >= hold)
                # Read-call duration alone can be a benign 30 FPS blocking wait;
                # only severe stalls force an immediate recovery.
                slow_streak = slow_streak+1 if (duration>float(self.cfg.get('slow_read_threshold_s',0.25))
                                                or sustained_low_fps) else 0
                very_slow_streak = very_slow_streak+1 if duration>.7 else 0
                reason=None
                if mismatch_streak >= 4:
                    reason='FOUR_CONSECUTIVE_WRONG_SIZE_FRAMES'
                elif dark_streak >= 4:
                    reason='FOUR_CONSECUTIVE_DARK_FRAMES'
                elif very_slow_streak >= 2:
                    reason='TWO_CONSECUTIVE_SEVERE_700MS_READS'
                elif slow_streak >= 4 and len(profiles)>1:
                    # If the only profile is slow, reopening the same mode on sustained
                    # FPS alone can cause a loop under inference load.
                    reason='FOUR_CONSECUTIVE_SLOW_OR_LOW_FPS_READS'
                if reason and self.cfg.get('auto_recover',False):
                    self._invalidate_frames()
                    self.last_frame_received_at=None
                    self.observed_capture_fps=None
                    self.frame_timestamps.clear()
                    self.recovery_attempts+=1
                    self.recovery_reason=reason
                    print('CAMERA_RECOVERY',json.dumps({
                        'reason':reason, 'attempt':self.recovery_attempts,
                        'last_device':self.active_profile.get('device'),
                        'last_backend':self.active_profile.get('backend'),
                        'last_read_ms':round(duration*1000,2)},
                        ensure_ascii=False),flush=True)
                    cap.release();cap=None
                    index=(index+1)%len(profiles)
                    # Back off when every candidate failed, e.g. a lens cap or
                    # all physical cameras disconnected. Never fake READY.
                    if index==0:
                        print('CAMERA_RECOVERY_EXHAUSTED: no usable mode verified',flush=True)
                        self.stop_flag.wait(float(self.cfg.get('recovery_retry_s',8)))
                    continue
                if bad_frame:
                    self._invalidate_frames()
                else:
                    self.latest.put(Frame(seq,time.monotonic_ns(),image,self.capture_generation))
                    self.usable_frame_seen=True
                    if (not selected_reported and len(self.frame_timestamps)>=8 and
                        self.observed_capture_fps is not None and self.observed_capture_fps>=min_fps):
                        selected_reported=True
                        self.recovery_reason=None
                        print('CAMERA_USABLE',json.dumps({
                            'device':self.active_profile.get('device',0),
                            'backend':self.active_profile.get('backend','auto'),
                            'observed_resolution':self.observed_resolution,
                            'measured_fps':round(self.observed_capture_fps,2),
                            'read_ms':round(duration*1000,2)},
                            ensure_ascii=False),flush=True)
            except Exception as exc:
                self._invalidate_frames()
                self.last_frame_received_at=None
                self.frame_health=None
                self.observed_resolution=None
                self.observed_capture_fps=None
                self.frame_size_mismatch=False
                self.frame_timestamps.clear()
                self.errors+=1
                if self.cfg.get('auto_recover',False):
                    self.recovery_attempts+=1
                    self.recovery_reason='OPEN_OR_READ_FAILED'
                if self.errors<=3 or self.errors%30==0:
                    print('Camera error:',exc,flush=True)
                if cap is not None:
                    cap.release();cap=None
                index=(index+1)%len(profiles)
                self.stop_flag.wait(0.5 if index else 2.0)
        self._invalidate_frames()
        if cap is not None: cap.release()

    def close(self):
        self.stop_flag.set()
        if self.thread: self.thread.join(timeout=3)
        self.thread=None

class DetectorWorker:
    def __init__(self,camera,detector):
        self.camera=camera;self.detector=detector
        self.latest=LatestBuffer();self.meter=StageMeter(budget_s=1 / 30)
        self.stop_flag=threading.Event();self.thread=None
        self.last_error=None

    def start(self):
        enable_cancellation = getattr(self.detector, "enable_cancellation", None)
        if enable_cancellation is not None:
            enable_cancellation()
        self.thread=threading.Thread(target=self._run,name="detector-inference",daemon=True)
        self.thread.start()

    def _run(self):
        prev=0
        while not self.stop_flag.is_set():
            frame = self.camera.latest.wait_for(
                lambda item: item is not None and item.sequence != prev, timeout=0.1)
            if frame is None or self.stop_flag.is_set():
                continue
            skipped=max(0,frame.sequence-prev-1) if prev else 0
            prev=frame.sequence
            start=time.perf_counter()
            try: detections=tuple(self.detector.detect(frame.image_bgr))
            except Exception as exc:
                if not self.stop_flag.is_set():
                    self.last_error=str(exc)
                    print("Detector stopped:",exc,flush=True)
                return
            if self.stop_flag.is_set():
                return
            ms=(time.perf_counter()-start)*1000
            self.meter.record(ms/1000,skipped)
            if frame.generation == getattr(self.camera, "capture_generation", 0):
                self.latest.put(DetectionsResult(frame.sequence,frame.timestamp_ns,detections,ms,frame.generation))

    def request_stop(self):
        self.stop_flag.set()
        cancel = getattr(self.detector, "cancel_inference", None)
        if self.thread is not None and cancel is not None:
            cancel()

    def close(self):
        self.request_stop()
        if self.thread is not None:
            cancellable = callable(getattr(self.detector, "cancel_inference", None))
            self.thread.join(timeout=None if cancellable else 3)
        self.thread=None

class DepthWorker:
    def __init__(self,camera,depth_model,update_hz=5):
        self.camera=camera;self.depth=depth_model
        self.latest=LatestBuffer();self.meter=StageMeter()
        self.update_hz=float(update_hz)
        self.stop_flag=threading.Event();self.thread=None
        self.last_error=None
        if self.update_hz<=0: raise ValueError("depth update_hz must be >0")

    def start(self):
        enable_cancellation = getattr(self.depth, "enable_cancellation", None)
        if enable_cancellation is not None:
            enable_cancellation()
        self.thread=threading.Thread(target=self._run,name="depth-inference",daemon=True)
        self.thread.start()

    def _run(self):
        last_seq=0;last_time=0
        while not self.stop_flag.is_set():
            frame=self.camera.latest.get()
            now=time.monotonic()
            if frame is None or frame.sequence==last_seq or now-last_time < 1/self.update_hz:
                self.stop_flag.wait(0.01);continue
            last_seq=frame.sequence;last_time=now
            start=time.monotonic()
            try:
                import numpy as np
                from .modern_models import metric_to_closeness
                metric_map=None
                if hasattr(self.depth,'infer_metric'):
                    metric_map=self.depth.infer_metric(frame.image_bgr)
                    relative=metric_to_closeness(metric_map)
                else:
                    relative=self.depth.infer(frame.image_bgr)
                if not np.isfinite(relative).any():
                    raise RuntimeError("Depth map has no valid ordering")
            except Exception as exc:
                if not self.stop_flag.is_set():
                    self.last_error=str(exc)
                    print("Depth stopped:",exc,flush=True)
                return
            if self.stop_flag.is_set():
                return
            ms=(time.monotonic()-start)*1000
            self.meter.record(ms/1000)
            if frame.generation == getattr(self.camera, "capture_generation", 0):
                self.latest.put(DepthResult(frame.sequence,frame.timestamp_ns,relative,ms,metric_map,frame.generation))

    def request_stop(self):
        self.stop_flag.set()
        cancel = getattr(self.depth, "cancel_inference", None)
        if self.thread is not None and cancel is not None:
            cancel()

    def close(self):
        self.request_stop()
        if self.thread is not None:
            cancellable = callable(getattr(self.depth, "cancel_inference", None))
            self.thread.join(timeout=None if cancellable else 3)
        self.thread=None


@dataclass(frozen=True)
class SurfaceResult:
    sequence: int
    timestamp_ns: int
    regions: tuple
    inference_ms: float
    generation: int = 0


class SurfaceWorker:
    """Independent slow semantic recognition; latest-frame only, never blocks camera."""
    def __init__(self,camera,model,update_hz=1.5):
        self.camera=camera;self.model=model;self.update_hz=float(update_hz)
        if self.update_hz<=0:raise ValueError('surface update_hz must be positive')
        self.latest=LatestBuffer();self.meter=StageMeter()
        self.stop_flag=threading.Event();self.thread=None;self.last_error=None

    def start(self):
        self.thread=threading.Thread(target=self._run,name='semantic-surfaces',daemon=True)
        self.thread.start()

    def _run(self):
        last_seq=0;last_at=0
        while not self.stop_flag.is_set():
            frame=self.camera.latest.get()
            now=time.monotonic()
            if frame is None or frame.sequence==last_seq or now-last_at<1/self.update_hz:
                self.stop_flag.wait(.01);continue
            last_seq=frame.sequence;last_at=now
            started=time.monotonic()
            try:
                regions=tuple(self.model.detect_surfaces(frame.image_bgr))
            except Exception as exc:
                if not self.stop_flag.is_set():
                    self.last_error=str(exc)
                    print('Surface worker stopped:',exc,flush=True)
                return
            if self.stop_flag.is_set():
                return
            elapsed=(time.monotonic()-started)*1000
            self.meter.record(elapsed/1000)
            if frame.generation == getattr(self.camera, "capture_generation", 0):
                self.latest.put(SurfaceResult(frame.sequence,frame.timestamp_ns,regions,elapsed,frame.generation))

    def close(self):
        self.stop_flag.set()
        if self.thread:self.thread.join(timeout=3)
        self.thread=None

"""Điểm vào độc lập để chạy thử BIO-ACOUSTIC 2.0 trực tiếp."""
import argparse
from contextlib import ExitStack
import json
import time
import platform
import numpy as np
from pathlib import Path
from dataclasses import replace
from .config import read_config
from .tracking import IoUTracker
from .scene import SceneManager
from .semantic_objects import SemanticObjectScene
from .narration import AnnouncementPolicy, AlertSpeechPolicy, ObjectSpeechPolicy, CorridorSpeechPolicy
from .hrtf import SofaHRTF
from .audio import SpatialAudioMixer,AudioOutput,TTSWorker,find_output_device
from .detector import YoloDetector
from .depth import MonocularDepthONNX
from .runtime import CameraCapture,DetectorWorker,DepthWorker,StageMeter
from .alerts import HealthState
from .measurements import measurement_record
from .visualization import draw_detection_measurements, draw_path_diagnostic, make_depth_thumbnail
from .unicode_text import put_unicode_text
from .path_obstruction import PathObstructionMonitor, path_speech
from .modern_models import build_detector, build_metric_depth
from .modern_surfaces import (YOLOESurfaceModel, evaluate_surface_hypotheses,
                              SurfaceWallConfirmation, surface_speech, OBSTACLE_NAMES_VI)
from .range_debug import estimate_object_geometry
from .cross_model_review import review_conflicting_labels
from .hazard_reliability import decide_hazard, VisualHazardLatch


def execute(cfg,headless=False,no_audio=False,seconds=0):
    import cv2
    # Xác thực yêu cầu của bộ thực thi TRƯỚC KHI mở máy quay hoặc thiết bị âm thanh.
    # Hồ sơ P10 Ultralytics không cần các khóa cũ chỉ dành cho ONNX (iou,
    # input_width, input_height). Không bao giờ tính đối số của cơ chế kết nối không dùng.
    from .config import validate_backend_contract
    validate_backend_contract(cfg)
    gate=None
    if cfg.get('inference',{}).get('serial_inference'):
        from .hardware import InferenceGate, prepare_cpu
        prepare_cpu(cfg)
        gate=InferenceGate()
    cam=CameraCapture(cfg["camera"])
    dc=cfg["detector"]
    need_cuda=bool(cfg.get('inference',{}).get('require_cuda',False))
    if dc.get('backend','yolov8_onnx') == 'ultralytics':
        detector=build_detector(dc,need_cuda)
    else:
        detector_args=(dc["model"],cfg["inference"]["provider_preference"],
                       dc["confidence"],dc["iou"],
                       dc.get("input_width",0),dc.get("input_height",0))
        detector_options = {"cpu_threads": dc["cpu_threads"]} if "cpu_threads" in dc else {}
        if need_cuda:
            detector_options["require_cuda"] = True
        detector = YoloDetector(*detector_args, **detector_options)
    print("Bộ nhận diện:",detector.provider)
    depth=None
    if cfg["depth"].get("enabled"):
        dp=cfg["depth"]
        depth_args=(dp["model"],cfg["inference"]["provider_preference"],
                    dp.get("input_width",518),dp.get("input_height",518),dp.get("near_is_large",True),
                    dp.get("model_family","depth_anything_v2_small"))
        if dp.get('backend','onnx_v2') in ('yolo26_metric', 'da3_metric'):
            depth = build_metric_depth(dp, need_cuda)
        else:
            depth_options = {"cpu_threads": dp["cpu_threads"]} if "cpu_threads" in dp else {}
            if need_cuda:
                depth_options["require_cuda"] = True
            depth = MonocularDepthONNX(*depth_args, **depth_options)
        print("Bộ thực thi mô hình độ sâu:",depth.provider)
    else:
        print("Đã tắt AI độ sâu: chỉ dùng KÍCH THƯỚC KHUNG GIỚI HẠN LÀM DẤU HIỆU (không phải độ sâu hay mét).")
    hr=cfg["hrtf"]
    hrtf=SofaHRTF(hr["file"],cfg["audio"]["sample_rate"],
                  hr.get("elevation_deg",0),hr.get("azimuth_sign",1),
                  hr.get("output_gain",1))
    mixer=SpatialAudioMixer(hrtf,cfg["audio"].get("max_simultaneous_sources",4),
                            cfg["audio"].get("blocksize",1024),
                            cfg["audio"].get("cue_period_s",1.5),
                            cfg["audio"].get("cue_duration_s",0.18),cfg["audio"].get("volume",0.7),
                            sound_style=cfg["audio"].get("sound_style","earcon"),
                            real_sounds_dir=cfg["audio"].get("real_sounds_dir"),
                            recording_gain=cfg["audio"].get("recording_gain",12.0),
                            recording_mode=cfg["audio"].get("recording_mode","loop"))
    if (mixer.sound_style == 'real_samples' and cfg["audio"].get("recorded_alerts", False)
            and not mixer.recorded_alerts):
        raise FileNotFoundError("Thiếu bản thu cảnh báo wood_knock.wav trong real_sounds_dir.")
    if not no_audio and not cfg["audio"].get("enabled",True):
        raise RuntimeError("Thiết bị hỗ trợ không được chạy im lặng: audio.enabled=false.")
    audio_device = cfg["audio"].get("device")
    preferred_device = cfg["audio"].get("preferred_device_name")
    if not no_audio and audio_device is None and preferred_device:
        audio_device = find_output_device(preferred_device, cfg["audio"]["sample_rate"])
        print("AUDIO_OUTPUT_SELECTED", preferred_device,
              audio_device if audio_device is not None else "mặc định hệ thống", flush=True)
    output=None if no_audio else AudioOutput(mixer,device=audio_device)
    if output is None:
        print("Đã tắt âm thanh:","--no-audio" if no_audio else "audio.enabled=false trong cấu hình",flush=True)
    tts=TTSWorker(enabled=output is not None and cfg["audio"].get("speech_enabled",False))
    if tts.enabled:
        tts.playback=output.play_speech
    tts.device=audio_device
    tts.sample_rate=cfg["audio"]["sample_rate"]
    tts.volume=cfg["audio"].get("volume",0.35)
    tts.min_silence_s=float(cfg["audio"].get("speech_pause_s",8.0))
    audio_event_cfg=cfg.get("audio_events",{})
    front_only=bool(cfg["audio"].get("speech_front_only",False))
    audio_event_monitor=None
    audio_event_error=None
    audio_event_track_ids={rule["id"]:-20000-index
                           for index,rule in enumerate(audio_event_cfg.get("rules",[]))}

    def queue_audio_event(event):
        accepted=(not front_only and
                  tts.announce(audio_event_track_ids[event.event_id],event.phrase_vi))
        print("MIC_AUDIO_EVENT",json.dumps({"id":event.event_id,"label":event.label,
              "confidence":round(event.confidence,3),"tts_queued":accepted},ensure_ascii=False),flush=True)

    speech_mode=cfg["audio"].get("speech_mode","alerts_only")
    if front_only:
        speech_mode="alerts_only"
    speech_modes = ("alerts_only", "objects_and_alerts", "descriptions")
    if speech_mode not in speech_modes:
        raise ValueError(f"audio.speech_mode phải là một trong các giá trị {speech_modes}")
    narrator=AnnouncementPolicy(near_repeat_s=45,mid_repeat_s=60,far_repeat_s=90)
    object_speech=ObjectSpeechPolicy() if speech_mode == "objects_and_alerts" else None
    alert_speech=AlertSpeechPolicy(
        cooldown_s=cfg["audio"].get("speech_cooldown_s",25.0),
        repeat_s=cfg["audio"].get("speech_repeat_s",90.0),
        stable_s=cfg["audio"].get("speech_stable_s",1.5),
        obstruction_stable_s=cfg["audio"].get("obstruction_stable_s",0.0),
        obstruction_min_gap_s=cfg["audio"].get("obstruction_min_gap_s",2.0),
        obstruction_repeat_s=cfg["audio"].get("obstruction_repeat_s",15.0),
        front_only=front_only)
    corridor_cfg=cfg.get('corridor_assist',{})
    corridor_speech=CorridorSpeechPolicy(
        stable_s=corridor_cfg.get('speech_stable_s',0.0),
        repeat_s=corridor_cfg.get('speech_repeat_s',60.0),
        dropout_s=corridor_cfg.get('dropout_grace_s',2.5))
    path_monitor=PathObstructionMonitor(required_frames=2)
    hazard_latch=VisualHazardLatch(hold_s=2.0)
    last_path_sequence=-1
    last_corridor_sequence=-1
    last_semantic_sequence=-1
    surface_wall_confirmation=SurfaceWallConfirmation(required_observations=2)
    semantic_depth_matched=False
    cached_semantic_alert=None
    last_perception_key=None
    current_assessment=None
    assessment_observed_at=None
    tracker=IoUTracker(**cfg["tracker"])
    scene_mgr=SceneManager(**cfg["scene"])
    det_worker=DetectorWorker(cam,detector,gate=gate,update_hz=dc.get('update_hz') if gate else None)
    dep_worker=DepthWorker(cam,depth,cfg["depth"].get("update_hz",5),gate=gate) if depth else None
    scene_meter=StageMeter()
    preview_meter=StageMeter()
    surface_cfg=cfg.get('surfaces',{})
    semantic_objects = SemanticObjectScene(
        cfg["scene"], max_age_s=surface_cfg.get("max_age_s", 2),
        max_depth_gap_ms=cfg["depth"].get("max_frame_gap_ms", 1200),
        include_all_labels=(mixer.play_on_detection or mixer.track_sound_with_object))
    surface_worker=None
    if surface_cfg.get('enabled',False):
        from .runtime import SurfaceWorker
        if need_cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('Mô hình ngữ nghĩa tường cần GPU nhưng không tìm thấy CUDA.')
        surface_model=YOLOESurfaceModel(surface_cfg['model'],
            device=0 if need_cuda else surface_cfg.get('device','cpu'),
            imgsz=surface_cfg.get('imgsz',640),apply_prompts=False,
            prompt_embeddings=surface_cfg.get('prompt_embeddings'),
            single_frame_cuda=surface_cfg.get('single_frame_cuda',False))
        surface_worker=SurfaceWorker(cam,surface_model,surface_cfg.get('update_hz',1.5),gate=gate)
        print('Bộ thực thi mô hình bề mặt:',surface_model.provider,flush=True)
    last_hazard_key=None
    health_state=HealthState(stale_after_s=1.2,dark_after_s=2.0)
    last_seq=0; start=time.monotonic();last_report=start
    last_preview_seq=-1;last_preview_at=0.0
    depth_thumbnail_key = None
    depth_thumbnail = None
    last_detection_time=None;scene_cleared=False
    last_scene_debug=0
    objects=[]  # Các phép đo bộ nhận diện và độ sâu đồng bộ mới nhất.
    audio_objects=[]
    metric_debug=[]  # Các ước lượng chưa kiểm chứng, không phải bảo đảm vật lý.
    try:
        if tts.enabled:
            from .piper_tts import startup_timeout_s

            speech_deadline = startup_timeout_s() + 2.0
            print(f"TTS_WARMUP_STARTED deadline_s={speech_deadline:g}", flush=True)
        tts.start()
        if tts.enabled:
            if not tts.initialized.wait(timeout=speech_deadline):
                raise RuntimeError(f"Động cơ TTS không khởi tạo trong vòng {speech_deadline:g} giây")
            if tts.initialization_error:
                raise RuntimeError("Khởi tạo TTS thất bại: " + tts.initialization_error)
        if output:
            mixer.set_health_state("BOOT")
            output.start()
            # Âm báo khởi động độc lập phải tới callback PortAudio ngay cả
            # khi không có vật thể YOLO nào. Điều này không chứng minh người dùng nghe thấy.
            deadline=time.monotonic()+2.0
            while time.monotonic()<deadline and output.audible_callbacks==0:
                if output.last_prepare_error:
                    raise RuntimeError("Luồng nền kết xuất âm thanh gặp lỗi: "+output.last_prepare_error)
                time.sleep(0.03)
            if output.audible_callbacks==0:
                raise RuntimeError("Đã mở luồng âm thanh nhưng không có mẫu khởi động khác 0 tới callback.")
            print("AUDIO_STARTUP_SIGNAL_SENT",output.diagnostics(),flush=True)
        if audio_event_cfg.get("enabled"):
            if not tts.enabled:
                audio_event_error="Đã tắt TTS/đầu ra; không thể đọc sự kiện qua micrô."
                print("AUDIO_EVENT_MONITOR_UNAVAILABLE",audio_event_error,flush=True)
            else:
                try:
                    from .audio_events import AudioEventMonitor
                    audio_event_monitor=AudioEventMonitor(
                        audio_event_cfg["model"],audio_event_cfg["labels"],audio_event_cfg["rules"],
                        queue_audio_event,device=audio_event_cfg.get("device"),
                        sample_rate=audio_event_cfg.get("sample_rate",48000),
                        analysis_interval_s=audio_event_cfg.get("analysis_interval_s",0.48),
                        window_s=audio_event_cfg.get("window_s",0.96),
                        cooldown_s=audio_event_cfg.get("cooldown_s",12),
                        min_event_gap_s=audio_event_cfg.get("min_event_gap_s",4),
                        intra_op_threads=audio_event_cfg.get("cpu_threads",1))
                    audio_event_monitor.start()
                    print("AUDIO_EVENT_MONITOR_STARTED",json.dumps(audio_event_monitor.diagnostics(),ensure_ascii=False),flush=True)
                except Exception as exc:
                    audio_event_error=repr(exc)
                    print("AUDIO_EVENT_MONITOR_UNAVAILABLE",audio_event_error,flush=True)
        cam.start()
        det_worker.start()
        if dep_worker:
            dep_worker.start()
        if surface_worker:
            surface_worker.start()
        start = last_report = time.monotonic()
        print("Đang chạy liên tục. Dùng tai nghe hai kênh ở âm lượng thấp. Nhấn Q ở cửa sổ xem trước hoặc Ctrl+C để thoát.", flush=True)
        while True:
            now=time.monotonic()
            if seconds>0 and now-start>=seconds:break
            if output:
                if (output.last_nonzero_callback_at is not None and
                        now-output.last_nonzero_callback_at>40):
                    raise RuntimeError("Âm thanh chạy hơn 40 giây nhưng không có tín hiệu khác 0.")
                if output.last_prepare_error:
                    raise RuntimeError("Kết xuất âm thanh thất bại: " + output.last_prepare_error)
                if not output.stream or not output.stream.active:
                    raise RuntimeError("Luồng âm thanh đầu ra dừng bất ngờ; thiết bị không thể tiếp tục chạy im lặng.")
            if det_worker.last_error:
                mixer.set_health_state("DETECTOR_STALE")
                raise RuntimeError("Bộ nhận diện đã dừng: "+det_worker.last_error)
            if dep_worker and dep_worker.last_error:
                mixer.set_health_state("DETECTOR_STALE")
                raise RuntimeError("Mô hình độ sâu đã dừng: "+dep_worker.last_error)
            if surface_worker and surface_worker.last_error:
                # Dừng ở trạng thái an toàn thay vì tiếp tục trong khi người dùng nghĩ rằng
                # nhận diện tường khi toàn bộ luồng nền đó đã dừng mà không báo lỗi.
                mixer.set_health_state('DETECTOR_STALE')
                raise RuntimeError('Mô hình ngữ nghĩa bắt buộc đã dừng: '+surface_worker.last_error)
            det=det_worker.latest.get()
            new_scene = det is not None and det.sequence != last_seq
            if new_scene:
                last_seq=det.sequence
                last_detection_time=now;scene_cleared=False
                reviewed_detections=det.detections
                if surface_worker is not None:
                    corroboration=surface_worker.latest.get()
                    if (corroboration is not None and
                        abs(det.timestamp_ns-corroboration.timestamp_ns)<=600_000_000):
                        reviewed_detections=review_conflicting_labels(
                            det.detections,corroboration.regions)
                tracker.update(reviewed_detections,det.timestamp_ns)
                depth_result=dep_worker.latest.get() if dep_worker else None
                max_gap_ns=int(cfg["depth"].get("max_frame_gap_ms",750)*1_000_000)
                depmap=(depth_result.map_01 if depth_result and
                        abs(det.timestamp_ns-depth_result.timestamp_ns)<=max_gap_ns else None)
                depth_required=bool(depth and cfg["depth"].get("require_fresh_depth_for_audio",True))
                # Giữ số đo hình ảnh 2D ngay cả khi độ sâu bất đồng bộ
                # bị thiếu. Không biến phương án dự phòng chỉ dựa vào kích thước thành âm thanh 3D.
                objects=scene_mgr.project(
                    tracker.visible(), depmap,
                    frame_width=int(cfg["camera"]["width"]),
                    frame_height=int(cfg["camera"]["height"]))
                # Ước lượng mét đơn mắt CHƯA ĐƯỢC KIỂM CHỨNG được báo cáo riêng;
                # Trường measurement_record.distance_m cũ giữ giá trị null cho tới khi được xác thực.
                metric_debug=[]
                if (depth_result and depth_result.metric_map_m is not None and
                    det.sequence==depth_result.sequence):
                    for o in objects:
                        g=estimate_object_geometry(o.bbox_xyxy_norm,depth_result.metric_map_m,
                            scene_mgr.hfov,scene_mgr.vfov)
                        metric_debug.append({'id':o.track_id,'class':o.class_name,
                            'estimated_surface_m_UNVERIFIED':g.surface_depth_m_unverified,
                            'estimated_visible_width_m_UNVERIFIED':g.visible_width_m_unverified,
                            'estimated_visible_height_m_UNVERIFIED':g.visible_height_m_unverified,
                            'volume_m3':None,'status':g.status})
                semantic_result = surface_worker.latest.get() if surface_worker is not None else None
                objects.extend(semantic_objects.project(
                    semantic_result, depth_result, time.monotonic_ns(), objects,
                    frame_width=int(cfg["camera"]["width"]),
                    frame_height=int(cfg["camera"]["height"])))
                if mixer.sound_style == "real_samples":
                    audio_objects = [
                        replace(obj, distance_band="UNKNOWN", proximity_strength=None)
                        if obj.relative_depth is None else obj for obj in objects
                    ]
                elif depth_required:
                    audio_objects=[o for o in objects if o.relative_depth is not None]
                else:
                    audio_objects=objects
                if now-last_scene_debug>5:
                    last_scene_debug=now
                    print('SCENE_AUDIO',json.dumps([{
                        'id':o.track_id,'class':o.class_name,
                        'azimuth_deg':round(o.azimuth_deg,1),
                        'band_qualitative':o.distance_band,
                        'distance_method':o.depth_method,
                        'apparent_motion':o.apparent_motion}
                        for o in audio_objects],ensure_ascii=False),flush=True)
                    print('SCENE_MEASUREMENTS',json.dumps([r for r in
                        (measurement_record(o) for o in objects) if r is not None],
                        ensure_ascii=False),flush=True)
                    if metric_debug:
                        print('METRIC_ESTIMATES_UNVERIFIED',json.dumps(metric_debug,ensure_ascii=False),flush=True)
                # Mô tả dài chỉ bật khi người dùng chọn.
                if speech_mode == "descriptions":
                    for track_id, phrase in narrator.candidates(objects):
                        tts.announce(track_id,phrase)
                scene_meter.record()
            # Cảnh báo hệ thống vẫn phát thành tiếng NGAY CẢ KHI không phát hiện vật thể.
            frame_status=cam.status()
            dark=bool(frame_status["frame_health"] and
                      frame_status["frame_health"].get("suspected_blank_or_dark"))
            enough_camera_frames = cam.meter.processed() >= 8
            observed_fps=frame_status.get("observed_capture_fps")
            slow_camera=(enough_camera_frames and observed_fps is not None and
                         observed_fps<float(frame_status.get("minimum_usable_fps",5)))
            if frame_status.get("frame_size_mismatch"):
                dark=True  # các pixel sai kích thước không thể được mô-đun nhận thức phía sau tin cậy.
            system_state,changed=health_state.update(now,cam.last_frame_received_at,
                                               last_detection_time,dark=dark,slow=slow_camera)
            if (system_state=="READY" and depth and
                cfg["depth"].get("require_fresh_depth_for_audio",True)):
                dep_now=dep_worker.latest.get()
                depth_age_ms=((time.monotonic_ns()-dep_now.timestamp_ns)/1e6) if dep_now else float('inf')
                if depth_age_ms>float(cfg["depth"].get("max_frame_gap_ms",750)):
                    system_state="DEPTH_STALE"
                    changed=(mixer.diagnostic().get("health_state")!=system_state)
            # Cảnh báo hình ảnh P12 hoạt động ĐỘC LẬP với khung giới hạn YOLO và
            # vẫn nghe độc lập nếu TTS của Windows đang bận hoặc gặp lỗi.
            # Kết quả cũ của bộ nhận diện hoặc độ sâu không được làm mất mặt nạ tường mới.
            # Độ tin cậy của máy quay được đánh giá riêng với tình trạng bộ nhận diện.
            frame_time=frame_status.get("last_frame_age_ms")
            camera_reliable=(not dark and not frame_status.get("frame_size_mismatch")
                and frame_time is not None and float(frame_time)<1200
                and frame_status.get("usable_frame_seen",False))
            path_depth=dep_worker.latest.get() if dep_worker else None
            sr=surface_worker.latest.get() if surface_worker is not None else None
            perception_now=time.monotonic()
            depth_age=(perception_now-path_depth.timestamp_ns/1e9) if path_depth is not None else float('inf')
            fresh_depth=(camera_reliable and path_depth is not None
                and 0<=depth_age<=cfg["depth"].get("max_frame_gap_ms",1200)/1000)
            metric_fresh=bool(fresh_depth and path_depth.metric_map_m is not None)
            relative_fresh=fresh_depth and not metric_fresh
            if relative_fresh and path_depth.sequence!=last_path_sequence:
                last_path_sequence=path_depth.sequence
                path_monitor.update(path_depth.map_01)
            elif not relative_fresh and path_monitor.last_key is not None:
                path_monitor.invalidate()

            # Chỉ ghép mặt nạ và độ sâu lấy mẫu độc lập khi chúng
            # tham chiếu cùng khung hình máy quay. Dùng lại mặt nạ cho tới khi có suy luận mới.
            semantic_alert=None
            max_surface_age=float(surface_cfg.get('max_age_s',2))
            fresh_semantic=(camera_reliable and sr is not None and
                0<=perception_now-sr.timestamp_ns/1e9<=max_surface_age)
            if fresh_semantic:
                matching_metric=metric_fresh and path_depth.sequence==sr.sequence
                if sr.sequence!=last_semantic_sequence or (matching_metric and not semantic_depth_matched):
                    surface_candidate=evaluate_surface_hypotheses(
                        sr.regions,path_depth.metric_map_m if matching_metric else None,
                        min_conf=surface_cfg.get('min_confidence',.42),
                        wall_min_conf=surface_cfg.get('wall_min_confidence',.52))
                    cached_semantic_alert=surface_wall_confirmation.observe(
                        sr.sequence,surface_candidate)
                    last_semantic_sequence=sr.sequence
                    semantic_depth_matched=matching_metric
                    if (cached_semantic_alert is not None and
                            cached_semantic_alert.status in ('POSSIBLE_OBSTRUCTION',
                                                             'PAIRED_WALLS_CANDIDATE')):
                        print('SURFACE_HYPOTHESIS',json.dumps(cached_semantic_alert.__dict__,
                              ensure_ascii=False),flush=True)
                semantic_alert=cached_semantic_alert
            corridor_candidate=bool(fresh_semantic and semantic_alert is not None and
                                    semantic_alert.corridor_candidate)
            if (corridor_candidate and sr.sequence!=last_corridor_sequence):
                print('CORRIDOR_HYPOTHESIS',json.dumps(semantic_alert.__dict__,
                      ensure_ascii=False),flush=True)
                last_corridor_sequence=sr.sequence

            perception_key=(camera_reliable,
                            sr.sequence if fresh_semantic else None,
                            semantic_depth_matched if fresh_semantic else False,
                            path_depth.sequence if fresh_depth else None,
                            corridor_candidate)
            if perception_key!=last_perception_key:
                current_assessment=decide_hazard(
                    camera_reliable=camera_reliable,semantic=semantic_alert,
                    semantic_fresh=fresh_semantic,
                    metric_map=path_depth.metric_map_m if metric_fresh else None,
                    metric_fresh=metric_fresh,relative=path_monitor.current,
                    relative_fresh=relative_fresh,
                    corridor_candidate=corridor_candidate)
                source=current_assessment.source
                if source=='SEGMENTATION_UNVERIFIED':
                    assessment_observed_at=sr.timestamp_ns/1e9
                elif source in ('METRIC_DEPTH_UNVERIFIED','RELATIVE_DEPTH_UNCALIBRATED'):
                    assessment_observed_at=path_depth.timestamp_ns/1e9
                else:
                    assessment_observed_at=None
                last_perception_key=perception_key

            assessment=hazard_latch.update(current_assessment,perception_now,assessment_observed_at)
            mixer.set_visual_hazard(assessment.status,assessment.direction)
            speech_key=(assessment.status,assessment.direction,assessment.label)
            current_key=(*speech_key,assessment.source)
            if current_key!=last_hazard_key:
                print('VISUAL_HAZARD',json.dumps(assessment.__dict__,ensure_ascii=False),flush=True)
            identity_ready = (camera_reliable and system_state in ("READY", "DEPTH_STALE")
                              and det is not None and 0 <= perception_now - det.timestamp_ns/1e9 <= .75)
            if tts.enabled:
                prior_speech_key=alert_speech.pending_key
                phrase=alert_speech.candidate(assessment,system_state,perception_now)
                corridor_phrase=(None if front_only else corridor_speech.candidate(
                    corridor_candidate,perception_now,semantic_walls=True))
                if prior_speech_key != alert_speech.pending_key:
                    cancel=getattr(tts,"cancel",None)
                    if cancel is not None:
                        cancel(-952)
                if phrase is not None:
                    tts.announce_urgent(-952,phrase)
                elif corridor_phrase is not None:
                    tts.announce_urgent(-953,corridor_phrase)
                if object_speech is not None:
                    if new_scene or not identity_ready:
                        object_speech.observe(objects if identity_ready else (), perception_now)
                    identity = object_speech.candidate(perception_now) if identity_ready and phrase is None and corridor_phrase is None else None
                    if identity is not None and tts.announce_identity(*identity):
                        label, name = identity
                        object_speech.mark_announced(label, perception_now)
                        print("OBJECT_IDENTITY_SPEECH", json.dumps({"class": label, "text": name},
                                                                   ensure_ascii=False), flush=True)
            last_hazard_key=current_key
            # HealthState chỉ theo dõi máy quay/bộ nhận diện; DEPTH_STALE là một
            # là trạng thái tạm thời bổ sung. Khôi phục READY trong bộ trộn khi
            # độ sâu hoạt động lại (P8 có thể bị kẹt và lặp cảnh báo cũ).
            if mixer.diagnostic().get('health_state') != system_state:
                changed=True
            if changed:
                print("DEVICE_HEALTH",system_state,flush=True)
                mixer.set_health_state(system_state)
            # Nhãn 2D mới vẫn có thể phát nhỏ âm thanh có hướng
            # khi dữ liệu độ sâu cũ. Độ lớn âm thanh không biểu thị khoảng cách.
            valid_2d_audio = identity_ready and mixer.sound_style == "real_samples"
            valid_3d_audio = identity_ready and system_state == "READY"
            if valid_2d_audio or valid_3d_audio:
                if new_scene or changed:
                    if system_state == "DEPTH_STALE":
                        mixer.update_scene([replace(obj, distance_band="UNKNOWN", proximity_strength=None)
                                            for obj in audio_objects])
                    else:
                        mixer.update_scene(audio_objects)
                    scene_cleared = not bool(audio_objects)
            elif not scene_cleared:
                mixer.update_scene([])
                scene_cleared = True
            # Khung xem trước chạy độc lập với bộ nhận diện: suy luận có thể chậm và
            # có thể thiếu khung hình máy quay, nhưng giao diện vẫn phải phản hồi.
            if not headless:
                frame=cam.latest.get()
                frame_seq=frame.sequence if frame is not None else -1
                if frame_seq!=last_preview_seq or now-last_preview_at>0.5:
                    last_preview_seq=frame_seq
                    last_preview_at=now
                    image=(frame.image_bgr.copy() if frame is not None else
                           np.zeros((int(cfg["camera"]["height"]),int(cfg["camera"]["width"]),3),np.uint8))
                    h,w=image.shape[:2]
                    if (last_detection_time is not None and now-last_detection_time<0.75
                            and frame is not None and not dark):
                        draw_detection_measurements(image,objects)
                    if semantic_alert is not None and semantic_alert.status=='POSSIBLE_OBSTRUCTION':
                        kind=OBSTACLE_NAMES_VI.get(semantic_alert.label,'vật cản')
                        where={'LEFT':'bên trái','RIGHT':'bên phải','FRONT':'phía trước'}.get(semantic_alert.direction,'')
                        put_unicode_text(image,f'CÓ THỂ CÓ {kind.upper()} {where.upper()}'.strip(),
                                         (8,105),font_scale=.6,color_bgr=(0,60,255),thickness=2)
                    if corridor_candidate:
                        put_unicode_text(image,'GIẢ THUYẾT: BỀ MẶT HAI BÊN - CHƯA BIẾT ĐỘ RỘNG',
                                         (8,128),font_scale=.55,color_bgr=(0,180,255),thickness=2)
                    if metric_debug and frame is not None and not dark:
                        estimated_by_id={item['id']:item for item in metric_debug}
                        for obj in objects:
                            record=estimated_by_id.get(obj.track_id)
                            if not record or record['estimated_surface_m_UNVERIFIED'] is None:
                                continue
                            x1,y1,x2,y2=obj.bbox_xyxy_norm
                            x=int(x1*w);y=min(h-15,max(125,int(y2*h)+19))
                            z=record['estimated_surface_m_UNVERIFIED']
                            width=record['estimated_visible_width_m_UNVERIFIED']
                            height=record['estimated_visible_height_m_UNVERIFIED']
                            label=f'ƯỚC TÍNH ~{z:.1f}m / {width:.1f} x {height:.1f}m - CHƯA KIỂM CHỨNG'
                            put_unicode_text(image,label,(x,y),font_scale=.44,
                                             color_bgr=(0,220,255),thickness=1)
                    if depth is not None:
                        d=dep_worker.latest.get()
                        fresh_d=(d is not None and
                                 now-d.timestamp_ns/1e9 <=
                                     cfg["depth"].get("max_frame_gap_ms",750)/1000)
                        if fresh_d:
                            thumb_key = (d.sequence, w, h)
                            if thumb_key != depth_thumbnail_key:
                                depth_thumbnail = make_depth_thumbnail(d.map_01, w, h)
                                depth_thumbnail_key = thumb_key
                        draw_path_diagnostic(image, path_monitor.current,
                                             thumbnail=depth_thumbnail if fresh_d else None)
                    head_line=("KHOẢNG CÁCH: MÔ HÌNH ƯỚC TÍNH, CHƯA HIỆU CHUẨN / ÂM LƯỢNG: CHƯA BIẾT"
                               if getattr(depth,'metric_output_unverified',False) else
                               "KHOẢNG CÁCH: CHỈ TƯƠNG ĐỐI / MÉT VÀ ÂM LƯỢNG: CHƯA CÓ")
                    put_unicode_text(image,head_line,(8,22),font_scale=.48,
                                     color_bgr=(0,0,255),thickness=1)
                    hz=frame_status.get("observed_capture_fps")
                    hz=hz if hz is not None else 0.0
                    put_unicode_text(image,f"MÁY QUAY {hz:.1f}/{cfg['camera']['target_fps']} FPS | NHẬN DIỆN {det_worker.meter.recent_hz():.1f} FPS",
                                     (8,44),font_scale=.54,color_bgr=(255,220,0),thickness=2)
                    if cfg.get("inference", {}).get("runtime_device") == "cpu":
                        put_unicode_text(image,"CPU THỬ NGHIỆM - CHƯA XÁC NHẬN DÙNG ĐỂ ĐIỀU HƯỚNG",
                                         (8,64),font_scale=.46,color_bgr=(0,165,255),thickness=1)
                    if frame_status.get("frame_size_mismatch"):
                        message="SAI KÍCH THƯỚC KHUNG HÌNH: KIỂM TRA CHẾ ĐỘ MÁY QUAY ĐANG DÙNG"
                    elif frame_status.get("frame_health") and frame_status["frame_health"].get("suspected_blank_or_dark"):
                        message="MÁY QUAY TRẢ VỀ KHUNG HÌNH ĐEN: KIỂM TRA QUYỀN RIÊNG TƯ / THIẾT BỊ"
                    elif frame is None:
                        message="ĐANG CHỜ KHUNG HÌNH HỢP LỆ: KIỂM TRA THIẾT BỊ / USB"
                    elif depth is not None and system_state=="DEPTH_STALE":
                        message="DỮ LIỆU ĐỘ SÂU CŨ: CHỈ CÓ DẤU HIỆU HƯỚNG VẬT THỂ; CHƯA BIẾT KHOẢNG CÁCH"
                    elif enough_camera_frames and 0<hz<frame_status.get("minimum_usable_fps",5):
                        message="TỐC ĐỘ KHUNG HÌNH THẤP: KIỂM TRA CỔNG USB / CHẾ ĐỘ MÁY QUAY"
                    else:
                        message=None
                    if message:
                        put_unicode_text(image,message,(8,min(h-20,82)),
                                         font_scale=.53,color_bgr=(0,80,255),thickness=2)
                    cv2.imshow("BIO-ACOUSTIC 2.0",image)
                    preview_meter.record()
                if cv2.waitKey(1)&0xFF in (ord("q"),ord("Q")): break
                time.sleep(0.005)
            else:
                time.sleep(0.01)
            if now-last_report>10:
                info={"camera":cam.meter.snapshot(),"detector":det_worker.meter.snapshot(),
                      "preview":preview_meter.snapshot(),"device_health":health_state.current,
                      "camera_status":cam.status(),
                      "detector_provider":detector.provider,
                      "depth":dep_worker.meter.snapshot() if dep_worker else "DISABLED",
                      "scene":scene_meter.snapshot(),
                      "audio":output.diagnostics() if output else "DISABLED",
                      "mixer":mixer.diagnostic(),"tts":tts.diagnostics(),
                      "audio_events":audio_event_monitor.diagnostics() if audio_event_monitor else (audio_event_error or "DISABLED"),
                      "path_observation":path_monitor.current.__dict__,
                      "surface":surface_worker.meter.snapshot() if surface_worker else 'DISABLED',
                      "surface_alert":semantic_alert.__dict__ if semantic_alert else None,
                      "corridor_candidate":corridor_candidate,
                      "visual_hazard":assessment.__dict__}
                print("PERFORMANCE_MONITOR",json.dumps(info,ensure_ascii=False))
                last_report=now
    finally:
        if audio_event_monitor is not None:
            try:
                audio_event_monitor.close()
            except Exception as exc:
                audio_event_error=repr(exc)
                print("AUDIO_EVENT_MONITOR_SHUTDOWN_ERROR",audio_event_error,flush=True)
        with ExitStack() as shutdown:
            for worker in (det_worker, dep_worker, surface_worker):
                if worker is not None:
                    shutdown.callback(worker.close)
                    request_stop = getattr(worker, "request_stop", None)
                    if request_stop is not None:
                        request_stop()
            shutdown.callback(cam.close)
            shutdown.callback(tts.close)
            if output:
                shutdown.callback(output.close)
        if not headless:cv2.destroyAllWindows()
        print("SESSION_STATS",json.dumps({"platform":platform.platform(),
            "camera":cam.meter.snapshot(),"camera_status":cam.status(),
            "detector_provider":detector.provider,"detector":det_worker.meter.snapshot(),
            "depth":dep_worker.meter.snapshot() if dep_worker else "DISABLED",
            "scene":scene_meter.snapshot(),
            "preview":preview_meter.snapshot(),"device_health":health_state.current,
            "audio":output.diagnostics() if output else "DISABLED",
            "mixer":mixer.diagnostic(),"tts":tts.diagnostics(),
            "audio_events":audio_event_monitor.diagnostics() if audio_event_monitor else (audio_event_error or "DISABLED")},ensure_ascii=False))


def main():
    root=Path(__file__).resolve().parent.parent
    p=argparse.ArgumentParser()
    p.add_argument("--config",default=str(root/"configs"/("windows_spatial_audio_30fps.json" if platform.system()=="Windows" else "raspberry_pi_4.json")))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"),
                   help="Ghi đè thiết bị suy luận; chế độ auto dò CUDA rồi dùng chế độ CPU thử nghiệm.")
    p.add_argument("--cpu-profile", choices=("auto","ultralite","lite","balanced","performance"), default="auto")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--camera-device",type=int,help="Ghi đè mã máy quay trong cấu hình.")
    p.add_argument("--camera-backend",choices=["auto","dshow","msmf","v4l2"],help="Ghi đè cơ chế kết nối máy quay.")
    camera_actions=p.add_mutually_exclusive_group()
    camera_actions.add_argument("--list-cameras",action="store_true",
                                help="Dò các máy quay hiện có rồi thoát.")
    camera_actions.add_argument("--select-camera",action="store_true",
                                help="Chọn máy quay trước khi khởi chạy ứng dụng Windows.")
    p.add_argument("--camera-selection-file",type=Path,
                   help=argparse.SUPPRESS)
    p.add_argument("--camera-probe-backend",choices=["msmf","dshow"],
                   help="Giới hạn việc dò máy quay theo một cơ chế kết nối Windows.")
    p.add_argument("--camera-scan-max-index",type=int,default=9,
                   help="Mã máy quay cao nhất cần dò bằng --list-cameras/--select-camera (mặc định: 9).")
    p.add_argument("--camera-width",type=int)
    p.add_argument("--camera-height",type=int)
    p.add_argument("--camera-fps",type=int)
    p.add_argument("--camera-fourcc",help="Ví dụ: MJPG hoặc YUY2.")
    p.add_argument("--camera-no-auto-recover",action="store_true",
                   help="Giữ thiết lập máy quay thủ công, không thử các lựa chọn khác.")
    p.add_argument("--no-audio",action="store_true",help="Tắt âm thanh (không dùng trong hoạt động thông thường).")
    p.add_argument("--audio-device",type=int,help="Chỉ số thiết bị đầu ra lấy từ --list-audio-devices.")
    p.add_argument("--list-audio-devices",action="store_true")
    p.add_argument("--list-audio-input-devices",action="store_true",help="Liệt kê micrô đầu vào để nhận diện sự kiện âm thanh tùy chọn.")
    p.add_argument("--audio-input-device",type=int,help="Chỉ số micrô đầu vào dùng để nhận diện sự kiện âm thanh.")
    p.add_argument("--audio-events",action="store_true",help="Bật tính năng nhận diện sự kiện âm thanh bằng YAMNet.")
    p.add_argument("--audio-test",action="store_true",help="Phát thử âm thanh 3D riêng, không cần máy quay hoặc YOLO.")
    p.add_argument("--audio-demo-wav",help="Ghi riêng tệp WAV minh họa hai kênh; không cần thiết bị âm thanh.")
    p.add_argument("--audio-moving-demo-wav",help="Ghi ví dụ âm thanh hai kênh tổng hợp cho xe đang di chuyển.")
    p.add_argument("--speech",action="store_true",help="Bật giọng nói tiếng Việt")
    p.add_argument("--speech-mode", choices=("alerts_only", "objects_and_alerts", "descriptions"),
                   help="Ghi đè chính sách đọc lời đã cấu hình")
    p.add_argument("--seconds",type=int,default=0)
    p.add_argument("--check",action="store_true",help="Chỉ kiểm tra cấu hình và tài nguyên; không mở máy quay/thiết bị ONNX.")
    args=p.parse_args()
    if args.list_audio_devices:
        from .audio_demo import list_output_devices
        list_output_devices()
        return
    if args.list_audio_input_devices:
        import sounddevice as sd
        for index,device in enumerate(sd.query_devices()):
            if int(device.get("max_input_channels",0))>0:
                print(f"{index}: {device['name']} | đầu_vào={device['max_input_channels']} | tần_số_mặc_định={device['default_samplerate']}")
        return
    if args.camera_selection_file is not None and not args.select_camera:
        p.error("--camera-selection-file cần đi cùng --select-camera")
    selected_camera=None
    if args.list_cameras or args.select_camera:
        if not 0 <= args.camera_scan_max_index <= 31:
            p.error("--camera-scan-max-index phải nằm trong khoảng từ 0 đến 31.")
        camera_cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))["camera"]
        import cv2
        from .camera_utils import available_cameras
        probe_backends=([args.camera_probe_backend]
                        if args.camera_probe_backend else None)
        camera_rows=available_cameras(cv2,camera_cfg,args.camera_scan_max_index,probe_backends)
        requested_size=(int(camera_cfg["width"]),int(camera_cfg["height"]))
        if not camera_rows:
            print("Không máy quay nào trả về khung hình. Kiểm tra quyền riêng tư máy quay của Windows, nguồn Camo/máy quay USB và kết nối.")
            return
        print("Dò máy quay (mỗi thiết bị một khung hình; không xác minh tốc độ khung hình duy trì liên tục):")
        for number,row in enumerate(camera_rows,1):
            labels=[f"{row['width']}x{row['height']}",row["backend"].upper()]
            if row["requested_size_matches"]:
                labels.append("kích thước yêu cầu đạt")
            else:
                labels.append(f"không đạt kích thước yêu cầu {requested_size[0]}x{requested_size[1]}")
            if row["suspected_blank_or_dark"]:
                labels.append("ảnh có thể tối/trống")
            fps=row.get("fps_reported_by_driver")
            if fps:
                labels.append(f"trình điều khiển báo {fps:g} FPS")
            print(f"  [{number}] Mã máy quay {row['device']} — " + "; ".join(labels))
        if args.list_cameras:
            return
        try:
            choice=input("Chọn số thiết bị (nhấn Enter để hủy): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("Đã hủy chọn máy quay.")
            return
        if not choice:
            print("Đã hủy chọn máy quay.")
            return
        try:
            choice_index=int(choice)
        except ValueError:
            p.error(f"Chọn một số từ 1 đến {len(camera_rows)}")
        if not 1 <= choice_index <= len(camera_rows):
            p.error(f"Chọn một số từ 1 đến {len(camera_rows)}")
        selected_camera=camera_rows[choice_index-1]
        if (camera_cfg.get("strict_frame_size",False)
                and not selected_camera["requested_size_matches"]):
            p.error(f"Mã máy quay {selected_camera['device']} trả về {selected_camera['width']}x{selected_camera['height']}; hồ sơ này yêu cầu {requested_size[0]}x{requested_size[1]}. Ứng dụng chưa được khởi động.")
        if args.camera_selection_file is not None:
            args.camera_selection_file.parent.mkdir(parents=True,exist_ok=True)
            args.camera_selection_file.write_text(json.dumps({
                "device":selected_camera["device"],
                "backend":selected_camera["backend"]},separators=(",",":")),
                encoding="utf-8")
            return

    cfg=read_config(args.config)
    if args.audio_events:
        cfg.setdefault("audio_events",{})["enabled"]=True
    if args.audio_input_device is not None:
        cfg.setdefault("audio_events",{})["device"]=args.audio_input_device
        cfg["audio_events"]["enabled"]=True
    if selected_camera is not None:
        cfg["camera"]["device"]=selected_camera["device"]
        cfg["camera"]["backend"]=selected_camera["backend"]
        cfg["camera"]["auto_recover"]=False
        cfg["camera"]["fallback_devices"]=[]
        print(f"Đã chọn máy quay mã {selected_camera['device']} qua {selected_camera['backend'].upper()}.")
    if args.audio_device is not None:
        cfg['audio']['device']=args.audio_device
    if args.speech:
        cfg['audio']['speech_enabled']=True
    if args.speech_mode:
        cfg['audio']['speech_mode']=args.speech_mode
    if args.audio_test or args.audio_demo_wav or args.audio_moving_demo_wav:
        from .audio_demo import play_demo,demo_to_wav,moving_car_to_wav
        if args.audio_demo_wav:
            demo_to_wav(args.audio_demo_wav,cfg['hrtf']['file'],
                        volume=cfg['audio'].get('volume',.5),hrtf_cfg=cfg['hrtf'])
        if args.audio_moving_demo_wav:
            moving_car_to_wav(args.audio_moving_demo_wav,cfg['hrtf']['file'],
                   volume=cfg['audio'].get('volume',.5),hrtf_cfg=cfg['hrtf'])
        if args.audio_test:
            play_demo(cfg['hrtf']['file'],device=cfg['audio'].get('device'),
                      volume=cfg['audio'].get('volume',.5),hrtf_cfg=cfg['hrtf'])
        return
    if args.camera_device is not None: cfg["camera"]["device"]=args.camera_device
    if args.camera_backend is not None: cfg["camera"]["backend"]=args.camera_backend
    for key,arg in (("width",args.camera_width),("height",args.camera_height),
                    ("target_fps",args.camera_fps),("fourcc",args.camera_fourcc)):
        if arg is not None:cfg["camera"][key]=arg
    if args.camera_no_auto_recover or any(x is not None for x in (args.camera_device,args.camera_backend,
                                                       args.camera_width,args.camera_height,
                                                       args.camera_fps,args.camera_fourcc)):
        cfg["camera"]["auto_recover"]=False
    if args.check:
        from hashlib import sha256
        check_files=[cfg["detector"]["model"],cfg["hrtf"]["file"]]
        if cfg.get("audio_events",{}).get("enabled"):
            event_model=Path(cfg["audio_events"]["model"])
            check_files.extend((str(event_model),cfg["audio_events"]["labels"],
                                str(event_model.with_name("yamnet.data"))))
        for key in check_files:
            print(Path(key).name,sha256(Path(key).read_bytes()).hexdigest())
        print("Cấu hình/tài nguyên: ĐẠT. Suy luận ONNX, thiết bị âm thanh và máy quay: CHƯA KIỂM TRA.")
    else:
        from .singleton import SingleInstance,AlreadyRunning
        try:
            with SingleInstance():
                if args.device is not None:
                    from .hardware import configure_device
                    cfg, reason = configure_device(cfg, args.device, cpu_profile=args.cpu_profile)
                    selected = cfg["inference"]["runtime_device"]
                    print("AI_DEVICE", selected.upper(), reason, flush=True)
                    if selected == "cpu":
                        print("CPU THỬ NGHIỆM: nhận biết chậm hơn; chưa xác nhận dùng để điều hướng.", flush=True)
                execute(cfg,args.headless,args.no_audio,args.seconds)
        except AlreadyRunning as exc:
            p.error(str(exc))
        except RuntimeError as exc:
            if any(s in str(exc).lower() for s in ("not enough memory","out of memory","cpu_memory_low","defaultcpuallocator")):
                from .hardware import memory_status
                print("MEMORY_FAILURE", memory_status(), flush=True)
                print("Thử --device cpu --cpu-profile ultralite; đóng các ứng dụng khác và bật bộ nhớ ảo do hệ thống quản lý. Vẫn cần đủ cả ba mô hình.", flush=True)
            raise

if __name__=="__main__":main()

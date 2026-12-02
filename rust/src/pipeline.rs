use crate::{
    camera::{CameraItem, FrameSource, frame_health},
    config::{Profile, SpeechMode, TrackerConfig},

    depth::DepthMap,
    detector::{Bounds, COCO_LABELS, Detection, bbox_iou},
    engines::Engines,
    hazard::{corridor_candidate as depth_corridor_candidate, Direction, HazardMonitor, HazardState, RelativeSample, observe_depth},
    live_audio::OutputHandle,
    preview::{PreviewHandle, Capture, ResultFrame, Overlay},
    narration::{
        AlertSpeechPolicy, AnnouncementPolicy, CorridorSpeechPolicy, DistanceBand, HazardObservation, ObjectSpeechPolicy,
        SpeechObservation,
    },
    semantic::{cue_label, metric_hypothesis, obstacle_name},
    spatial::render_object_cue,
    windows_models::Region,
};
use anyhow::{Context, Result, anyhow, ensure};
use image::RgbImage;
use serde_json::{Value, json};
use std::{
    collections::{HashSet, VecDeque},
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::sync_channel,
    },
    thread,
    time::{Duration, Instant},
};

struct Frame {
    seq: u64,
    at: Instant,
    pixels: Option<Arc<RgbImage>>,
    scene: Option<String>,
    status: &'static str,
    epoch: u64,
    usable_fps: Option<f64>,
}

struct DepthOutput {
    sample: RelativeSample,
    captured_at: Instant,
    map: DepthMap,
    estimated_meters: Option<DepthMap>,
}

type DepthSlot = Arc<Mutex<Option<Arc<DepthOutput>>>>;
type DetectorSlot = Arc<Mutex<Option<(Instant, u64)>>>;
struct SemanticOutput {
    captured_at: Instant,
    camera_epoch: u64,
    hint: Option<(&'static str, &'static str)>,
    paired_walls: bool,
    detections: Vec<Detection>,
}

type SemanticSlot = Arc<Mutex<Option<Arc<SemanticOutput>>>>;
const SUPPLEMENTARY_CLASS_OFFSET: i32 = COCO_LABELS.len() as i32;
const LIVE_RESULT_MAX_AGE: Duration = Duration::from_millis(750);

fn semantic_paired_walls(regions: &[Region]) -> bool {
    let mut left_inner=0.0_f32;
    let mut right_inner=1.0_f32;
    let mut left_seen=false;
    let mut right_seen=false;
    for item in regions {
        if !matches!(item.class_name.as_str(), "wall" | "corner of wall")
            || item.confidence < 0.48 || item.mask_fraction_of_image < 0.02
            || item.box_xyxy[3]-item.box_xyxy[1] < 0.22 {
            continue;
        }
        let center=(item.box_xyxy[0]+item.box_xyxy[2])*0.5;
        if item.walkway_direction==Some("LEFT") && center < 0.48 {
            left_inner=left_inner.max(item.box_xyxy[2]);
            left_seen=true;
        } else if item.walkway_direction==Some("RIGHT") && center > 0.52 {
            right_inner=right_inner.min(item.box_xyxy[0]);
            right_seen=true;
        }
    }
    left_seen && right_seen && right_inner-left_inner > 0.08
        && right_inner-left_inner < 0.90
}

fn merge_detections(detections: &mut Vec<Detection>, supplementary: &[Detection]) {
    for candidate in supplementary {
        let duplicate = detections.iter().any(|item| {
            let same_label = item.class_name == candidate.class_name
                || matches!(
                    (item.class_name, candidate.class_name),
                    ("car" | "bus" | "truck" | "motorcycle", "vehicle") | ("dining table", "table")
                );
            same_label && bbox_iou(item.box_xyxy, candidate.box_xyxy) >= 0.45
        });
        if !duplicate {
            detections.push(candidate.clone());
        }
    }
}

#[derive(Default)]
struct Latest {
    value: Mutex<Option<Arc<Frame>>>,
    changed: Condvar,
}
impl Latest {
    fn write(&self, frame: Frame) {
        *self.value.lock().expect("capture slot") = Some(Arc::new(frame));
        self.changed.notify_all();
    }
    fn after(&self, sequence: u64, stop: &AtomicBool) -> Option<Arc<Frame>> {
        let slot = self.value.lock().expect("capture slot");
        let (slot, _) = self
            .changed
            .wait_timeout_while(slot, Duration::from_millis(100), |item| {
                !stop.load(Ordering::Relaxed)
                    && item.as_ref().is_none_or(|frame| frame.seq <= sequence)
            })
            .expect("capture slot");
        slot.as_ref().filter(|frame| frame.seq > sequence).cloned()
    }
}

struct Track {
    id: u64,
    detection: Detection,
    frame: u64,
    hits: u64,
}
struct Tracker {
    config: TrackerConfig,
    items: Vec<Track>,
    next_id: u64,
}
impl Tracker {
    fn advance(&mut self, frame: u64, detections: Vec<Detection>) {
        self.items
            .retain(|track| frame.saturating_sub(track.frame) <= self.config.max_age_frames);
        let mut assigned = HashSet::new();
        for mut detection in detections {
            let candidate = self
                .items
                .iter_mut()
                .filter(|track| {
                    !assigned.contains(&track.id)
                        && track.detection.class_name == detection.class_name
                })
                .max_by(|a, b| {
                    bbox_iou(a.detection.box_xyxy, detection.box_xyxy)
                        .total_cmp(&bbox_iou(b.detection.box_xyxy, detection.box_xyxy))
                });
            if let Some(track) = candidate.filter(|track| {
                bbox_iou(track.detection.box_xyxy, detection.box_xyxy) >= self.config.iou_threshold
            }) {
                let alpha = self.config.smooth;
                for (value, previous) in detection.box_xyxy.iter_mut().zip(track.detection.box_xyxy)
                {
                    *value = previous * (1.0 - alpha) + *value * alpha;
                }
                track.detection = detection;
                track.frame = frame;
                track.hits += 1;
                assigned.insert(track.id);
            } else {
                let id = self.next_id;
                self.next_id += 1;
                self.items.push(Track {
                    id,
                    detection,
                    frame,
                    hits: 1,
                });
                assigned.insert(id);
            }
        }
    }
}

fn coordinates([x0, y0, x1, y1]: Bounds, horizontal: f32, vertical: f32) -> (f32, f32) {
    let angle = |offset: f32, fov: f32| {
        (offset * (fov.to_radians() / 2.0).tan())
            .atan()
            .to_degrees()
    };
    (
        angle(x0 + x1 - 1.0, horizontal),
        angle(1.0 - y0 - y1, vertical),
    )
}

fn audio_band(value: Option<f32>, profile: &Profile) -> DistanceBand {
    match value {
        Some(v) if v >= profile.scene.depth_near => DistanceBand::Near,
        Some(v) if v >= profile.scene.depth_mid => DistanceBand::Mid,
        Some(_) => DistanceBand::Far,
        None => DistanceBand::Unknown,
    }
}

pub fn run(
    profile: &Profile,
    mut source: Box<dyn FrameSource>,
    models: Engines,
    seconds: u64,
    cue_dir: Option<&Path>,
    playback: Option<OutputHandle>,
    preview: Option<PreviewHandle>,
) -> Result<()> {
    let Engines { mut detector, depth, semantics } = models;
    let cue_config = if let Some(dir) = cue_dir {
        let recordings = profile
            .audio
            .real_sounds_dir
            .as_ref()
            .context("Hồ sơ này không có danh mục bản thu")?
            .clone();
        std::fs::create_dir(dir)
            .with_context(|| format!("Tạo thư mục âm báo {}", dir.display()))?;
        Some((dir.to_path_buf(), recordings))
    } else {
        None
    };
    let stop = preview.as_ref().map(|view| view.stop.clone())
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let requested_stop = stop.clone();
    ctrlc::set_handler(move || requested_stop.store(true, Ordering::Relaxed))?;
    let detector_run = Arc::new(ort::session::RunOptions::new()?);
    let depth_run = Arc::new(ort::session::RunOptions::new()?);
    let semantic_run = Arc::new(ort::session::RunOptions::new()?);
    let latest = Arc::new(Latest::default());
    let usable = Arc::new(AtomicU64::new(0));
    let completed_depth = Arc::new(AtomicU64::new(0));
    let completed_semantics = Arc::new(AtomicU64::new(0));
    let depth_result = DepthSlot::default();
    let detector_result = DetectorSlot::default();
    let semantic_result = SemanticSlot::default();
    let sensor_samples: Arc<Mutex<Option<crate::sensors::SensorSample>>> =
        Arc::new(Mutex::new(None));
    let semantic_age = Duration::from_secs_f64(
        profile.surfaces.get("max_age_s").and_then(Value::as_f64)
            .filter(|value| value.is_finite() && *value > 0.0 && *value <= 10.0).unwrap_or(2.0)
    );
    let started = Instant::now();
    let source_label = source.label();
    println!(
        "{}",
        json!({"event":"session_started","source":source_label,
        "detector_provider":detector.provider(), "depth_provider":depth.as_ref().map(|model| model.provider()),
        "semantic_provider":semantics.as_ref().map(|model| model.provider()),
        "camera_requested":[profile.camera.width, profile.camera.height, profile.camera.target_fps],
        "speech":if playback.is_some() { "native_output" } else { "candidates_only" },
        "cue_output":cue_dir.map(|dir| dir.display().to_string())})
    );

    #[cfg(target_os = "linux")]
    let sensor_thread = if profile.sensors.enabled {
        let sensor_slot=Arc::clone(&sensor_samples);
        let sensor_stop=Arc::clone(&stop);
        let bus_number=profile.sensors.i2c_bus;
        let poll_period=Duration::from_secs_f64(1.0/profile.sensors.poll_hz);
        let sensor_stale_after=Duration::from_secs_f64(profile.sensors.stale_after_s);
        Some(thread::spawn(move || {
            use crate::sensors::LinuxSensorSampler;
            let origin=Instant::now();
            match LinuxSensorSampler::open(bus_number) {
                Ok((mut sampler,errors)) => {
                    sampler.set_stale_after(sensor_stale_after);
                    println!("{}",json!({"event":"pi_corridor_sensors",
                        "state":if errors.is_empty(){"READY"}else{"PARTIAL"},
                        "errors":errors,"mounting_calibrated":"CONFIGURED_SEPARATELY"}));
                    let mut next=Instant::now();
                    while !sensor_stop.load(Ordering::Relaxed) {
                        let sample=sampler.sample(origin.elapsed());
                        *sensor_slot.lock().expect("sensor slot")=Some(sample);
                        next+=poll_period;
                        let now=Instant::now();
                        if next<=now { next=now+poll_period; }
                        thread::sleep(next.saturating_duration_since(Instant::now()));
                    }
                    if let Err(error)=sampler.close() {
                        eprintln!("{}",json!({"event":"pi_corridor_sensor_close_error","error":error.to_string()}));
                    }
                }
                Err(error) => {
                    eprintln!("{}",json!({"event":"pi_corridor_sensors","state":"UNAVAILABLE",
                        "error":error.to_string()}));
                }
            }
        }))
    } else {
        None
    };
    #[cfg(not(target_os = "linux"))]
    let sensor_thread: Option<thread::JoinHandle<()>> = None;

    let cam_thread = {
        let (latest, stop, usable) = (latest.clone(), stop.clone(), usable.clone());
        let preview = preview.clone();
        let config = profile.camera.clone();
        thread::spawn(move || -> Result<()> {
            let mut seq = 0;
            let mut last_status = "";
            let mut last_scene = None::<String>;
            let mut epoch = 0;
            let mut cadence = VecDeque::with_capacity(24);
            while !stop.load(Ordering::Relaxed) {
                let result = source.read();
                let at = Instant::now();
                seq += 1;
                let (pixels, scene, status) = match result {
                    Ok(CameraItem::Image { pixels, scene }) => {
                        if config.strict_frame_size
                            && pixels.dimensions() != (config.width, config.height)
                        {
                            (None, scene, "FRAME_SIZE_MISMATCH")
                        } else if frame_health(&pixels).dark {
                            (None, scene, "CAMERA_DARK")
                        } else {
                            usable.fetch_add(1, Ordering::Relaxed);
                            (Some(pixels), scene, "READY")
                        }
                    }
                    Ok(CameraItem::ReadError) => (None, None, "CAMERA_READ_ERROR"),
                    Err(error) => {
                        stop.store(true, Ordering::Relaxed);
                        latest.changed.notify_all();
                        return Err(error);
                    }
                };
                if status != last_status || scene != last_scene {
                    epoch = seq;
                    cadence.clear();
                }
                if status == "READY" {
                    if cadence.len() == 24 {
                        cadence.pop_front();
                    }
                    cadence.push_back(at);
                }
                let usable_fps = cadence
                    .front()
                    .filter(|_| cadence.len() >= 8)
                    .and_then(|first| {
                        let span = at.duration_since(*first).as_secs_f64();
                        (span > 0.0).then(|| (cadence.len() - 1) as f64 / span)
                    });
                if status != last_status {
                    println!(
                        "{}",
                        json!({"event":"camera_state","state":status,"sequence":seq,
                                           "t_s":started.elapsed().as_secs_f64()})
                    );
                }
                last_status = status;
                last_scene.clone_from(&scene);
                if let Some(view) = &preview {
                    view.camera(Capture { image: pixels.clone(), epoch, at, fps: usable_fps, status });
                }
                latest.write(Frame {
                    seq,
                    at,
                    pixels,
                    scene,
                    status,
                    epoch,
                    usable_fps,
                });
            }
            Ok(())
        })
    };
    let deadline_thread = {
        let (stop, latest, detector_run, depth_run, semantic_run) = (
            stop.clone(),
            latest.clone(),
            detector_run.clone(),
            depth_run.clone(),
            semantic_run.clone(),
        );
        let depth_result = depth_result.clone();
        let detector_result = detector_result.clone();
        let semantic_result = semantic_result.clone();
        let sensor_samples=Arc::clone(&sensor_samples);
        let sensor_config=profile.sensors.clone();
        let min_camera_fps = profile.camera.minimum_usable_fps;
        let depth_enabled = profile.depth.enabled;
        let depth_gap = Duration::from_millis(profile.depth.max_frame_gap_ms);
        let playback = playback.clone();
        let preview = preview.clone();
        let mut warnings = profile.audio.speech_enabled.then(|| {
            let mut policy = AlertSpeechPolicy::new(
                profile.audio.speech_cooldown_s,
                profile.audio.speech_repeat_s,
                profile.audio.speech_stable_s,
            );
            policy.front_only = profile.audio.speech_front_only;
            policy
        });
        let mut corridor_speech=(profile.audio.speech_enabled && !profile.audio.speech_front_only).then(|| {
            CorridorSpeechPolicy::new(1.5,60.0,2.5)
        });
        thread::spawn(move || {
            let mut hazard = HazardMonitor::new(depth_gap);
            let mut last_event = None;
            let mut previous_orientation: Option<([f64; 4], f64)> = None;
            while !stop.load(Ordering::Relaxed) {
                let now = started.elapsed();
                if seconds > 0 && now >= Duration::from_secs(seconds) {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                let camera = latest.value.lock().expect("ô lưu khung hình").clone();
                let camera_health = match camera.as_ref() {
                    Some(capture) if capture.at.elapsed() <= Duration::from_millis(1200) => {
                        match capture.status {
                            "READY"
                                if capture.usable_fps.is_some_and(|rate| rate < min_camera_fps) =>
                            {
                                "CAMERA_SLOW"
                            }
                            "READY" => "READY",
                            "CAMERA_DARK" => "CAMERA_DARK",
                            _ => "CAMERA_MISSING",
                        }
                    }
                    _ => "CAMERA_MISSING",
                };
                let epoch = camera
                    .as_ref()
                    .filter(|_| camera_health == "READY")
                    .map(|frame| frame.epoch);
                let depth = depth_result.lock().expect("ô kết quả độ sâu").clone();
                let now = started.elapsed();
                let state = hazard.update(now, epoch, depth.as_ref().map(|value| value.sample));
                let semantic=semantic_result.lock().expect("semantic slot").clone()
                    .filter(|output|epoch==Some(output.camera_epoch)
                        && output.captured_at.elapsed()<=semantic_age);
                let sensor_sample=sensor_samples.lock().expect("sensor slot").clone();
                let mut orientation_rate=None;
                if let Some(sample)=sensor_sample.as_ref() {
                    if sensor_config.mounting_calibrated && sample.bno055.calibrated {
                        if let (Some(q),Some((previous,previous_at)))=
                            (sample.bno055.quaternion_driver_order,previous_orientation)
                        {
                            let dt=sample.acquired_monotonic_s-previous_at;
                            if dt>0.0 {
                                let dot=q.iter().zip(previous).map(|(a,b)|a*b).sum::<f64>().abs();
                                let qn=q.iter().map(|v|v*v).sum::<f64>().sqrt();
                                let pn=previous.iter().map(|v|v*v).sum::<f64>().sqrt();
                                if qn>1e-6 && pn>1e-6 {
                                    orientation_rate=Some(2.0*(dot/(qn*pn)).clamp(-1.0,1.0)
                                        .acos().to_degrees()/dt);
                                }
                            }
                        }
                    }
                    if let Some(q)=sample.bno055.quaternion_driver_order {
                        if previous_orientation.is_none_or(|(_,at)|sample.acquired_monotonic_s>at) {
                            previous_orientation=Some((q,sample.acquired_monotonic_s));
                        }
                    }
                }
                let semantic_corridor=semantic.as_ref().is_some_and(|output|output.paired_walls);
                let relative_corridor=sensor_config.enabled && camera_health=="READY"
                    && state!=HazardState::DepthUnavailable
                    && depth.as_ref().is_some_and(|value|
                        depth_corridor_candidate(&value.map,orientation_rate));
                let corridor_candidate=semantic_corridor||relative_corridor;
                let hint=semantic.as_ref().and_then(|output|output.hint).filter(|(name,direction)|{
                    !(semantic_corridor && *direction!="FRONT"
                        && matches!(*name,"wall"|"corner of wall"))
                });
                let prefer_semantic = hint.is_some_and(|(_, direction)|
                    direction == "FRONT" || state.direction() != "FRONT");
                let metric = depth.as_ref().is_some_and(|value| value.estimated_meters.is_some());
                let mut effective_state=state;
                if corridor_candidate && matches!(effective_state,
                    HazardState::Possible(Direction::Left|Direction::Right)
                    |HazardState::RecentHold(Direction::Left|Direction::Right)) {
                    effective_state=HazardState::Uncertain;
                }
                let tof_front=sensor_config.enabled && sensor_config.mounting_calibrated
                    && sensor_config.use_tof_for_front_warning
                    && sensor_sample.as_ref().is_some_and(|sample|{
                        matches!(sample.vl53l1x.state,crate::sensors::SensorState::Ready
                            |crate::sensors::SensorState::Cached)
                            && sample.vl53l1x.distance_m.is_some_and(|distance|
                                distance>0.0 && distance<=sensor_config.front_tof_warning_m)
                            && sample.vl53l1x.age_s.is_some_and(|age|
                                age<=sensor_config.stale_after_s)
                    });
                let (status, direction, source, label) = if tof_front {
                    ("POSSIBLE_OBSTRUCTION","FRONT","VL53L1X_CALIBRATED_MOUNT","near range")
                } else if prefer_semantic {
                    let (name, direction) = hint.expect("bằng chứng ngữ nghĩa đã chọn");
                    ("POSSIBLE_OBSTRUCTION", direction, "SEGMENTATION_UNVERIFIED", name)
                } else if effective_state.status() == "POSSIBLE_OBSTRUCTION" && metric {
                    (effective_state.status(), effective_state.direction(), "METRIC_DEPTH_UNVERIFIED", "surface")
                } else {
                    (effective_state.status(), effective_state.direction(), effective_state.source(), effective_state.label())
                };
                let det = *detector_result.lock().expect("ô kết quả bộ nhận diện");
                let health = match (camera_health, epoch) {
                    ("READY", Some(epoch))
                        if !det.is_some_and(|(at, captured_epoch)| {
                            captured_epoch == epoch && at.elapsed() <= Duration::from_millis(1200)
                        }) =>
                    {
                        "DETECTOR_STALE"
                    }
                    ("READY", _) if depth_enabled && state == HazardState::DepthUnavailable => {
                        "DEPTH_STALE"
                    }
                    (_, _) => camera_health,
                };
                let key = (status, direction, source, label, health, corridor_candidate);
                if let Some(view) = &preview { view.hazard(status, direction, label, corridor_candidate); }
                if last_event != Some(key) {
                    println!(
                        "{}",
                        json!({"event":"hazard","t_s":now.as_secs_f64(),
                        "status":status,"direction":direction,"source":source,
                        "label":label,"device_health":health,
                        "corridor_candidate":corridor_candidate,
                        "corridor_sensor_sample":sensor_sample})
                    );
                    last_event = Some(key);
                }
                let warning_text=warnings.as_mut().and_then(|policy| {
                    policy.candidate(
                        HazardObservation {
                            status,
                            direction,
                            label,
                        },
                        health,
                        now.as_secs_f64(),
                    )
                });
                let corridor_text=corridor_speech.as_mut()
                    .and_then(|policy|policy.candidate(
                        corridor_candidate,now.as_secs_f64(),semantic_corridor));
                if let Some(text)=warning_text {
                    let playback_queued = playback.as_ref().map(|output| {
                        output.speech(text.clone(), Instant::now() + Duration::from_secs(3), true)
                    });
                    println!(
                        "{}",
                        json!({"event":"speech_candidate","kind":"warning",
                        "t_s":now.as_secs_f64(),"text":text,"playback_queued":playback_queued})
                    );
                } else if let Some(text)=corridor_text {
                    let playback_queued=playback.as_ref().map(|output| {
                        output.speech(text.clone(),Instant::now()+Duration::from_secs(6),false)
                    });
                    println!("{}",json!({"event":"speech_candidate","kind":"corridor",
                        "t_s":now.as_secs_f64(),"text":text,"playback_queued":playback_queued}));
                }
                thread::sleep(Duration::from_millis(40));
            }
            let _ = detector_run.terminate();
            let _ = depth_run.terminate();
            let _ = semantic_run.terminate();
            latest.changed.notify_all();
        })
    };
    let depth_thread = depth.map(|mut model| {
        let (stop, latest, depth_result, depth_run) = (
            stop.clone(),
            latest.clone(),
            depth_result.clone(),
            depth_run.clone(),
        );
        let (depth_hz, completed) = (profile.depth.update_hz, completed_depth.clone());
        thread::spawn(move || -> Result<()> {
            let mut sequence = 0;
            let mut next_at = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                if let Some(wait) = next_at.checked_duration_since(Instant::now()) {
                    thread::sleep(wait.min(Duration::from_millis(50)));
                    continue;
                }
                let Some(frame) = latest.after(sequence, &stop) else {
                    continue;
                };
                sequence = frame.seq;
                let Some(pixels) = &frame.pixels else {
                    continue;
                };
                next_at = Instant::now() + Duration::from_secs_f64(1.0 / depth_hz);
                match model.infer(pixels, Some(&depth_run)) {
                    Ok(result) => {
                        let sample = RelativeSample {
                            sequence: frame.seq,
                            camera_epoch: frame.epoch,
                            captured_at: frame.at.duration_since(started),
                            observation: result.estimated_meters.as_ref().map_or_else(|| observe_depth(&result.map), metric_hypothesis),
                        };
                        completed.fetch_add(1, Ordering::Relaxed);
                        *depth_result.lock().expect("depth slot") = Some(Arc::new(DepthOutput {
                            sample,
                            captured_at: frame.at,
                            map: result.map,
                            estimated_meters: result.estimated_meters,
                        }));
                    }
                    Err(_) if stop.load(Ordering::Relaxed) => break,
                    Err(error) => {
                        stop.store(true, Ordering::Relaxed);
                        return Err(error.context("Luồng nền độ sâu"));
                    }
                }
            }
            Ok(())
        })
    });

    let semantic_thread = semantics.map(|mut model| {
        let (stop, latest, run, completed) = (
            stop.clone(), latest.clone(), semantic_run.clone(), completed_semantics.clone()
        );
        let current_semantics = semantic_result.clone();
        thread::spawn(move || -> Result<()> {
            let mut sequence = 0;
            let mut next = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                if let Some(wait) = next.checked_duration_since(Instant::now()) {
                    thread::sleep(wait.min(Duration::from_millis(50)));
                    continue;
                }
                let Some(frame) = latest.after(sequence, &stop) else { continue; };
                sequence = frame.seq;
                let Some(pixels) = &frame.pixels else { continue; };
                next = Instant::now() + Duration::from_secs_f64(1.0 / model.update_hz);
                match model.infer(pixels, Some(&run)) {
                    Ok(regions) if !stop.load(Ordering::Relaxed) => {
                        completed.fetch_add(1, Ordering::Relaxed);
                        let epoch = latest.value.lock().expect("capture slot").as_ref().map(|sample| sample.epoch);
                        let fresh = epoch == Some(frame.epoch) && frame.at.elapsed() <= semantic_age;
                        if fresh {
                            let paired_walls=semantic_paired_walls(&regions);
                            let mut hint = regions.iter().filter_map(|item| {
                                let name = obstacle_name(&item.class_name)?;
                                let direction = item.walkway_direction?;
                                let priority = item.walkway_occupancy? * item.confidence;
                                Some((name, direction, priority))
                            }).max_by(|a, b| (a.1 == "FRONT").cmp(&(b.1 == "FRONT"))
                                .then_with(|| a.2.total_cmp(&b.2))).map(|(name, direction, _)| (name, direction));
                            if paired_walls && hint.is_some_and(|(name,direction)|
                                direction!="FRONT" && matches!(name,"wall"|"corner of wall")) {
                                hint=None;
                            }
                            let detections = regions.iter().filter_map(|item| {
                                Some(Detection {
                                    class_id: SUPPLEMENTARY_CLASS_OFFSET + i32::try_from(item.class_id).ok()?,
                                    class_name: cue_label(&item.class_name)?,
                                    confidence: item.confidence,
                                    box_xyxy: item.box_xyxy,
                                })
                            }).collect();
                            *current_semantics.lock().expect("semantic slot") = Some(Arc::new(SemanticOutput {
                                captured_at: frame.at,
                                camera_epoch: frame.epoch,
                                hint,
                                paired_walls,
                                detections,
                            }));
                        }
                        println!("{}", json!({"event":"semantic_regions","frame":sequence,
                            "frame_age_s":frame.at.elapsed().as_secs_f64(),"fresh":fresh,
                            "paired_walls_candidate":if fresh {semantic_paired_walls(&regions)} else {false},
                            "regions":regions}));
                    }
                    Err(error) if !stop.load(Ordering::Relaxed) => {
                        stop.store(true, Ordering::Relaxed);
                        latest.changed.notify_all();
                        return Err(error.context("Luồng nền YOLOE"));
                    }
                    _ => break,
                }
            }
            Ok(())
        })
    });

    type Cue = (u64, &'static str, f32, Instant, bool);
    let cue_worker = if let Some((dir, recordings)) = cue_config {
        let (send, recv) = sync_channel::<Cue>(16);
        let playback = playback.clone();
        let worker = thread::spawn(move || {
            for (id, label, azimuth, expires, semantic) in recv {
                let out = dir.join(format!("track_{id:06}.wav"));
                match render_object_cue(&recordings, label, azimuth, &out) {
                    Ok(()) => {
                        let playback_queued = playback
                            .as_ref()
                            .map(|output| output.cue(out.clone(), expires));
                        println!(
                            "{}",
                            json!({"event":"object_cue_wav","track_id":id,"label":label,
                            "path":out,"playback_queued":playback_queued,
                                    "detection_source":if semantic { "YOLOE" } else { "PRIMARY" }})
                        );
                    }
                    Err(error) => eprintln!("Âm báo {label}: {error}"),
                }
            }
        });
        Some((send, worker))
    } else {
        None
    };

    let mut tracker = Tracker {
        config: profile.tracker.clone(),
        items: Vec::new(),
        next_id: 1,
    };
    let mut speech = ObjectSpeechPolicy::default();
    let mut narrator = AnnouncementPolicy::new(45.0, 60.0, 90.0);
    let mut queued_cues = HashSet::new();
    let mut detected = 0u64;
    let mut skipped = 0u64;
    let mut last_sequence = 0;
    let mut last_result_ms = 0.0;
    let result = (|| -> Result<()> {
        while !stop.load(Ordering::Relaxed) {
            let Some(frame) = latest.after(last_sequence, &stop) else {
                continue;
            };
            let raw_skipped = frame.seq.saturating_sub(last_sequence + 1);
            last_sequence = frame.seq;
            let Some(pixels) = &frame.pixels else {
                continue;
            };
            let infer_at = Instant::now();
            let mut detections = match detector.detect(pixels, Some(&detector_run)) {
                Ok(items) => items,
                Err(_) if stop.load(Ordering::Relaxed) => break,
                Err(error) => return Err(error.context("Luồng nền bộ nhận diện")),
            };
            if stop.load(Ordering::Relaxed) {
                break;
            }
            detected += 1;
            skipped += raw_skipped;
            last_result_ms = infer_at.elapsed().as_secs_f64() * 1000.0;
            let now = Instant::now();
            let gap = Duration::from_millis(profile.depth.max_frame_gap_ms);
            let capture = latest.value.lock().expect("capture slot").clone();
            let capture_status = capture
                .as_ref()
                .map_or("CAMERA_STALE", |entry| entry.status);
            let fresh = now.duration_since(frame.at) <= LIVE_RESULT_MAX_AGE
                && capture.as_ref().is_some_and(|entry| {
                    entry.status == "READY"
                        && entry.epoch == frame.epoch
                        && !entry
                            .usable_fps
                            .is_some_and(|rate| rate < profile.camera.minimum_usable_fps)
                });
            *detector_result.lock().expect("ô bộ nhận diện") = Some((frame.at, frame.epoch));
            let depth = depth_result
                .lock()
                .expect("ô kết quả độ sâu")
                .clone()
                .filter(|data| {
                    fresh
                        && data.sample.camera_epoch == frame.epoch
                        && now.duration_since(data.captured_at) <= gap
                        && data
                            .captured_at
                            .checked_duration_since(frame.at)
                            .or_else(|| frame.at.checked_duration_since(data.captured_at))
                            .is_some_and(|elapsed| elapsed <= gap)
                });
            let supplementary = semantic_result.lock().expect("semantic slot").clone()
                .filter(|output| {
                    fresh && output.camera_epoch == frame.epoch
                        && now.saturating_duration_since(output.captured_at) <= semantic_age.min(LIVE_RESULT_MAX_AGE)
                });
            if let Some(output) = &supplementary {
                merge_detections(&mut detections, &output.detections);
            }
            tracker.advance(detected, detections);
            let mut observations = Vec::new();
            let mut overlays = Vec::new();
            let mut speech_input = Vec::new();
            for track in tracker
                .items
                .iter()
                .filter(|track| track.frame == detected && track.hits >= tracker.config.min_hits)
            {
                let detection = &track.detection;
                let (azimuth, elevation) = coordinates(
                    detection.box_xyxy,
                    profile.scene.horizontal_fov_deg,
                    profile.scene.vertical_fov_deg,
                );
                let closeness = depth
                    .as_ref()
                    .and_then(|data| data.map.object_closeness(detection.box_xyxy));
                let semantic = detection.class_id >= SUPPLEMENTARY_CLASS_OFFSET;
                let cue_captured_at = if semantic {
                    supplementary.as_ref().expect("nguồn nhận diện bổ sung").captured_at
                } else {
                    frame.at
                };
                observations.push(json!({"id":track.id,"detection":detection,"azimuth_deg":azimuth,
                    "detection_source":if semantic { "YOLOE" } else { "PRIMARY" },
                                         "elevation_deg":elevation,"relative_depth":closeness,
                    "estimated_m_unverified":depth.as_ref().and_then(|sample| sample.estimated_meters.as_ref())
                        .and_then(|map| map.object_closeness(detection.box_xyxy)), "distance_m":null}));
                if fresh && (!semantic || cue_captured_at == frame.at) {
                    let name = crate::narration::name_vi(detection.class_name).unwrap_or(detection.class_name);
                    let estimate = depth.as_ref().and_then(|sample| sample.estimated_meters.as_ref())
                        .and_then(|map| map.object_closeness(detection.box_xyxy));
                    let range = estimate.map(|m| format!(" · ≈{m:.1} m (ước lượng)")).unwrap_or_default();
                    overlays.push(Overlay { bounds: detection.box_xyxy,
                        text: format!("{name} · {:.0}%{range}", detection.confidence * 100.0) });
                }
                if fresh && detection.class_id >= 0 {
                    if let Some((sender, _)) = &cue_worker {
                        if !queued_cues.contains(&track.id)
                            && sender
                                .try_send((
                                    track.id,
                                    detection.class_name,
                                    azimuth,
                                    cue_captured_at + Duration::from_secs(1),
                                    semantic,
                                ))
                                .is_ok()
                        {
                            queued_cues.insert(track.id);
                        }
                    }
                    if semantic {
                        continue;
                    }
                    speech_input.push(SpeechObservation {
                        track_id: track.id,
                        class_name: detection.class_name,
                        confidence: detection.confidence,
                        azimuth_deg: azimuth,
                        last_seen_ns: frame.at.duration_since(started).as_nanos() as u64,
                        distance_band: audio_band(closeness, profile),
                        relative_depth: closeness,
                        footprint: None,
                    });
                }
            }
            queued_cues.retain(|id| tracker.items.iter().any(|track| track.id == *id));
            let now_s = started.elapsed().as_secs_f64();
            if let Some(view) = &preview {
                view.result(ResultFrame { image: pixels.clone(), epoch: frame.epoch, at: frame.at,
                    detector_ms: last_result_ms, detector_fps: detected as f64 / now_s.max(0.001), objects: overlays });
            }
            let mut candidates = Vec::<Value>::new();
            if profile.audio.speech_enabled && !profile.audio.speech_front_only {
                match profile.audio.speech_mode {
                    SpeechMode::ObjectsAndAlerts => {
                        speech.observe(&speech_input, now_s);
                        if let Some((label, sentence)) = speech.candidate(now_s) {
                            let label = label.to_owned();
                            let playback_queued = playback.as_ref().map(|output| {
                                output.speech(
                                    sentence.clone(),
                                    frame.at + Duration::from_millis(4500),
                                    false,
                                )
                            });
                            candidates.push(json!({"label":label,"text":sentence,"playback_queued":playback_queued}));
                            if playback_queued != Some(false) {
                                speech.mark_announced(&label, now_s);
                            }
                        }
                    }
                    SpeechMode::Descriptions => {
                        candidates
                            .extend(narrator.candidates(&speech_input, now_s).into_iter().map(
                            |(id, text)| {
                                let playback_queued = playback.as_ref().map(|output| {
                                    output.speech(
                                        text.clone(),
                                        frame.at + Duration::from_millis(4500),
                                        false,
                                    )
                                });
                                json!({"track_id":id,"text":text,"playback_queued":playback_queued})
                            },
                        ));
                    }
                    SpeechMode::AlertsOnly => {}
                }
            }
            println!(
                "{}",
                json!({"event":"vision","sequence":frame.seq,"t_s":now_s,
                "source":source_label,"scene":frame.scene,"frame_age_s":now.duration_since(frame.at).as_secs_f64(),
                "detector_ms":last_result_ms,"frame_fresh":fresh,"camera_state":capture_status,
                "depth_fresh":depth.is_some(),"objects":observations,
                "speech_candidate":candidates.first(),"speech_candidates":candidates})
            );
        }
        Ok(())
    })();
    let elapsed = started.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let clean = bail_workers(cam_thread, depth_thread, deadline_thread);
    if let Some(worker)=sensor_thread {
        let sensor_deadline=Instant::now()+Duration::from_secs(2);
        while !worker.is_finished() && Instant::now()<sensor_deadline {
            thread::sleep(Duration::from_millis(20));
        }
        if worker.is_finished() {
            worker.join().map_err(|_|anyhow!("Luồng nền cảm biến Pi gặp lỗi nghiêm trọng"))?;
        } else {
            eprintln!("{}",json!({"event":"pi_corridor_sensor_shutdown","state":"JOIN_TIMEOUT"}));
        }
    }
    let clean_semantic = semantic_thread.map(|worker| {
        worker.join().map_err(|_| anyhow!("Luồng nền YOLOE gặp lỗi nghiêm trọng"))?
    }).transpose();
    if let Some((sender, worker)) = cue_worker {
        drop(sender);
        let _ = worker.join();
    }
    result?;
    clean?;
    clean_semantic?;
    let capture_count = usable.load(Ordering::Relaxed);
    let measured = capture_count as f64 / elapsed.max(0.001);
    let target = f64::from(profile.camera.target_fps);
    let detector_rate = detected as f64 / elapsed.max(0.001);
    println!(
        "{}",
        json!({"event":"session_stats","source":source_label,"elapsed_s":elapsed,
        "camera_frames":capture_count,"camera_fps":measured,"detector_frames":detected,
        "detector_fps":detector_rate,"detector_last_ms":last_result_ms, "skipped_frames":skipped,
        "depth_frames":completed_depth.load(Ordering::Relaxed),
        "semantic_frames":completed_semantics.load(Ordering::Relaxed),
        "camera_meets_30_fps":measured >= target,"detector_meets_30_fps":detector_rate >= target,
        "physical_camera_rate_eligible":source_label=="NATIVE_CAMERA"})
    );
    ensure!(
        capture_count > 0 && detected > 0,
        "Không có khung hình máy quay hoặc kết quả bộ nhận diện dùng được"
    );
    Ok(())
}

fn bail_workers(
    cam: thread::JoinHandle<Result<()>>,
    depth: Option<thread::JoinHandle<Result<()>>>,
    deadline: thread::JoinHandle<()>,
) -> Result<()> {
    deadline
        .join()
        .map_err(|_| anyhow!("Bộ theo dõi dừng đột ngột"))?;
    if let Some(depth) = depth {
        depth
            .join()
            .map_err(|_| anyhow!("Luồng nền độ sâu gặp lỗi nghiêm trọng"))??;
    }
    let wait_until = Instant::now() + Duration::from_secs(2);
    while !cam.is_finished() && Instant::now() < wait_until {
        thread::sleep(Duration::from_millis(25));
    }
    ensure!(cam.is_finished(), "Trình điều khiển máy quay không trả quyền điều khiển sau khi dừng");
    cam.join().map_err(|_| anyhow!("Luồng nền máy quay gặp lỗi nghiêm trọng"))?
}

#[cfg(test)]
mod supplementary_tests {
    use super::*;

    fn detection(label: &'static str, x: f32) -> Detection {
        Detection { class_id: 1, class_name: label, confidence: 0.8, box_xyxy: [x, 0.1, x + 0.2, 0.4] }
    }

    #[test]
    fn combines_yoloe_objects_and_suppresses_overlapping_primary_labels() {
        let mut primary = vec![detection("car", 0.1), detection("person", 0.4)];
        let secondary = [
            detection("vehicle", 0.11),
            detection("person", 0.4),
            detection("person", 0.8),
            detection(cue_label("electric fan").unwrap(), 0.3),
            detection(cue_label("shoe rack").unwrap(), 0.1),
        ];
        merge_detections(&mut primary, &secondary);
        assert_eq!(primary.iter().map(|item| item.class_name).collect::<Vec<_>>(),
                   ["car", "person", "person", "fan", "shoe rack"]);
    }
}

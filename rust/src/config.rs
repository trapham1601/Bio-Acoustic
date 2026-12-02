use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

fn default_backend() -> String {
    "auto".into()
}
fn yolo_backend() -> String {
    "yolov8_onnx".into()
}
fn depth_backend() -> String {
    "onnx_v2".into()
}
fn depth_family() -> String {
    "depth_anything_v2_small".into()
}
fn fps_default() -> u32 {
    30
}
fn retry_default() -> f64 {
    4.0
}
fn depth_hz() -> f64 {
    2.0
}
fn depth_size() -> u32 {
    518
}
fn default_true() -> bool {
    true
}
fn class_margin() -> f32 {
    0.45
}
fn depth_max_gap() -> u64 {
    1200
}

#[derive(Deserialize, Debug, Clone)]
pub struct CameraConfig {
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default)]
    pub device: u32,
    pub width: u32,
    pub height: u32,
    #[serde(default = "fps_default")]
    pub target_fps: u32,
    #[serde(default)]
    pub fourcc: String,
    #[serde(default)]
    pub strict_frame_size: bool,
    #[serde(default)]
    pub auto_recover: bool,
    #[serde(default)]
    pub fallback_devices: Vec<u32>,
    #[serde(default = "retry_default")]
    pub recovery_retry_s: f64,
    #[serde(default)]
    pub minimum_usable_fps: f64,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct InferenceConfig {
    #[serde(default)]
    pub provider_preference: Vec<String>,
    #[serde(default)]
    pub require_cuda: bool,
}

#[derive(Deserialize, Debug, Clone)]
pub struct DetectorConfig {
    #[serde(default = "yolo_backend")]
    pub backend: String,
    pub model: PathBuf,
    pub confidence: f32,
    #[serde(default = "class_margin")]
    pub iou: f32,
    #[serde(default)]
    pub input_width: u32,
    #[serde(default)]
    pub input_height: u32,
    pub cpu_threads: Option<usize>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct DepthConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "depth_backend")]
    pub backend: String,
    #[serde(default)]
    pub model: PathBuf,
    #[serde(default = "depth_family")]
    pub model_family: String,
    #[serde(default = "depth_size")]
    pub input_width: u32,
    #[serde(default = "depth_size")]
    pub input_height: u32,
    #[serde(default = "depth_hz")]
    pub update_hz: f64,
    #[serde(default = "default_true")]
    pub near_is_large: bool,
    #[serde(default = "depth_max_gap")]
    pub max_frame_gap_ms: u64,
    pub cpu_threads: Option<usize>,
}

#[derive(Deserialize, Debug)]
pub struct HrtfConfig {
    pub file: PathBuf,
}

fn speech_cooldown_s() -> f64 {
    25.0
}
fn speech_repeat_s() -> f64 {
    90.0
}
fn speech_stable_s() -> f64 {
    1.5
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpeechMode {
    #[default]
    AlertsOnly,
    ObjectsAndAlerts,
    Descriptions,
}

fn speech_output_gain() -> f32 { 0.28 }

#[derive(Deserialize, Debug)]
pub struct AudioConfig {
    pub channels: u32,
    pub sample_rate: u32,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub speech_enabled: bool,
    #[serde(default)]
    pub speech_front_only: bool,
    #[serde(default = "speech_output_gain")]
    pub volume: f32,
    #[serde(default)]
    pub speech_mode: SpeechMode,
    #[serde(default = "speech_cooldown_s")]
    pub speech_cooldown_s: f64,
    #[serde(default = "speech_repeat_s")]
    pub speech_repeat_s: f64,
    #[serde(default = "speech_stable_s")]
    pub speech_stable_s: f64,
    pub real_sounds_dir: Option<PathBuf>,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(default)]
pub struct AudioEventsConfig {
    pub enabled: bool,
    pub model: PathBuf,
    pub labels: PathBuf,
    pub sample_rate: u32,
    pub analysis_interval_s: f64,
    pub window_s: f64,
    pub cooldown_s: f64,
    pub min_event_gap_s: f64,
    pub cpu_threads: usize,
    pub rules: Vec<AudioEventRule>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct AudioEventRule {
    pub id: String,
    pub label: String,
    pub labels: Vec<String>,
    pub phrase_vi: String,
    pub threshold: f32,
    pub confirm_windows: usize,
    pub cooldown_s: f64,
}

#[derive(Deserialize, Debug, Clone)]
pub struct TrackerConfig {
    pub max_age_frames: u64,
    pub min_hits: u64,
    pub iou_threshold: f32,
    pub smooth: f32,
}

#[derive(Deserialize, Debug, Clone)]
pub struct SceneConfig {
    pub horizontal_fov_deg: f32,
    pub vertical_fov_deg: f32,
    pub depth_near: f32,
    pub depth_mid: f32,
}

fn sensor_bus_default() -> u8 { 1 }
fn sensor_poll_default() -> f64 { 10.0 }
fn sensor_stale_default() -> f64 { 0.5 }
fn front_range_default() -> f64 { 0.9 }

#[derive(Deserialize, Debug, Clone)]
#[serde(default)]
pub struct SensorsConfig {
    pub enabled: bool,
    pub i2c_bus: u8,
    pub mounting_calibrated: bool,
    pub poll_hz: f64,
    pub stale_after_s: f64,
    pub use_tof_for_front_warning: bool,
    pub front_tof_warning_m: f64,
}

impl Default for SensorsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            i2c_bus: sensor_bus_default(),
            mounting_calibrated: false,
            poll_hz: sensor_poll_default(),
            stale_after_s: sensor_stale_default(),
            use_tof_for_front_warning: true,
            front_tof_warning_m: front_range_default(),
        }
    }
}

#[derive(Deserialize, Debug)]
pub struct Profile {
    #[serde(default)]
    pub platform: String,
    #[serde(default)]
    pub profile: String,
    pub camera: CameraConfig,
    #[serde(default)]
    pub inference: InferenceConfig,
    pub detector: DetectorConfig,
    pub depth: DepthConfig,
    pub tracker: TrackerConfig,
    pub scene: SceneConfig,
    pub audio: AudioConfig,
    #[serde(default)]
    pub audio_events: AudioEventsConfig,
    pub hrtf: HrtfConfig,
    #[serde(default)]
    pub surfaces: Value,
    #[serde(default)]
    pub sensors: SensorsConfig,
}

impl Profile {
    pub fn load(path: &Path, project_root: &Path) -> Result<Self> {
        let data = fs::read(path).with_context(|| format!("Mở hồ sơ {}", path.display()))?;
        let mut profile: Self = serde_json::from_slice(&data)
            .with_context(|| format!("Phân tích hồ sơ {}", path.display()))?;
        profile.detector.model = project_root.join(&profile.detector.model);
        if !profile.depth.model.as_os_str().is_empty() {
            profile.depth.model = project_root.join(&profile.depth.model);
        }
        profile.hrtf.file = project_root.join(&profile.hrtf.file);
        if let Some(dir) = profile.audio.real_sounds_dir.as_mut() {
            *dir = project_root.join(&dir);
        }
        if !profile.audio_events.model.as_os_str().is_empty() {
            profile.audio_events.model = project_root.join(&profile.audio_events.model);
        }
        if !profile.audio_events.labels.as_os_str().is_empty() {
            profile.audio_events.labels = project_root.join(&profile.audio_events.labels);
        }
        profile.validate()?;
        Ok(profile)
    }

    fn validate(&self) -> Result<()> {
        let cam = &self.camera;
        ensure!(
            cam.width > 0 && cam.height > 0 && (1..=240).contains(&cam.target_fps),
            "Kích thước máy quay hoặc tốc độ khung hình thu không hợp lệ"
        );
        ensure!(
            cam.recovery_retry_s.is_finite() && (0.05..=60.0).contains(&cam.recovery_retry_s),
            "Thời gian thử lại máy quay phải từ 0,05 đến 60 giây"
        );
        ensure!(
            cam.minimum_usable_fps.is_finite() && (0.0..=240.0).contains(&cam.minimum_usable_fps),
            "Tốc độ khung hình tối thiểu của máy quay không hợp lệ"
        );
        ensure!(
            ["auto", "dshow", "msmf", "v4l2"].contains(&cam.backend.as_str()),
            "Bộ kết nối máy quay không được hỗ trợ: {}",
            cam.backend
        );
        ensure!(
            cam.fourcc.is_empty() || cam.fourcc.is_ascii() && cam.fourcc.len() == 4,
            "FOURCC của máy quay phải gồm bốn ký tự ASCII"
        );
        let detector = &self.detector;
        ensure!(
            ["yolov8_onnx", "ultralytics"].contains(&detector.backend.as_str()),
            "Bộ kết nối của bộ nhận diện không được hỗ trợ: {}",
            detector.backend
        );
        ensure!(
            detector.confidence > 0.0
                && detector.confidence <= 1.0
                && detector.iou > 0.0
                && detector.iou <= 1.0,
            "Ngưỡng của bộ nhận diện không hợp lệ"
        );
        ensure!(
            detector.cpu_threads != Some(0) && self.depth.cpu_threads != Some(0),
            "Số luồng CPU phải là số dương"
        );
        ensure!(
            self.audio.channels == 2 && self.audio.sample_rate >= 8000,
            "Cần đầu ra âm thanh hai kênh và tần số lấy mẫu tối thiểu 8 kHz"
        );
        ensure!(
            [
                self.audio.speech_cooldown_s,
                self.audio.speech_repeat_s,
                self.audio.speech_stable_s,
            ]
            .into_iter()
            .all(|seconds| seconds.is_finite() && seconds >= 0.0),
            "Khoảng thời gian đọc phải hữu hạn và không âm"
        );
        if self.audio_events.enabled {
            validate_audio_events(&self.audio_events)?;
        }
        ensure!(
            self.sensors.i2c_bus <= 7
                && self.sensors.poll_hz.is_finite()
                && (1.0..=25.0).contains(&self.sensors.poll_hz)
                && self.sensors.stale_after_s.is_finite()
                && (0.1..=2.0).contains(&self.sensors.stale_after_s)
                && self.sensors.front_tof_warning_m.is_finite()
                && (0.1..=4.0).contains(&self.sensors.front_tof_warning_m),
            "Cấu hình cảm biến hành lang không hợp lệ"
        );
        ensure!(
            self.tracker.min_hits > 0
                && (0.0..=1.0).contains(&self.tracker.iou_threshold)
                && (0.0..=1.0).contains(&self.tracker.smooth),
            "Cấu hình bộ theo dõi không hợp lệ"
        );
        ensure!(
            (0.0..180.0).contains(&self.scene.horizontal_fov_deg)
                && self.scene.horizontal_fov_deg > 0.0
                && (0.0..180.0).contains(&self.scene.vertical_fov_deg)
                && self.scene.vertical_fov_deg > 0.0
                && (0.0..=1.0).contains(&self.scene.depth_mid)
                && (self.scene.depth_mid..=1.0).contains(&self.scene.depth_near),
            "Hiệu chuẩn cảnh không hợp lệ"
        );
        for path in [&detector.model, &self.hrtf.file] {
            ensure!(path.is_file(), "Thiếu tài nguyên bắt buộc: {}", path.display());
        }
        let depth = &self.depth;
        if depth.enabled {
            ensure!(
                depth.update_hz.is_finite() && (0.01..=240.0).contains(&depth.update_hz),
                "Tốc độ cập nhật độ sâu không hợp lệ"
            );
            ensure!(
                depth.model.is_file() || depth.backend == "da3_metric" && depth.model.is_dir(),
                "Thiếu tài nguyên độ sâu bắt buộc: {}",
                depth.model.display()
            );
        }
        Ok(())
    }

    pub fn ensure_vision_supported(&self) -> Result<()> {
        if self.detector.backend != "yolov8_onnx" {
            bail!(
                "Suy luận Rust gốc hiện hỗ trợ YOLOv8 ONNX, nhưng yêu cầu {}",
                self.detector.backend
            );
        }
        if self.depth.enabled
            && (self.depth.backend != "onnx_v2"
                || self.depth.model_family != "depth_anything_v2_small")
        {
            bail!(
                "Độ sâu Rust gốc cần Depth Anything V2 Small ONNX, nhưng yêu cầu {}",
                self.depth.backend
            );
        }
        if self.surfaces.get("enabled").and_then(Value::as_bool) == Some(true) {
            bail!("Bộ kết nối nhận biết bề mặt ngữ nghĩa được yêu cầu chưa được triển khai trong bản Rust");
        }
        Ok(())
    }
}

pub fn validate_audio_events(config: &AudioEventsConfig) -> Result<()> {
    ensure!(config.model.is_file(), "Thiếu mô hình YAMNet: {}", config.model.display());
    ensure!(config.labels.is_file(), "Thiếu nhãn YAMNet: {}", config.labels.display());
    ensure!(
        config.sample_rate == 0 || (16_000..=96_000).contains(&config.sample_rate),
        "Tần số lấy mẫu micrô phải là 0 (mặc định thiết bị) hoặc từ 16 kHz đến 96 kHz"
    );
    ensure!(
        config.analysis_interval_s.is_finite() && (0.25..=2.0).contains(&config.analysis_interval_s)
            && config.window_s.is_finite() && (0.96..=2.0).contains(&config.window_s)
            && config.cooldown_s.is_finite() && (1.0..=600.0).contains(&config.cooldown_s)
            && config.min_event_gap_s.is_finite() && (0.0..=60.0).contains(&config.min_event_gap_s)
            && (1..=8).contains(&config.cpu_threads),
        "Cửa sổ, khoảng đánh giá, thời gian chờ micrô hoặc số luồng CPU không hợp lệ"
    );
    ensure!(!config.rules.is_empty(), "Cần ít nhất một quy tắc sự kiện micrô");
    let mut ids = HashSet::new();
    for rule in &config.rules {
        ensure!(
            !rule.id.trim().is_empty() && ids.insert(rule.id.to_lowercase())
                && !rule.label.trim().is_empty() && !rule.phrase_vi.trim().is_empty()
                && !rule.labels.is_empty() && rule.threshold.is_finite()
                && (0.0..=1.0).contains(&rule.threshold) && rule.threshold > 0.0
                && (1..=16).contains(&rule.confirm_windows)
                && rule.cooldown_s.is_finite() && (1.0..=600.0).contains(&rule.cooldown_s),
            "Quy tắc sự kiện micrô không hợp lệ hoặc bị trùng: {}", rule.id
        );
    }
    Ok(())
}

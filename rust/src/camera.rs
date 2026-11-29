use anyhow::{Context, Result, ensure};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    path::Path,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

#[derive(Clone)]
pub enum CameraItem {
    Image {
        pixels: Arc<RgbImage>,
        scene: Option<String>,
    },
    ReadError,
}

pub trait FrameSource: Send {
    fn read(&mut self) -> Result<CameraItem>;
    fn label(&self) -> &'static str;
}

#[derive(Clone, Debug, Serialize)]
pub struct FrameHealth {
    pub mean_luma: f64,
    pub std_luma: f64,
    pub dark: bool,
}

pub fn frame_health(frame: &RgbImage) -> FrameHealth {
    let mut sum = 0.0;
    let mut square = 0.0;
    let mut count = 0;
    for y in (0..frame.height()).step_by((frame.height() / 48).max(1) as usize) {
        for x in (0..frame.width()).step_by((frame.width() / 64).max(1) as usize) {
            let rgb = frame.get_pixel(x, y).0;
            let gray =
                0.299 * f64::from(rgb[0]) + 0.587 * f64::from(rgb[1]) + 0.114 * f64::from(rgb[2]);
            sum += gray;
            square += gray * gray;
            count += 1;
        }
    }
    if count == 0 {
        return FrameHealth {
            mean_luma: 0.0,
            std_luma: 0.0,
            dark: true,
        };
    }
    let mean = sum / f64::from(count);
    let std = (square / f64::from(count) - mean * mean).max(0.0).sqrt();
    FrameHealth {
        mean_luma: mean,
        std_luma: std,
        dark: mean < 4.0 && std < 4.0,
    }
}

#[derive(Deserialize)]
struct ReplayManifest {
    width: u32,
    height: u32,
    fps: u32,
    scenes: HashMap<String, ReplayImage>,
    scenarios: HashMap<String, Vec<ReplayStep>>,
}

#[derive(Deserialize)]
struct ReplayImage {
    file: String,
    sha256: String,
}

#[derive(Deserialize)]
struct ReplayStep {
    seconds: f64,
    scene: Option<String>,
    event: Option<String>,
}

pub struct Replay {
    frames: HashMap<String, Arc<RgbImage>>,
    dark: Arc<RgbImage>,
    timeline: Vec<(u64, String)>,
    total: u64,
    fps: u32,
    started: Option<Instant>,
    next_tick: u64,
}

impl Replay {
    pub fn open(manifest: &Path, scenario: &str, expected: (u32, u32, u32)) -> Result<Self> {
        let manifest = manifest.canonicalize()?;
        let folder = manifest
            .parent()
            .context("Replay fixture parent directory unavailable")?;
        let data: ReplayManifest = serde_json::from_slice(&fs::read(&manifest)?)?;
        ensure!(
            (data.width, data.height, data.fps) == expected,
            "Replay fixture dimensions or frame rate differ from the selected profile"
        );
        let mut frames = HashMap::new();
        for (label, file) in data.scenes {
            let path = folder.join(&file.file).canonicalize()?;
            ensure!(
                path.starts_with(folder),
                "Replay frame escapes fixture folder"
            );
            let raw = fs::read(&path)?;
            ensure!(
                format!("{:x}", Sha256::digest(&raw)) == file.sha256.to_ascii_lowercase(),
                "Replay hash mismatch for {label}"
            );
            let pixels = image::load_from_memory(&raw)?.to_rgb8();
            ensure!(
                pixels.dimensions() == (data.width, data.height),
                "Wrong replay image size"
            );
            frames.insert(label, Arc::new(pixels));
        }
        let mut timeline = Vec::new();
        let mut total = 0u64;
        for row in data
            .scenarios
            .get(scenario)
            .with_context(|| format!("Unknown replay scenario {scenario}"))?
        {
            let name = match (&row.scene, &row.event) {
                (Some(name), None) if frames.contains_key(name) => name,
                (None, Some(name)) if matches!(name.as_str(), "dark" | "read_error") => name,
                _ => anyhow::bail!("Unsupported replay timeline step"),
            };
            ensure!(
                (0.01..=3600.0).contains(&row.seconds),
                "Invalid replay step length"
            );
            let slots = (row.seconds * f64::from(data.fps)).round() as u64;
            ensure!(slots > 0, "Replay step is shorter than one frame");
            total = total
                .checked_add(slots)
                .context("Replay timeline overflow")?;
            timeline.push((total, name.to_string()));
        }
        ensure!(total > 0, "Replay timeline is empty");
        Ok(Self {
            frames,
            dark: Arc::new(RgbImage::new(data.width, data.height)),
            timeline,
            total,
            fps: data.fps,
            started: None,
            next_tick: 0,
        })
    }
}

impl FrameSource for Replay {
    fn read(&mut self) -> Result<CameraItem> {
        let started = *self.started.get_or_insert_with(Instant::now);
        let due = Duration::from_secs_f64(self.next_tick as f64 / f64::from(self.fps));
        if let Some(delay) = due.checked_sub(started.elapsed()) {
            thread::sleep(delay);
        }
        let elapsed_tick = (started.elapsed().as_secs_f64() * f64::from(self.fps)) as u64;
        let tick = self.next_tick.max(elapsed_tick);
        self.next_tick = tick + 1;
        let position = tick % self.total;
        let (_, name) = self
            .timeline
            .iter()
            .find(|(end, _)| position < *end)
            .context("Replay cursor outside the timeline")?;
        match name.as_str() {
            "read_error" => Ok(CameraItem::ReadError),
            "dark" => Ok(CameraItem::Image {
                pixels: self.dark.clone(),
                scene: Some(name.clone()),
            }),
            _ => Ok(CameraItem::Image {
                pixels: self
                    .frames
                    .get(name)
                    .context("Missing scene frame")?
                    .clone(),
                scene: Some(name.clone()),
            }),
        }
    }

    fn label(&self) -> &'static str {
        "REPLAY"
    }
}

#[cfg(all(feature = "native-camera", any(windows, target_os = "linux")))]
mod native {
    use super::*;
    use crate::config::CameraConfig;
    use nokhwa::{
        Camera,
        pixel_format::RgbFormat,
        utils::{
            ApiBackend, CameraIndex, FrameFormat, RequestedFormat,
            RequestedFormatType,
        },
    };
    use serde_json::json;
    use nokhwa::utils::CameraFormat;

    #[cfg(windows)]
    mod media_runtime {
        use anyhow::{Result, ensure};
        use std::thread::{self, ThreadId};

        const COINIT_APARTMENT_THREADED: u32 = 2;
        const COINIT_DISABLE_OLE1DDE: u32 = 4;
        const MF_VERSION: u32 = 0x0002_0070;
        const MFSTARTUP_NOSOCKET: u32 = 1;

        #[link(name = "ole32")]
        unsafe extern "system" {
            fn CoInitializeEx(reserved: *const std::ffi::c_void, flags: u32) -> i32;
            fn CoUninitialize();
        }
        #[link(name = "mfplat")]
        unsafe extern "system" {
            fn MFStartup(version: u32, flags: u32) -> i32;
            fn MFShutdown() -> i32;
        }

        pub struct MediaRuntime(ThreadId);
        impl MediaRuntime {
            pub fn new() -> Result<Self> {
                let com = unsafe {
                    CoInitializeEx(std::ptr::null(), COINIT_APARTMENT_THREADED | COINIT_DISABLE_OLE1DDE)
                };
                ensure!(com >= 0, "CoInitializeEx failed with HRESULT 0x{:08X}", com as u32);
                let mf = unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET) };
                if mf < 0 {
                    unsafe { CoUninitialize() };
                    anyhow::bail!("MFStartup failed with HRESULT 0x{:08X}", mf as u32);
                }
                Ok(Self(thread::current().id()))
            }

            pub fn check_thread(&self) -> Result<()> {
                ensure!(self.0 == thread::current().id(), "Media Foundation capture changed threads");
                Ok(())
            }
        }

        impl Drop for MediaRuntime {
            fn drop(&mut self) {
                if self.0 == thread::current().id() {
                    unsafe {
                        let _ = MFShutdown();
                        CoUninitialize();
                    }
                }
            }
        }
    }

    pub struct NativeCamera {
        cfg: CameraConfig,
        camera: Option<Camera>,
        devices: Vec<u32>,
        next_device: usize,
        backend: ApiBackend,
        retry_after: Instant,
        dark_frames: u8,
        format: FrameFormat,
        // This field is last: Nokhwa drops its reader before our extra MF/COM
        // references are released. Do not use a thread-exit/TLS destructor for COM.
        #[cfg(windows)]
        runtime: Option<media_runtime::MediaRuntime>,
    }

    impl NativeCamera {
        pub fn new(cfg: CameraConfig) -> Result<Self> {
            #[cfg(windows)]
            let backend = match cfg.backend.as_str() {
                "auto" | "msmf" => ApiBackend::MediaFoundation,
                "dshow" if cfg.auto_recover => {
                    eprintln!(
                        "DirectShow is unavailable in the Rust port. Recovery selects Media Foundation."
                    );
                    ApiBackend::MediaFoundation
                }
                name => {
                    anyhow::bail!("Camera backend {name} is unavailable in this Rust Windows build")
                }
            };
            #[cfg(target_os = "linux")]
            let backend = match cfg.backend.as_str() {
                "auto" | "v4l2" => ApiBackend::Video4Linux,
                name => {
                    anyhow::bail!("Camera backend {name} is unavailable in this Rust Linux build")
                }
            };
            let format = match cfg.fourcc.to_ascii_uppercase().as_str() {
                "" | "MJPG" => FrameFormat::MJPEG,
                "YUY2" | "YUYV" => FrameFormat::YUYV,
                "NV12" => FrameFormat::NV12,
                value => anyhow::bail!("Camera pixel format {value} is not supported"),
            };
            let mut devices = vec![cfg.device];
            if cfg.auto_recover {
                for &index in &cfg.fallback_devices {
                    if !devices.contains(&index) {
                        devices.push(index);
                    }
                }
            }
            Ok(Self {
                cfg,
                camera: None,
                devices,
                next_device: 0,
                backend,
                retry_after: Instant::now(),
                dark_frames: 0,
                format,
                #[cfg(windows)]
                runtime: None,
            })
        }

        fn open_current(&mut self) -> Result<()> {
            let device = self.devices[self.next_device];
            #[cfg(windows)]
            let (mut camera, mode) = self.open_windows(device)?;
            #[cfg(target_os = "linux")]
            let mut camera = {
                let format = CameraFormat::new_from(
                    self.cfg.width,
                    self.cfg.height,
                    self.format,
                    self.cfg.target_fps,
                );
                let requested = RequestedFormat::new::<RgbFormat>(if self.cfg.strict_frame_size {
                    RequestedFormatType::Exact(format)
                } else {
                    RequestedFormatType::Closest(format)
                });
                Camera::with_backend(CameraIndex::Index(device), requested, self.backend)
                    .map_err(|error| anyhow::anyhow!("Open camera {device}: {error}"))?
            };
            camera
                .open_stream()
                .map_err(|error| anyhow::anyhow!("Start camera {device}: {error}"))?;
            #[cfg(target_os = "linux")]
            let mode = camera.camera_format();
            println!(
                "{}",
                json!({ "event": "camera_opened", "device": device,
                "backend": format!("{}", self.backend), "width": mode.width(), "height": mode.height(),
                "fps_driver": mode.frame_rate(), "format": format!("{}", mode.format()) })
            );
            self.camera = Some(camera);
            Ok(())
        }

        #[cfg(windows)]
        fn open_windows(&mut self, device: u32) -> Result<(Camera, CameraFormat)> {
            if self.runtime.is_none() {
                self.runtime = Some(media_runtime::MediaRuntime::new()?);
            }
            let mut camera = Camera::with_backend(
                CameraIndex::Index(device),
                RequestedFormat::new::<RgbFormat>(RequestedFormatType::None),
                self.backend,
            )
            .map_err(|error| anyhow::anyhow!("Open camera {device} via Media Foundation: {error}"))?;
            let formats = camera.compatible_camera_formats()
                .map_err(|error| anyhow::anyhow!("Enumerate modes for camera {device}: {error}"))?;
            let mut candidates: Vec<_> = formats
                .iter()
                .copied()
                .filter(|mode| {
                    !self.cfg.strict_frame_size
                        || (mode.width(), mode.height()) == (self.cfg.width, self.cfg.height)
                })
                .collect();
            candidates.sort_by_key(|mode| {
                let width_diff = self.cfg.width.abs_diff(mode.width());
                let height_diff = self.cfg.height.abs_diff(mode.height());
                (
                    u64::from(width_diff) + u64::from(height_diff),
                    self.cfg.target_fps.abs_diff(mode.frame_rate()),
                    mode.format() != self.format,
                )
            });
            candidates.dedup();
            let mut last_error = None;
            for candidate in candidates {
                let requested = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Exact(candidate));
                match camera.set_camera_requset(requested) {
                    Ok(_) => return Ok((camera, candidate)),
                    Err(error) => last_error = Some(error),
                }
            }
            anyhow::bail!(
                "Camera {device} has no usable {}x{} mode among {} driver modes{}",
                self.cfg.width, self.cfg.height, formats.len(),
                last_error.map_or_else(String::new, |error| format!(": {error}"))
            )
        }

        fn recover(&mut self) {
            // Dropping the camera also closes its open stream.
            self.camera = None;
            self.next_device = (self.next_device + 1) % self.devices.len();
            self.retry_after = Instant::now() + Duration::from_secs_f64(self.cfg.recovery_retry_s);
            self.dark_frames = 0;
        }
    }

    impl FrameSource for NativeCamera {
        fn read(&mut self) -> Result<CameraItem> {
            #[cfg(windows)]
            if let Some(runtime) = &self.runtime {
                runtime.check_thread()?;
            }
            if self.camera.is_none() {
                if let Some(delay) = self.retry_after.checked_duration_since(Instant::now()) {
                    thread::sleep(delay.min(Duration::from_millis(50)));
                    return Ok(CameraItem::ReadError);
                }
                if let Err(error) = self.open_current() {
                    if !self.cfg.auto_recover {
                        return Err(error);
                    }
                    eprintln!("{}", json!({
                        "event":"camera_open_failed", "device":self.devices[self.next_device],
                        "backend":format!("{}",self.backend), "error":error.to_string()
                    }));
                    self.recover();
                    return Ok(CameraItem::ReadError);
                }
            }
            let camera = self.camera.as_mut().context("Camera was not opened")?;
            let decoded = camera
                .frame()
                .and_then(|buffer| buffer.decode_image::<RgbFormat>());
            let pixels = match decoded {
                Ok(image) => RgbImage::from_raw(image.width(), image.height(), image.into_raw())
                    .context("Bad RGB buffer")?,
                Err(error) if !self.cfg.auto_recover => return Err(anyhow::anyhow!("{error}")),
                Err(error) => {
                    eprintln!("{}", json!({
                        "event":"camera_read_failed", "device":self.devices[self.next_device],
                        "backend":format!("{}", self.backend), "error":error.to_string()
                    }));
                    self.recover();
                    return Ok(CameraItem::ReadError);
                }
            };
            let invalid_size = self.cfg.strict_frame_size
                && pixels.dimensions() != (self.cfg.width, self.cfg.height);
            self.dark_frames = if invalid_size || frame_health(&pixels).dark {
                self.dark_frames.saturating_add(1)
            } else {
                0
            };
            if self.dark_frames >= 4 && self.cfg.auto_recover {
                eprintln!("{}", json!({
                    "event":"camera_recovering", "device":self.devices[self.next_device],
                    "reason":if invalid_size { "FRAME_SIZE_MISMATCH" } else { "CAMERA_DARK" }
                }));
                self.recover();
            }
            Ok(CameraItem::Image {
                pixels: Arc::new(pixels),
                scene: None,
            })
        }

        fn label(&self) -> &'static str {
            "NATIVE_CAMERA"
        }
    }
}

#[cfg(all(feature = "native-camera", any(windows, target_os = "linux")))]
pub use native::NativeCamera;

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    #[test]
    fn blank_and_lit_frames_are_separated() {
        assert!(frame_health(&RgbImage::new(16, 16)).dark);
        assert!(!frame_health(&RgbImage::from_pixel(16, 16, Rgb([100, 150, 200]))).dark);
    }
}

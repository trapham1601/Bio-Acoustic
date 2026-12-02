use anyhow::{Context, Result, bail, ensure};
use bioacoustic_rust::{
    audio_events::{self, AudioEventMonitor},
    camera::{FrameSource, Replay},
    config::Profile,
    engines::{self, Engines},
    inference::initialize,
    live_audio::LiveOutput,
    native_audio::play_wav,
    native_piper::NativePiper,
    pipeline,
    sensors::run_sensor_stream,
    spatial::render_object_cue,
};
use clap::{Parser, Subcommand};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Giao diện dòng lệnh phát triển Rust gốc của BIO-ACOUSTIC")]
struct Cli {
    #[arg(long, global = true, default_value = ".")]
    project_root: PathBuf,
    #[arg(long, global = true, default_value = "configs/raspberry_pi_4.json")]
    config: PathBuf,
    #[arg(long, global = true)]
    ort_lib: Option<PathBuf>,
    #[arg(long, global = true)]
    cpu: bool,
    /// Thư mục bản xuất ONNX đã xác minh cho hồ sơ Windows P10 CUDA cân bằng.
    #[arg(long, global = true)]
    windows_onnx_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Đọc hồ sơ và kiểm tra đường dẫn tài nguyên cục bộ mà không mở thiết bị.
    Check,
    /// Xem khung hình máy quay trực tiếp mà không chạy suy luận ONNX hoặc âm thanh.
    CheckCamera {
        #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..=60))]
        seconds: u64,
    },
    /// Chạy bộ nhận diện một lần trên ảnh cục bộ; chạy cả độ sâu tương đối nếu được bật.
    Infer {
        #[arg(long)]
        image: PathBuf,
    },
    /// Chạy các bước gốc hiện có qua luồng xử lý khung hình mới nhất có giới hạn.
    Run {
        #[arg(long, conflicts_with = "camera")]
        replay: Option<PathBuf>,
        #[arg(long)]
        camera: bool,
        /// Mở cửa sổ camera với khung nhận diện và cảnh báo tiếng Việt trên Windows.
        #[arg(long)]
        preview: bool,
        #[arg(long, default_value = "healthy")]
        scenario: String,
        #[arg(long, default_value_t = 30)]
        seconds: u64,
        #[arg(long)]
        cues_dir: Option<PathBuf>,
        /// Bật đầu ra âm thanh gốc. Windows hỗ trợ "default"; Linux nhận tên ALSA PCM.
        #[arg(long, requires = "cues_dir")]
        audio_device: Option<String>,
        /// Bật phân loại YAMNet từ micrô trực tiếp và xếp hàng câu đọc sự kiện âm thanh tiếng Việt.
        #[arg(long, requires = "audio_device")]
        audio_events: bool,
        /// Chỉ số thiết bị đầu vào, tên chính xác hoặc "default". Liệt kê thiết bị bằng --list-audio-inputs.
        #[arg(long, requires = "audio_events")]
        audio_input_device: Option<String>,
        /// Đường dẫn tới chương trình Piper gốc để đọc câu tiếng Việt chưa có trong bộ nhớ đệm đi kèm.
        #[arg(long, requires = "audio_device")]
        piper_exe: Option<PathBuf>,
    },
    /// Liệt kê các micrô đầu vào mà hệ điều hành hiện tại nhận được.
    ListAudioInputs,
    /// Ghi mẫu vật thể đã xác thực thành WAV hai kênh có vị trí không gian.
    Cue {
        #[arg(long)]
        label: String,
        #[arg(long, allow_negative_numbers = true)]
        azimuth: f32,
        #[arg(long)]
        output: PathBuf,
    },
    /// Tổng hợp tiếng Việt ngoại tuyến bằng chương trình Piper gốc.
    Speak {
        #[arg(long)]
        engine: PathBuf,
        #[arg(long)]
        text: String,
        #[arg(long)]
        output: PathBuf,
    },
    /// Phát WAV qua thiết bị âm thanh gốc đã chọn.
    PlayWav {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        device: Option<String>,
    },
    /// Chạy luồng cảm biến I2C trên Linux.
    Sensors {
        #[arg(long, default_value_t = 1)]
        bus: u8,
        #[arg(long, default_value_t = 10)]
        seconds: u64,
    },
}

fn local_ort(override_path: Option<PathBuf>, root: &Path) -> Result<PathBuf> {
    if let Some(path) =
        override_path.or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from))
    {
        return Ok(path);
    }
    let candidates = [
        root.join("rust/lib/onnxruntime.dll"),
        root.join("rust/lib/libonnxruntime.so"),
        root.join(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
    ];
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .context("Hãy cung cấp thư viện ONNX Runtime gốc bằng --ort-lib hoặc ORT_DYLIB_PATH")
}

#[cfg(all(feature = "native-camera", any(windows, target_os = "linux")))]
fn check_camera(profile: &Profile, seconds: u64) -> Result<()> {
    use bioacoustic_rust::camera::{CameraItem, NativeCamera, frame_health};
    use std::time::Duration;

    let config = &profile.camera;
    let wanted_size = (config.width, config.height);
    let limit = Duration::from_secs(seconds);
    println!(
        "{}",
        json!({
            "event": "camera_probe_started",
            "camera_requested": [config.width, config.height, config.target_fps],
            "backend_requested": config.backend,
            "device_requested": config.device,
            "nominal_seconds": seconds
        })
    );

    let start = Instant::now();
    let mut valid_frames = 0u64;
    let mut dark_frames = 0u64;
    let mut wrong_size_frames = 0u64;
    let mut read_errors = 0u64;
    let mut dimensions = None;
    let mut first_valid = None;
    let mut last_valid = None;
    let mut error = None;

    match NativeCamera::new(config.clone()) {
        Ok(mut camera) => {
            while start.elapsed() < limit {
                match camera.read() {
                    Ok(CameraItem::Image { pixels, .. }) => {
                        let size = pixels.dimensions();
                        dimensions = Some(size);
                        if size != wanted_size {
                            wrong_size_frames += 1;
                        } else if frame_health(&pixels).dark {
                            dark_frames += 1;
                        } else {
                            let at = Instant::now();
                            first_valid.get_or_insert(at);
                            last_valid = Some(at);
                            valid_frames += 1;
                        }
                    }
                    Ok(CameraItem::ReadError) => read_errors += 1,
                    Err(reason) => {
                        read_errors += 1;
                        error = Some(format!("{reason:#}"));
                        break;
                    }
                }
            }
        }
        Err(reason) => error = Some(format!("{reason:#}")),
    }

    let elapsed = start.elapsed();
    let fps = valid_frames as f64 / elapsed.as_secs_f64().max(0.001);
    let active_fps = first_valid.zip(last_valid).and_then(|(first, last)| {
        let span = (last - first).as_secs_f64();
        (span > 0.0).then(|| (valid_frames - 1) as f64 / span)
    });
    if valid_frames == 0 && error.is_none() {
        error = Some(format!(
            "Không nhận được khung hình sáng {} × {} trong thời gian dò máy quay",
            config.width, config.height
        ));
    }
    let usable = valid_frames > 0 && error.is_none();
    println!(
        "{}",
        json!({
            "event": "camera_probe_summary",
            "source": "NATIVE_CAMERA",
            "camera_requested": [config.width, config.height, config.target_fps],
            "observed_dimensions": dimensions,
            "nominal_seconds": seconds,
            "elapsed_s": elapsed.as_secs_f64(),
            "camera_usable": usable,
            "valid_frames": valid_frames,
            "camera_fps": fps,
            "active_camera_fps": active_fps,
            "camera_meets_target_fps": usable && fps >= f64::from(config.target_fps),
            "read_errors": read_errors,
            "dark_frames": dark_frames,
            "wrong_size_frames": wrong_size_frames,
            "error": error
        })
    );
    if let Some(error) = error {
        bail!("{error}");
    }
    Ok(())
}

#[cfg(not(all(feature = "native-camera", any(windows, target_os = "linux"))))]
fn check_camera(_profile: &Profile, _seconds: u64) -> Result<()> {
    bail!("Tệp chạy này không có bộ kết nối máy quay gốc");
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Command::Sensors { bus, seconds } => return run_sensor_stream(*bus, *seconds),
        Command::PlayWav { input, device } => return play_wav(input, device.as_deref()),
        _ => {}
    }
    let root = cli
        .project_root
        .canonicalize()
        .context("Tìm thư mục gốc dự án")?;
    let mut profile = Profile::load(&root.join(&cli.config), &root)?;
    if let Command::CheckCamera { seconds } = cli.command {
        return check_camera(&profile, seconds);
    }
    if cli.cpu {
        if profile.inference.require_cuda {
            bail!("Hồ sơ đã chọn cần CUDA nên không thể chạy bằng --cpu");
        }
        profile.inference.provider_preference = vec!["CPUExecutionProvider".into()];
    }
    match cli.command {
        Command::Check => {
            let support = engines::validate(&profile, cli.windows_onnx_dir.as_deref());
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "profile":profile.profile,"platform":profile.platform,"asset_paths":"PASS",
                    "camera_requested":[profile.camera.width,profile.camera.height,profile.camera.target_fps],
                    "native_vision_supported":support.is_ok(),
                    "unsupported_reason":support.err().map(|error| error.to_string()),
                    "release_gate":"BLOCKED","hardware_720p30":"NOT_TESTED"
                }))?
            );
        }
        Command::Infer { image } => {
            engines::validate(&profile, cli.windows_onnx_dir.as_deref())?;
            initialize(&local_ort(cli.ort_lib, &root)?)?;
            let frame = image::open(&image)
                .with_context(|| format!("Giải mã {}", image.display()))?
                .to_rgb8();
            let Engines { mut detector, mut depth, mut semantics } =
                Engines::open(&profile, cli.windows_onnx_dir.as_deref())?;
            let now = Instant::now();
            let detections = detector.detect(&frame, None)?;
            let detector_ms = now.elapsed().as_secs_f64() * 1000.0;
            let depth_provider = depth.as_ref().map(|model| model.provider());
            let depth_start = Instant::now();
            let depth = depth.as_mut().map(|model| model.infer(&frame, None)).transpose()?;
            let depth_ms = depth.as_ref().map(|_| depth_start.elapsed().as_secs_f64() * 1000.0);
            let semantic_provider = semantics.as_ref().map(|model| model.provider());
            let regions = semantics.as_mut().map(|model| model.infer(&frame, None)).transpose()?;
            let objects: Vec<_> = detections
                .into_iter()
                .map(|detection| {
                    let closeness = depth
                        .as_ref()
                        .and_then(|depth| depth.map.object_closeness(detection.box_xyxy));
                    let estimated_m = depth.as_ref().and_then(|depth| depth.estimated_meters.as_ref())
                        .and_then(|map| map.object_closeness(detection.box_xyxy));
                    json!({"detection":detection,"relative_depth":closeness,
                           "estimated_m_unverified":estimated_m,"distance_m":null})
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "source":"IMAGE","width":frame.width(),"height":frame.height(),
                    "detector_provider":detector.provider(),"detector_ms":detector_ms,
                    "depth_provider":depth_provider,"depth_ms":depth_ms,"objects":objects,
                    "semantic_provider":semantic_provider,"semantic_regions":regions
                }))?
            );
        }
        Command::Run {
            replay,
            camera,
            preview,
            scenario,
            seconds,
            cues_dir,
            audio_device,
            audio_events,
            audio_input_device,
            piper_exe,
        } => {
            engines::validate(&profile, cli.windows_onnx_dir.as_deref())?;
            let source: Box<dyn FrameSource> = if let Some(path) = replay {
                Box::new(Replay::open(
                    &path,
                    &scenario,
                    (
                        profile.camera.width,
                        profile.camera.height,
                        profile.camera.target_fps,
                    ),
                )?)
            } else if camera {
                #[cfg(all(feature = "native-camera", any(windows, target_os = "linux")))]
                {
                    Box::new(bioacoustic_rust::camera::NativeCamera::new(
                        profile.camera.clone(),
                    )?)
                }
                #[cfg(not(all(feature = "native-camera", any(windows, target_os = "linux"))))]
                {
                    bail!("Tệp chạy này không có bộ kết nối máy quay gốc");
                }
            } else {
                bail!("Chỉ chọn --camera hoặc --replay MANIFEST");
            };
            let preview = if preview { Some(bioacoustic_rust::preview::Preview::open()?) } else { None };
            initialize(&local_ort(cli.ort_lib, &root)?)?;
            let models = Engines::open(&profile, cli.windows_onnx_dir.as_deref())?;
            if preview.as_ref().is_some_and(|window| window.is_closed()) { return Ok(()); }
            let mut playback = if let Some(device) = audio_device {
                ensure!(profile.audio.enabled, "Hồ sơ đã tắt âm thanh");
                let cache = root.join("assets/piper_phrase_cache");
                let piper = piper_exe
                    .map(|executable| {
                        NativePiper::new(executable, root.join("models/vi_VN-vais1000-medium.onnx"))
                    })
                    .transpose()?;
                ensure!(
                    !profile.audio.speech_enabled || cache.is_dir() || piper.is_some(),
                    "Đọc lời nói cần bộ nhớ đệm câu Piper của dự án hoặc --piper-exe"
                );
                Some(LiveOutput::open(device, cache, piper, profile.audio.volume)?)
            } else {
                None
            };
            let start_audio_events = audio_events || profile.audio_events.enabled;
            let mut microphone = if start_audio_events {
                ensure!(profile.audio.speech_enabled, "Hồ sơ đã tắt đầu ra lời nói");
                ensure!(playback.is_some(), "Cảnh báo: YAMNet cần --audio-device để phát lời nói tiếng Việt");
                Some(AudioEventMonitor::open(
                    &profile.audio_events,
                    audio_input_device.as_deref(),
                    playback.as_ref().filter(|_| !profile.audio.speech_front_only).map(LiveOutput::sender),
                )?)
            } else {
                None
            };
            let result = pipeline::run(
                &profile,
                source,
                models,
                seconds,
                cues_dir.as_deref(),
                playback.as_ref().map(LiveOutput::sender),
                preview.as_ref().map(|window| window.handle()),
            );
            let microphone_stats = microphone.as_mut().map(AudioEventMonitor::close);
            let statistics = playback.as_mut().map(LiveOutput::close);
            if let Some(stats) = &microphone_stats {
                ensure!(stats.error.is_none(), "Phân loại âm thanh micrô gặp lỗi: {}", stats.error.as_deref().unwrap_or("lỗi chưa rõ"));
            }
            if let Some(stats) = &statistics {
                println!("{}", json!({"event":"playback_stats", "stats":stats}));
            }
            result?;
            ensure!(
                statistics.is_none_or(|stats| stats.failures == 0),
                "Thiết bị âm thanh đã chọn hoặc tác vụ đọc gặp lỗi. Xem các sự kiện playback_error."
            );
        }
        Command::ListAudioInputs => {
            println!("{}", serde_json::to_string_pretty(&audio_events::list_input_devices()?)?);
        }
        Command::Cue {
            label,
            azimuth,
            output,
        } => {
            let folder = profile
                .audio
                .real_sounds_dir
                .as_deref()
                .context("Thiếu danh mục bản thu")?;
            render_object_cue(folder, &label, azimuth, &output)?;
            println!(
                "{}",
                json!({"event":"object_cue_wav","label":label,"path":output})
            );
        }
        Command::Speak {
            engine,
            text,
            output,
        } => {
            let model = root.join("models/vi_VN-vais1000-medium.onnx");
            let piper = NativePiper::new(engine, model)?;
            let started = Instant::now();
            let pcm = piper.synthesize(&text, std::time::Duration::from_secs(90))?;
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&output)?;
            pcm.write_wav(file)?;
            println!(
                "{}",
                json!({"event":"vietnamese_tts_wav","path":output,
                                  "synthesis_ms":started.elapsed().as_secs_f64()*1000.0})
            );
        }
        Command::CheckCamera { .. } | Command::Sensors { .. } | Command::PlayWav { .. } => {
            unreachable!()
        }
    }
    Ok(())
}

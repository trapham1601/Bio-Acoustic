//! Optional YAMNet microphone event detection.
//!
//! Captured audio stays in a bounded memory ring and is never written to disk.
//! YAMNet reports sound classes; this module does not locate the source.

use crate::{
    config::{AudioEventsConfig, validate_audio_events},
    live_audio::OutputHandle,
};
use anyhow::{Context, Result, bail, ensure};
use cpal::{
    Device, SampleFormat, SampleRate, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    tensor::TensorElementType,
    value::ValueType,
};
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use serde::Serialize;
use serde_json::json;
use std::{
    collections::{HashMap, VecDeque},
    fs,
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const MODEL_RATE: usize = 16_000;
const MODEL_SAMPLES: usize = MODEL_RATE * 96 / 100;
const FRAME_LENGTH: usize = 400;
const FRAME_STEP: usize = 160;
const FFT_LENGTH: usize = 512;
const FFT_BINS: usize = FFT_LENGTH / 2 + 1;
const MEL_BANDS: usize = 64;
const FRAME_COUNT: usize = 96;
const CLASS_COUNT: usize = 521;
const CAPTURE_BUFFER_SECONDS: usize = 4;

#[derive(Debug, Serialize)]
pub struct AudioInputDevice {
    pub index: usize,
    pub name: String,
    pub is_default: bool,
}

pub fn list_input_devices() -> Result<Vec<AudioInputDevice>> {
    let host = cpal::default_host();
    let default = host
        .default_input_device()
        .and_then(|device| device.name().ok());
    let mut result = Vec::new();
    for (index, device) in host.input_devices()?.enumerate() {
        let name = device
            .name()
            .unwrap_or_else(|_| "Unnamed microphone".to_owned());
        result.push(AudioInputDevice {
            index,
            is_default: default.as_deref() == Some(name.as_str()),
            name,
        });
    }
    Ok(result)
}

#[derive(Default)]
struct CaptureState {
    samples: VecDeque<f32>,
    error: Option<String>,
}

struct CaptureBuffer {
    state: Mutex<CaptureState>,
    changed: Condvar,
    capacity: usize,
}

impl CaptureBuffer {
    fn new(sample_rate: usize) -> Self {
        Self {
            state: Mutex::new(CaptureState {
                samples: VecDeque::with_capacity(sample_rate * CAPTURE_BUFFER_SECONDS),
                ..CaptureState::default()
            }),
            changed: Condvar::new(),
            capacity: sample_rate * CAPTURE_BUFFER_SECONDS,
        }
    }

    fn push_interleaved(&self, input: &[f32], channels: usize) {
        if channels == 0 {
            return;
        }
        let mut state = self.state.lock().expect("audio capture buffer");
        for frame in input.chunks_exact(channels) {
            let sample = frame.iter().copied().sum::<f32>() / channels as f32;
            if state.samples.len() == self.capacity {
                state.samples.pop_front();
            }
            state
                .samples
                .push_back(if sample.is_finite() { sample } else { 0.0 });
        }
        drop(state);
        self.changed.notify_one();
    }

    fn latest(&self, sample_count: usize) -> (Vec<f32>, Option<String>) {
        let state = self.state.lock().expect("audio capture buffer");
        let start = state.samples.len().saturating_sub(sample_count);
        (
            state.samples.iter().skip(start).copied().collect(),
            state.error.clone(),
        )
    }

    fn set_error(&self, error: String) {
        self.state.lock().expect("audio capture buffer").error = Some(error);
        self.changed.notify_one();
    }
}

#[derive(Default, Debug, Serialize)]
pub struct AudioEventStats {
    pub provider: String,
    pub sample_rate: u32,
    pub input_device: String,
    pub processed_windows: u64,
    pub emitted_events: u64,
    pub audio_persisted: bool,
    pub last_event: Option<String>,
    pub error: Option<String>,
}

pub struct AudioEventMonitor {
    stop: Arc<AtomicBool>,
    capture: Arc<CaptureBuffer>,
    stream: Option<Stream>,
    worker: Option<thread::JoinHandle<AudioEventStats>>,
}

impl AudioEventMonitor {
    pub fn open(
        config: &AudioEventsConfig,
        input_selector: Option<&str>,
        output: Option<OutputHandle>,
    ) -> Result<Self> {
        validate_audio_events(config)?;
        let labels = read_labels(&config.labels)?;
        let mut classifier = Yamnet::open(&config.model, labels, config.cpu_threads)?;
        let rules = prepare_rules(config, &classifier.labels)?;

        let host = cpal::default_host();
        let (device, device_name) = select_input_device(&host, input_selector)?;
        let supported = choose_input_config(&device, config.sample_rate)?;
        let sample_rate = supported.sample_rate().0;
        ensure!(
            (16_000..=96_000).contains(&sample_rate),
            "Microphone rate {sample_rate} Hz is outside the supported 16-96 kHz range"
        );
        let sample_format = supported.sample_format();
        let stream_config: StreamConfig = supported.into();
        let capture = Arc::new(CaptureBuffer::new(sample_rate as usize));
        let stream =
            build_input_stream(&device, &stream_config, sample_format, Arc::clone(&capture))?;
        stream.play().context("Start microphone capture stream")?;

        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker_capture = Arc::clone(&capture);
        let worker_config = config.clone();
        let worker = thread::Builder::new()
            .name("yamnet-microphone".into())
            .spawn(move || {
                process_audio(
                    &mut classifier,
                    &worker_config,
                    rules,
                    worker_capture,
                    worker_stop,
                    sample_rate,
                    device_name,
                    output,
                )
            })?;

        println!(
            "{}",
            json!({
                "event":"audio_events_started",
                "model":"YAMNet",
                "provider":"CPUExecutionProvider",
                "input_device":device.name().unwrap_or_else(|_| "selected microphone".to_owned()),
                "sample_rate":sample_rate,
                "window_s":config.window_s,
                "analysis_interval_s":config.analysis_interval_s,
                "audio_persisted":false
            })
        );
        Ok(Self {
            stop,
            capture,
            stream: Some(stream),
            worker: Some(worker),
        })
    }

    pub fn close(&mut self) -> AudioEventStats {
        self.stop.store(true, Ordering::Release);
        self.stream.take();
        if let Some(worker) = self.worker.take() {
            match worker.join() {
                Ok(mut stats) => {
                    let state = self.capture.state.lock().expect("audio capture buffer");
                    if stats.error.is_none() {
                        stats.error = state.error.clone();
                    }
                    println!("{}", json!({"event":"audio_events_stats", "stats":stats}));
                    stats
                }
                Err(_) => AudioEventStats {
                    error: Some("Microphone classifier thread panicked".to_owned()),
                    ..AudioEventStats::default()
                },
            }
        } else {
            AudioEventStats::default()
        }
    }
}

impl Drop for AudioEventMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.stream.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn select_input_device(host: &cpal::Host, selector: Option<&str>) -> Result<(Device, String)> {
    let Some(selector) = selector.map(str::trim).filter(|value| !value.is_empty()) else {
        let device = host.default_input_device().context(
            "No default microphone is available; pass --audio-input-device or inspect --list-audio-inputs",
        )?;
        let name = device
            .name()
            .unwrap_or_else(|_| "default microphone".to_owned());
        return Ok((device, name));
    };
    if selector.eq_ignore_ascii_case("default") {
        let device = host
            .default_input_device()
            .context("No default microphone is available; inspect --list-audio-inputs")?;
        let name = device
            .name()
            .unwrap_or_else(|_| "default microphone".to_owned());
        return Ok((device, name));
    }
    let devices = host.input_devices()?.collect::<Vec<_>>();
    if let Ok(index) = selector.parse::<usize>() {
        let device = devices
            .into_iter()
            .nth(index)
            .context("Microphone index is not in the input device list")?;
        let name = device
            .name()
            .unwrap_or_else(|_| format!("microphone {index}"));
        return Ok((device, name));
    }
    for device in devices {
        let name = device.name().unwrap_or_default();
        if name.eq_ignore_ascii_case(selector) {
            return Ok((device, name));
        }
    }
    bail!("Microphone '{selector}' was not found; inspect --list-audio-inputs")
}

fn choose_input_config(
    device: &Device,
    requested_rate: u32,
) -> Result<cpal::SupportedStreamConfig> {
    if requested_rate == 0 {
        return device
            .default_input_config()
            .context("Read default microphone format");
    }
    let mut candidates = device
        .supported_input_configs()
        .context("Read supported microphone formats")?
        .filter(|range| {
            range.min_sample_rate().0 <= requested_rate
                && range.max_sample_rate().0 >= requested_rate
                && matches!(
                    range.sample_format(),
                    SampleFormat::F32
                        | SampleFormat::I16
                        | SampleFormat::U16
                        | SampleFormat::I32
                        | SampleFormat::U32
                )
        })
        .collect::<Vec<_>>();
    candidates.sort_by_key(|range| match range.sample_format() {
        SampleFormat::F32 => 0,
        SampleFormat::I16 => 1,
        SampleFormat::U16 => 2,
        SampleFormat::I32 => 3,
        SampleFormat::U32 => 4,
        _ => 5,
    });
    let range = candidates.into_iter().next().context(
        "The microphone has no supported float/int16/uint16/int32/uint32 format at the configured rate",
    )?;
    Ok(range.with_sample_rate(SampleRate(requested_rate)))
}

fn build_input_stream(
    device: &Device,
    config: &StreamConfig,
    format: SampleFormat,
    capture: Arc<CaptureBuffer>,
) -> Result<Stream> {
    let channels = config.channels as usize;
    ensure!(channels > 0, "Microphone reports zero channels");
    let errors = Arc::clone(&capture);
    let stream = match format {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| capture.push_interleaved(data, channels),
            move |error| errors.set_error(error.to_string()),
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                let converted = data
                    .iter()
                    .map(|sample| *sample as f32 / 32768.0)
                    .collect::<Vec<_>>();
                capture.push_interleaved(&converted, channels);
            },
            move |error| errors.set_error(error.to_string()),
            None,
        ),
        SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| {
                let converted = data
                    .iter()
                    .map(|sample| (*sample as f32 - 32768.0) / 32768.0)
                    .collect::<Vec<_>>();
                capture.push_interleaved(&converted, channels);
            },
            move |error| errors.set_error(error.to_string()),
            None,
        ),
        SampleFormat::I32 => device.build_input_stream(
            config,
            move |data: &[i32], _| {
                let converted = data
                    .iter()
                    .map(|sample| *sample as f32 / 2_147_483_648.0)
                    .collect::<Vec<_>>();
                capture.push_interleaved(&converted, channels);
            },
            move |error| errors.set_error(error.to_string()),
            None,
        ),
        SampleFormat::U32 => device.build_input_stream(
            config,
            move |data: &[u32], _| {
                let converted = data
                    .iter()
                    .map(|sample| (*sample as f64 - 2_147_483_648.0) as f32 / 2_147_483_648.0)
                    .collect::<Vec<_>>();
                capture.push_interleaved(&converted, channels);
            },
            move |error| errors.set_error(error.to_string()),
            None,
        ),
        other => bail!("Unsupported microphone sample format: {other:?}"),
    };
    stream.context("Open microphone capture stream")
}

struct Yamnet {
    session: Session,
    labels: Vec<String>,
    mel_weights: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
}

impl Yamnet {
    fn open(model: &Path, labels: Vec<String>, threads: usize) -> Result<Self> {
        ensure!(
            model.is_file(),
            "YAMNet ONNX model missing: {}",
            model.display()
        );
        let external = model.with_file_name("yamnet.data");
        ensure!(
            external.is_file(),
            "YAMNet external tensor data missing: {}",
            external.display()
        );
        ensure!(
            labels.len() == CLASS_COUNT,
            "YAMNet requires {CLASS_COUNT} labels, found {}",
            labels.len()
        );
        let session = Session::builder()?
            .with_parallel_execution(false)?
            .with_intra_threads(threads.max(1))?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .commit_from_file(model)
            .with_context(|| format!("Load YAMNet ONNX model {}", model.display()))?;
        ensure!(!session.inputs.is_empty(), "YAMNet model has no input");
        let ValueType::Tensor { ty, shape, .. } = &session.inputs[0].input_type else {
            bail!("YAMNet input is not a tensor")
        };
        ensure!(
            *ty == TensorElementType::Float32 && shape.len() == 4,
            "YAMNet input must be a float32 rank-4 tensor"
        );
        ensure!(!session.outputs.is_empty(), "YAMNet model has no output");
        for (actual, expected) in shape.iter().zip([1_i64, 1, 96, 64]) {
            ensure!(
                *actual < 0 || *actual == expected,
                "YAMNet input shape must be [1,1,96,64], got {shape:?}"
            );
        }
        Ok(Self {
            session,
            labels,
            mel_weights: build_mel_weights(),
            fft: FftPlanner::<f32>::new().plan_fft_forward(FFT_LENGTH),
        })
    }

    fn predict(&mut self, waveform: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
        let input = yamnet_log_mel(waveform, sample_rate as usize, &self.mel_weights, &self.fft);
        let tensor = ort::value::Tensor::from_array(([1_usize, 1, FRAME_COUNT, MEL_BANDS], input))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (_, values) = outputs[0].try_extract_tensor::<f32>()?;
        ensure!(
            values.len() == CLASS_COUNT,
            "YAMNet returned {} scores; expected {CLASS_COUNT}",
            values.len()
        );
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "YAMNet returned non-finite scores"
        );
        Ok(values.iter().map(|value| value.clamp(0.0, 1.0)).collect())
    }
}

fn read_labels(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("Read YAMNet labels {}", path.display()))?;
    Ok(text
        .lines()
        .map(|line| line.trim().trim_start_matches('\u{feff}').trim().to_owned())
        .filter(|line| !line.is_empty())
        .collect())
}

struct RuntimeRule {
    id: String,
    label: String,
    phrase_vi: String,
    indices: Vec<usize>,
    threshold: f32,
    confirm_windows: usize,
    cooldown: Duration,
    hits: usize,
    below: usize,
    active: bool,
    last_emitted: Option<Instant>,
}

fn prepare_rules(config: &AudioEventsConfig, labels: &[String]) -> Result<Vec<RuntimeRule>> {
    let indices = labels
        .iter()
        .enumerate()
        .map(|(index, label)| (label.to_lowercase(), index))
        .collect::<HashMap<_, _>>();
    config
        .rules
        .iter()
        .map(|rule| {
            let classes = rule
                .labels
                .iter()
                .map(|label| {
                    indices
                        .get(&label.to_lowercase())
                        .copied()
                        .with_context(|| {
                            format!("YAMNet label '{}' not found in labels.txt", label)
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(RuntimeRule {
                id: rule.id.clone(),
                label: rule.label.clone(),
                phrase_vi: rule.phrase_vi.clone(),
                indices: classes,
                threshold: rule.threshold,
                confirm_windows: rule.confirm_windows,
                cooldown: Duration::from_secs_f64(rule.cooldown_s),
                hits: 0,
                below: 0,
                active: false,
                last_emitted: None,
            })
        })
        .collect()
}

fn process_audio(
    classifier: &mut Yamnet,
    config: &AudioEventsConfig,
    mut rules: Vec<RuntimeRule>,
    capture: Arc<CaptureBuffer>,
    stop: Arc<AtomicBool>,
    sample_rate: u32,
    device_name: String,
    output: Option<OutputHandle>,
) -> AudioEventStats {
    let window_samples = (sample_rate as f64 * config.window_s).round() as usize;
    let interval = Duration::from_secs_f64(config.analysis_interval_s);
    let global_gap = Duration::from_secs_f64(config.min_event_gap_s);
    let mut last_event_at: Option<Instant> = None;
    let mut next_inference = Instant::now();
    let started_at = Instant::now();
    let mut stats = AudioEventStats {
        provider: "CPUExecutionProvider".to_owned(),
        sample_rate,
        input_device: device_name,
        audio_persisted: false,
        ..AudioEventStats::default()
    };

    while !stop.load(Ordering::Acquire) {
        let (waveform, capture_error) = capture.latest(window_samples);
        if let Some(error) = capture_error {
            stats.error = Some(error);
            break;
        }
        let now = Instant::now();
        if waveform.len() >= window_samples && now >= next_inference {
            next_inference = now + interval;
            match classifier.predict(&waveform, sample_rate) {
                Ok(scores) => {
                    stats.processed_windows += 1;
                    let mut rising = Vec::new();
                    for rule in &mut rules {
                        let score = rule
                            .indices
                            .iter()
                            .map(|index| scores[*index])
                            .fold(0.0_f32, f32::max);
                        if score >= rule.threshold {
                            rule.hits += 1;
                            rule.below = 0;
                            if rule.hits >= rule.confirm_windows && !rule.active {
                                rule.active = true;
                                let cooled = rule
                                    .last_emitted
                                    .is_none_or(|last| now.duration_since(last) >= rule.cooldown);
                                if cooled {
                                    rising.push((
                                        score,
                                        rule.id.clone(),
                                        rule.label.clone(),
                                        rule.phrase_vi.clone(),
                                    ));
                                }
                            }
                        } else {
                            rule.hits = 0;
                            rule.below += 1;
                            if rule.below >= 2 {
                                rule.active = false;
                            }
                        }
                    }
                    let gap_clear =
                        last_event_at.is_none_or(|last| now.duration_since(last) >= global_gap);
                    if gap_clear {
                        if let Some((confidence, event_id, label, phrase_vi)) = rising
                            .into_iter()
                            .max_by(|left, right| left.0.total_cmp(&right.0))
                        {
                            if let Some(rule) = rules.iter_mut().find(|rule| rule.id == event_id) {
                                rule.last_emitted = Some(now);
                            }
                            last_event_at = Some(now);
                            stats.emitted_events += 1;
                            stats.last_event = Some(event_id.clone());
                            let queued = output.as_ref().is_some_and(|handle| {
                                handle.speech(
                                    phrase_vi.clone(),
                                    Instant::now() + Duration::from_secs(120),
                                    true,
                                )
                            });
                            println!(
                                "{}",
                                json!({
                                    "event":"microphone_sound_event",
                                    "id":event_id,
                                    "label":label,
                                    "confidence":confidence,
                                    "phrase_vi":phrase_vi,
                                    "speech_queued":queued,
                                    "t_s":started_at.elapsed().as_secs_f64(),
                                    "source":"MICROPHONE",
                                    "audio_persisted":false
                                })
                            );
                        }
                    }
                }
                Err(error) => {
                    stats.error = Some(error.to_string());
                    break;
                }
            }
            continue;
        }
        let guard = capture.state.lock().expect("audio capture buffer");
        let _ = capture
            .changed
            .wait_timeout(guard, Duration::from_millis(40));
    }
    stats
}

fn build_mel_weights() -> Vec<f32> {
    let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f64| 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0);
    let low = hz_to_mel(125.0);
    let high = hz_to_mel(7500.0);
    let edges = (0..MEL_BANDS + 2)
        .map(|i| mel_to_hz(low + (high - low) * i as f64 / (MEL_BANDS + 1) as f64))
        .collect::<Vec<_>>();
    let frequencies = (0..FFT_BINS)
        .map(|bin| bin as f64 * MODEL_RATE as f64 / FFT_LENGTH as f64)
        .collect::<Vec<_>>();
    let mut weights = vec![0.0; FFT_BINS * MEL_BANDS];
    for (mel, edge) in edges.windows(3).enumerate() {
        let (lower, center, upper) = (edge[0], edge[1], edge[2]);
        for (bin, frequency) in frequencies.iter().enumerate() {
            let rising = (frequency - lower) / (center - lower).max(1e-12);
            let falling = (upper - frequency) / (upper - center).max(1e-12);
            weights[bin * MEL_BANDS + mel] = rising.min(falling).max(0.0) as f32;
        }
    }
    weights
}

fn yamnet_log_mel(
    waveform: &[f32],
    sample_rate: usize,
    weights: &[f32],
    fft: &Arc<dyn Fft<f32>>,
) -> Vec<f32> {
    let mut audio = resample_to_model_rate(waveform, sample_rate);
    if audio.len() > MODEL_SAMPLES {
        audio.drain(..audio.len() - MODEL_SAMPLES);
    } else {
        audio.resize(MODEL_SAMPLES, 0.0);
    }
    let mut padded = vec![0.0_f32; (FRAME_COUNT - 1) * FRAME_STEP + FRAME_LENGTH];
    padded[..audio.len()].copy_from_slice(&audio);
    let hann = (0..FRAME_LENGTH)
        .map(|index| {
            0.5 - 0.5 * (2.0 * std::f32::consts::PI * index as f32 / FRAME_LENGTH as f32).cos()
        })
        .collect::<Vec<_>>();
    let mut features = vec![0.0; FRAME_COUNT * MEL_BANDS];
    let mut spectrum = vec![Complex::new(0.0_f32, 0.0_f32); FFT_LENGTH];
    for frame in 0..FRAME_COUNT {
        let start = frame * FRAME_STEP;
        spectrum.fill(Complex::new(0.0, 0.0));
        for index in 0..FRAME_LENGTH {
            spectrum[index].re = padded[start + index] * hann[index];
        }
        fft.process(&mut spectrum);
        for mel in 0..MEL_BANDS {
            let mut energy = 0.0_f32;
            for bin in 0..FFT_BINS {
                energy += spectrum[bin].norm_sqr() * weights[bin * MEL_BANDS + mel];
            }
            features[frame * MEL_BANDS + mel] = (energy.max(0.0) + 0.001).ln();
        }
    }
    features
}

fn resample_to_model_rate(input: &[f32], sample_rate: usize) -> Vec<f32> {
    if sample_rate == MODEL_RATE {
        return input.to_vec();
    }
    if input.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let output_len = ((input.len() as u128 * MODEL_RATE as u128 + sample_rate as u128 - 1)
        / sample_rate as u128) as usize;
    let cutoff = (MODEL_RATE as f64 * 0.45 / sample_rate as f64).min(0.45);
    const RADIUS: isize = 24;
    let mut output = Vec::with_capacity(output_len);
    for out_index in 0..output_len {
        let position = out_index as f64 * sample_rate as f64 / MODEL_RATE as f64;
        let center = position.floor() as isize;
        let mut weighted = 0.0;
        let mut normalizer = 0.0;
        for offset in -RADIUS + 1..=RADIUS {
            let source = center + offset;
            if source < 0 || source >= input.len() as isize {
                continue;
            }
            let distance = source as f64 - position;
            let x = 2.0 * cutoff * distance;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            let normalized_distance = distance / RADIUS as f64;
            let window = if normalized_distance.abs() <= 1.0 {
                0.5 + 0.5 * (std::f64::consts::PI * normalized_distance).cos()
            } else {
                0.0
            };
            let weight = 2.0 * cutoff * sinc * window;
            weighted += input[source as usize] as f64 * weight;
            normalizer += weight;
        }
        output.push(if normalizer.abs() > 1e-12 {
            (weighted / normalizer) as f32
        } else {
            0.0
        });
    }
    output
}

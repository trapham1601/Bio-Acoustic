//! Đầu ra gốc có giới hạn thời lượng cho âm báo vật thể và lời nói tiếng Việt.
use crate::{native_audio::play_wav, native_piper::{MonoPcm, NativePiper}, spatial::read_mono_pcm16};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

const CAPACITY: usize = 8;
const SPEECH_GAP: Duration = Duration::from_millis(1350);
const SPEECH_QUEUE_TTL: Duration = Duration::from_secs(120);
const SPEECH_START_TIMEOUT: Duration = Duration::from_secs(45);

enum Payload {
    Cue(PathBuf),
    Speech(String),
}
struct Job {
    payload: Payload,
    expires: Instant,
    urgent: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PlaybackStats {
    pub cues_played: u64,
    pub phrases_played: u64,
    pub expired: u64,
    pub dropped: u64,
    pub failures: u64,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    closing: bool,
    stats: PlaybackStats,
}
type Shared = Arc<(Mutex<Queue>, Condvar)>;

#[derive(Clone)]
pub struct OutputHandle(Shared);
impl OutputHandle {
    pub fn cue(&self, path: PathBuf, expires: Instant) -> bool {
        self.push(Job { payload: Payload::Cue(path), expires, urgent: false })
    }
    pub fn speech(&self, text: String, expires: Instant, urgent: bool) -> bool {
        // Hạn chót độ mới của cảnh do bên gọi đặt không được làm câu nói hết hạn
        // trong lúc câu chờ sau lời đang phát và khoảng nghỉ giữa các câu.
        let expires = expires.max(Instant::now() + SPEECH_QUEUE_TTL);
        self.push(Job { payload: Payload::Speech(text), expires, urgent })
    }
    fn push(&self, job: Job) -> bool {
        let (state, changed) = &*self.0;
        let mut queue = state.lock().expect("output state");
        if queue.closing || Instant::now() >= job.expires {
            queue.stats.expired += 1;
            return false;
        }
        if queue.jobs.len() >= CAPACITY {
            if let Some(index) = job.urgent.then(|| queue.jobs.iter().rposition(|item| !item.urgent)).flatten() {
                queue.jobs.remove(index);
                queue.stats.dropped += 1;
            } else {
                queue.stats.dropped += 1;
                return false;
            }
        }
        if job.urgent {
            let index = queue.jobs.iter().position(|item| !item.urgent).unwrap_or(queue.jobs.len());
            queue.jobs.insert(index, job);
        } else {
            queue.jobs.push_back(job);
        }
        changed.notify_one();
        true
    }
}

pub struct LiveOutput {
    handle: OutputHandle,
    worker: Option<thread::JoinHandle<()>>,
}

impl LiveOutput {
    pub fn open(device: String, cache: PathBuf, piper: Option<NativePiper>, volume: f32) -> Result<Self> {
        ensure!(!device.trim().is_empty(), "cần chỉ định thiết bị phát âm thanh");
        ensure!(volume.is_finite() && volume > 0.0 && volume <= 1.0, "âm lượng lời đọc không hợp lệ");
        let gain = volume.min(0.35);
        let shared: Shared = Arc::default();
        let backend = Arc::clone(&shared);
        let worker = thread::Builder::new().name("native-playback".into())
            .spawn(move || playback(backend, &device, &cache, piper.as_ref(), gain))?;
        Ok(Self { handle: OutputHandle(shared), worker: Some(worker) })
    }

    pub fn sender(&self) -> OutputHandle {
        self.handle.clone()
    }

    pub fn close(&mut self) -> PlaybackStats {
        let (state, changed) = &*self.handle.0;
        {
            let mut queue = state.lock().expect("output state");
            queue.closing = true;
            queue.stats.dropped += queue.jobs.len() as u64;
            queue.jobs.clear();
            changed.notify_one();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        state.lock().expect("output state").stats.clone()
    }
}
impl Drop for LiveOutput {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn playback(shared: Shared, device: &str, cache: &Path, piper: Option<&NativePiper>, gain: f32) {
    let (state, changed) = &*shared;
    let mut next_speech = Instant::now();
    let mut serial = 0;
    loop {
        let mut queue = state.lock().expect("output state");
        let job = loop {
            if queue.closing {
                return;
            }
            let now = Instant::now();
            let previous = queue.jobs.len();
            queue.jobs.retain(|item| item.expires > now);
            queue.stats.expired += (previous - queue.jobs.len()) as u64;
            let available = queue.jobs.iter().position(|item| {
                !matches!(item.payload, Payload::Speech(_)) || now >= next_speech
            });
            if let Some(index) = available {
                break queue.jobs.remove(index).unwrap();
            }
            queue = if queue.jobs.is_empty() {
                changed.wait(queue).expect("output state")
            } else {
                changed.wait_timeout(queue, next_speech.saturating_duration_since(now))
                    .expect("output state").0
            };
        };
        drop(queue);

        serial += 1;
        let is_speech = matches!(job.payload, Payload::Speech(_));
        let outcome = match &job.payload {
            Payload::Cue(path) => play_wav(path, Some(device)).map(|_| true),
            Payload::Speech(text) => play_speech(text, Instant::now() + SPEECH_START_TIMEOUT,
                                                 device, cache, piper, serial, gain),
        };
        let mut queue = state.lock().expect("output state");
        match outcome {
            Ok(true) if is_speech => {
                queue.stats.phrases_played += 1;
                next_speech = Instant::now() + SPEECH_GAP;
            }
            Ok(true) => queue.stats.cues_played += 1,
            Ok(false) => queue.stats.expired += 1,
            Err(error) => {
                queue.stats.failures += 1;
                eprintln!("{}", json!({"event":"playback_error","is_speech":is_speech,"error":error.to_string()}));
            }
        }
    }
}

fn cache_path(cache: &Path, text: &str) -> PathBuf {
    cache.join(format!("{:x}.wav", Sha256::digest(text.as_bytes())))
}

fn play_speech(text: &str, expires: Instant, device: &str, cache: &Path,
               piper: Option<&NativePiper>, serial: u64, gain: f32) -> Result<bool> {
    if Instant::now() >= expires {
        return Ok(false);
    }
    let cached = cache_path(cache, text);
    let mut pcm = if cached.is_file() {
        ensure!(fs::metadata(&cached)?.len() <= 256 * 1024, "lời đọc trong bộ nhớ đệm vượt giới hạn kích thước");
        let (samples, sample_rate) = read_mono_pcm16(&fs::read(&cached)?)?;
        ensure!(samples.iter().any(|sample| sample.abs() > 1e-5), "lời đọc trong bộ nhớ đệm không có tiếng");
        MonoPcm { sample_rate, samples: samples.iter().map(|sample| (sample * 32768.0) as i16).collect() }
    } else {
        let piper = piper.context("Câu này chưa có trong bộ nhớ đệm và chưa cấu hình chương trình Piper gốc")?;
        let remaining = expires.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(false);
        }
        match piper.synthesize(text, remaining.min(Duration::from_secs(8))) {
            Err(_) if Instant::now() >= expires => return Ok(false),
            result => result?,
        }
    };
    adjust_volume(&mut pcm.samples, gain);
    if Instant::now() >= expires {
        return Ok(false);
    }
    let temporary = std::env::temp_dir().join(format!("bioacoustic-speech-{}-{serial}.wav", std::process::id()));
    let mut file = fs::OpenOptions::new().create_new(true).write(true).open(&temporary)?;
    let written = pcm.write_wav(&mut file);
    drop(file);
    let result = written.and_then(|_| {
        if Instant::now() >= expires {
            return Ok(false);
        }
        play_wav(&temporary, Some(device)).map(|_| true)
    });
    let _ = fs::remove_file(&temporary);
    result
}

fn adjust_volume(samples: &mut [i16], gain: f32) {
    for sample in samples {
        *sample = (f32::from(*sample) * gain).round() as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_uses_configured_gain() {
        let mut pcm = [30000, -20000, 0];
        adjust_volume(&mut pcm, 0.28);
        assert_eq!(pcm, [8400, -5600, 0]);
    }

    #[test]
    fn priority_replaces_latest_nonurgent_when_full() {
        let handle = OutputHandle(Arc::default());
        let expiry = Instant::now() + Duration::from_secs(10);
        for index in 0..CAPACITY {
            assert!(handle.speech(index.to_string(), expiry, false));
        }
        assert!(!handle.speech("full".into(), expiry, false));
        assert!(handle.speech("urgent".into(), expiry, true));
        let queue = handle.0.0.lock().unwrap();
        assert_eq!(queue.jobs.len(), CAPACITY);
        assert!(queue.jobs[0].urgent);
        assert_eq!(queue.stats.dropped, 2);
    }

    #[test]
    fn urgent_speech_waits_for_current_sentence_and_preserves_fifo() {
        let handle = OutputHandle(Arc::default());
        let expiry = Instant::now() + Duration::from_secs(4);
        assert!(handle.speech("câu hiện tại do luồng nền phát xong".into(), expiry, false));
        assert!(handle.speech("đối tượng tiếp theo".into(), expiry, false));
        assert!(handle.speech("cảnh báo quan trọng".into(), expiry, true));
        let queue = handle.0.0.lock().unwrap();
        let phrases: Vec<_> = queue.jobs.iter().map(|job| match &job.payload {
            Payload::Speech(text) => text.as_str(),
            Payload::Cue(_) => "cue",
        }).collect();
        assert_eq!(phrases, ["cảnh báo quan trọng", "câu hiện tại do luồng nền phát xong", "đối tượng tiếp theo"]);
        assert!(queue.jobs.iter().all(|job| job.expires > Instant::now() + Duration::from_secs(100)));
    }
}

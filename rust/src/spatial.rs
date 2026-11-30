//! Âm báo vật thể đã ghi được kết xuất bằng cùng đáp ứng xung hai kênh như tài nguyên SOFA.
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

const RATE: u32 = 48_000;
const FILTERS: &[u8] = include_bytes!("../assets/hrtf_48khz.bin");

fn little_u16(raw: &[u8]) -> u16 {
    u16::from_le_bytes(raw[..2].try_into().expect("kích thước khối đã được kiểm tra"))
}

fn little_u32(raw: &[u8]) -> u32 {
    u32::from_le_bytes(raw[..4].try_into().expect("kích thước khối đã được kiểm tra"))
}

#[derive(Deserialize)]
struct Catalog {
    recordings: Vec<Recording>,
}
#[derive(Deserialize)]
struct Recording {
    label: String,
    filename: String,
}

fn recording_path(folder: &Path, label: &str) -> Result<PathBuf> {
    let mut selected = None;
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        if !name.starts_with("catalog_") || !name.ends_with(".json") {
            continue;
        }
        let file = fs::read_to_string(&path)?;
        let catalog: Catalog = serde_json::from_str(file.trim_start_matches('\u{feff}'))?;
        for row in catalog.recordings.into_iter().filter(|row| row.label == label) {
            ensure!(selected.is_none(), "bản thu bị trùng cho {label}");
            ensure!(Path::new(&row.filename).file_name().and_then(|name| name.to_str())
                == Some(row.filename.as_str()) && row.filename.to_lowercase().ends_with(".wav"),
                "tên tệp bản thu không hợp lệ");
            selected = Some(folder.join("catalog").join(row.filename));
        }
    }
    if let Some(path) = selected {
        return Ok(path);
    }
    let name = match label {
        "car" | "vehicle" => "car_engine.wav",
        "truck" | "bus" => "bus_engine.wav",
        "motorcycle" => "motorcycle_engine.wav",
        "person" => "footsteps.wav",
        "bicycle" => "bicycle_bell.wav",
        "dog" => "dog_bark.wav",
        "cat" => "cat_meow.wav",
        "fan" => "fan_wind.wav",
        "refrigerator" => "refrigerator_hum.wav",
        "bottle" => "bottle_rattle.wav",
        "shoe rack" | "shelf" | "bookcase" | "cabinet" | "table" | "warning contact" => "wood_knock.wav",
        "car horn" => "car_horn.wav",
        _ => bail!("không có bản thu cho {label}"),
    };
    Ok(folder.join(name))
}

pub(crate) fn read_mono_pcm16(raw: &[u8]) -> Result<(Vec<f32>, u32)> {
    ensure!(raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WAVE", "không phải tệp WAV PCM");
    let mut format = None;
    let mut samples = None;
    let mut pos = 12;
    while pos + 8 <= raw.len() {
        let n = little_u32(&raw[pos + 4..]) as usize;
        let start = pos + 8;
        let tail = start.checked_add(n).context("độ dài WAV không hợp lệ")?;
        let chunk = raw.get(start..tail).context("khối WAV bị cắt cụt")?;
        match &raw[pos..pos + 4] {
            b"fmt " => format = Some(chunk),
            b"data" => samples = Some(chunk),
            _ => {}
        }
        pos = tail + (n & 1);
    }

    let format = format.context("thiếu định dạng WAV")?;
    ensure!(format.len() >= 16 && little_u16(format) == 1 && little_u16(&format[14..]) == 16,
        "bộ kết xuất âm báo Rust chỉ hỗ trợ bản thu PCM16");
    let channels = little_u16(&format[2..]) as usize;
    let rate = little_u32(&format[4..]);
    ensure!((1..=8).contains(&channels) && (4_000..=192_000).contains(&rate), "số kênh hoặc tần số lấy mẫu WAV không hợp lệ");
    let samples = samples.context("thiếu dữ liệu WAV PCM")?;
    ensure!(samples.len() >= channels * 2 && samples.len() % (channels * 2) == 0, "độ dài dữ liệu WAV không hợp lệ");
    let mono = samples.chunks_exact(channels * 2).map(|sample| {
        sample.chunks_exact(2).map(|ch| i16::from_le_bytes([ch[0], ch[1]]) as f32).sum::<f32>()
            / (channels as f32 * 32768.0)
    }).collect();
    Ok((mono, rate))
}

fn filters(angle: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(angle.is_finite(), "góc phương vị không hợp lệ");
    ensure!(FILTERS.len() >= 20 && &FILTERS[..8] == b"BIOHRTF1", "tài nguyên HRTF không hợp lệ");
    ensure!(little_u32(&FILTERS[8..]) == RATE, "tần số HRTF không đúng dự kiến");
    let positions = little_u32(&FILTERS[12..]) as usize;
    let taps = little_u32(&FILTERS[16..]) as usize;
    let entry_len = (2 + 2 * taps) * 4;
    ensure!(positions >= 3 && taps > 0 && FILTERS.len() == 20 + positions * entry_len, "hình dạng HRTF không hợp lệ");
    let float = |bytes: &[u8]| f32::from_bits(little_u32(bytes));
    let mut distances: Vec<_> = FILTERS[20..].chunks_exact(entry_len).map(|entry| {
        let azimuth = -float(entry);
        let elevation = float(&entry[4..]);
        let azimuth_delta = ((azimuth - angle + 180.0).rem_euclid(360.0) - 180.0).abs();
        (azimuth_delta.hypot(elevation), &entry[8..])
    }).collect();
    distances.sort_by(|left, right| left.0.total_cmp(&right.0));
    let weights = if distances[0].0 <= 1e-8 {
        vec![1.0]
    } else {
        let mut weights: Vec<_> = distances[..3].iter().map(|pair| pair.0.max(0.25).powi(-2)).collect();
        let sum: f32 = weights.iter().sum();
        weights.iter_mut().for_each(|weight| *weight /= sum);
        weights
    };
    let response: Vec<_> = (0..2 * taps).map(|tap| {
        distances.iter().zip(&weights).map(|((_, entry), weight)| {
            float(&entry[tap * 4..]) * weight * 30.0
        }).sum::<f32>()
    }).collect();
    ensure!(response.iter().all(|sample| sample.is_finite()), "mẫu lọc HRTF không hợp lệ");
    Ok((response[..taps].to_vec(), response[taps..].to_vec()))
}

fn cue_samples(mono: &[f32], source_rate: u32) -> Result<Vec<f32>> {
    let peak = mono.iter().map(|value| value.abs()).fold(0.0, f32::max);
    ensure!(peak >= 1e-5, "bản thu không có tiếng");
    let threshold = (peak * 0.07).max(0.0002);
    let first = mono.iter().position(|sample| sample.abs() >= threshold).unwrap_or(0);
    let start = first.saturating_sub((source_rate as f32 * 0.006) as usize);
    let step = source_rate as f64 / RATE as f64;
    let samples = (((mono.len() - start) as f64 / step) as usize).min(RATE as usize * 12 / 10);
    let gain = 0.28 * 0.60 / peak.max(0.1);
    Ok((0..samples).map(|index| {
        let offset = start as f64 + index as f64 * step;
        let i = offset as usize;
        let fraction = (offset - i as f64) as f32;
        let fade = (index.min(samples - index - 1) as f32 / 480.0).min(1.0);
        (mono[i] + (mono[(i + 1).min(mono.len() - 1)] - mono[i]) * fraction) * gain * fade
    }).collect())
}

fn stereo_wave(pcm: &[[f32; 2]]) -> Result<Vec<u8>> {
    let bytes = u32::try_from(pcm.len() * 4).context("WAV quá lớn")?;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(RATE.to_le_bytes());
    out.extend((4 * RATE).to_le_bytes());
    out.extend(4u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    for ears in pcm {
        for sample in ears {
            out.extend(((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
        }
    }
    Ok(out)
}

pub fn render_object_cue(recording_root: &Path, label: &str, azimuth: f32, output: &Path) -> Result<()> {
    use std::io::Write;
    let input = recording_path(recording_root, label)?;
    let (mono, rate) = read_mono_pcm16(&fs::read(&input).with_context(|| format!("đọc {}", input.display()))?)?;
    let mono = cue_samples(&mono, rate)?;
    let (left, right) = filters(azimuth)?;
    let mut pcm = vec![[0.0; 2]; mono.len() + left.len() - 1];
    for (offset, sample) in mono.iter().enumerate() {
        for (tap, (l, r)) in left.iter().zip(&right).enumerate() {
            pcm[offset + tap][0] += sample * l;
            pcm[offset + tap][1] += sample * r;
        }
    }
    let mut file = fs::OpenOptions::new().create_new(true).write(true).open(output)?;
    file.write_all(&stereo_wave(&pcm)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_direction_changes_stereo_response() {
        let a = filters(-35.0).unwrap();
        let b = filters(35.0).unwrap();
        assert_ne!(a.0, a.1);
        assert_ne!(a, b);
        assert_eq!(a.0.len(), 256);
    }

    #[test]
    fn validates_pcm_without_panicking() {
        assert!(read_mono_pcm16(b"RIFF\x00\x00\x00\x00WAVE").is_err());
        let wave = stereo_wave(&[[0.5, -0.25], [0.0, 0.5]]).unwrap();
        let (mono, rate) = read_mono_pcm16(&wave).unwrap();
        assert_eq!(rate, RATE);
        assert!((mono[0] - 0.125).abs() < 0.001);
    }
}

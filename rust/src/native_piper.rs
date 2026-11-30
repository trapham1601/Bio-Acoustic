//! Bộ kết nối tới chương trình Piper gốc. Bên gọi áp dụng quy tắc đọc và định tuyến đầu ra.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[derive(Debug)]
pub struct MonoPcm {
    pub sample_rate: u32,
    pub samples: Vec<i16>,
}

impl MonoPcm {
    pub fn write_wav(&self, mut output: impl Write) -> Result<()> {
        let size = u32::try_from(self.samples.len())?
            .checked_mul(2)
            .context("PCM quá lớn")?;
        let riff_size = 36_u32.checked_add(size).context("WAV quá lớn")?;
        let bytes_per_second = self.sample_rate.checked_mul(2).context("Tần số lấy mẫu không hợp lệ")?;
        for block in [
            b"RIFF".as_slice(),
            &riff_size.to_le_bytes(),
            b"WAVEfmt ",
            &16_u32.to_le_bytes(),
            &1_u16.to_le_bytes(),
            &1_u16.to_le_bytes(),
            &self.sample_rate.to_le_bytes(),
            &bytes_per_second.to_le_bytes(),
            &2_u16.to_le_bytes(),
            &16_u16.to_le_bytes(),
            b"data",
            &size.to_le_bytes(),
        ] {
            output.write_all(block)?;
        }
        let bytes: Vec<_> = self.samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        output.write_all(&bytes)?;
        Ok(())
    }
}

#[derive(Deserialize)]
struct VoiceSidecar {
    audio: VoiceAudio,
    language: VoiceLanguage,
}

#[derive(Deserialize)]
struct VoiceAudio {
    sample_rate: u32,
}

#[derive(Deserialize)]
struct VoiceLanguage {
    code: String,
}

/// Chạy chương trình Piper gốc chính thức và xác thực đầu ra mono s16le.
#[derive(Debug)]
pub struct NativePiper {
    executable: PathBuf,
    model: PathBuf,
    sample_rate: u32,
}

impl NativePiper {
    pub fn new(executable: impl AsRef<Path>, model: impl AsRef<Path>) -> Result<Self> {
        let executable = executable.as_ref().canonicalize().context("Thiếu tệp chạy Piper")?;
        let model = model.as_ref().canonicalize().context("Thiếu mô hình giọng Piper ONNX")?;
        ensure!(executable.is_file() && model.is_file(), "Piper và mô hình của nó phải là các tệp");
        let mut sidecar = model.as_os_str().to_owned();
        sidecar.push(".json");
        let config: VoiceSidecar = serde_json::from_slice(&fs::read(&sidecar)
            .context("Thiếu tệp cấu hình phụ của giọng Piper")?)
            .context("Cấu hình giọng Piper không hợp lệ")?;
        ensure!(config.language.code == "vi_VN", "Cần giọng Piper tiếng Việt");
        ensure!((8_000..=96_000).contains(&config.audio.sample_rate), "Tần số lấy mẫu Piper không hợp lệ");
        Ok(Self { executable, model, sample_rate: config.audio.sample_rate })
    }

    /// Thời hạn chờ bao gồm khởi chạy, làm nóng giọng đọc và đọc câu yêu cầu.
    pub fn synthesize(&self, text: &str, timeout: Duration) -> Result<MonoPcm> {
        let phrase = text.trim();
        ensure!(
            !phrase.is_empty() && phrase.len() <= 1024 && !phrase.contains(['\n', '\r', '\0']),
            "Cần một câu ngắn"
        );
        ensure!(!timeout.is_zero(), "Thời hạn chờ Piper phải là số dương");
        let deadline = Instant::now().checked_add(timeout).context("Thời hạn chờ Piper nằm ngoài phạm vi cho phép")?;
        let mut command = Command::new(&self.executable);
        command.arg("--model").arg(&self.model).args(["--output_raw", "--quiet"])
            .stdin(Stdio::piped()).stdout(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = command.spawn().context("Khởi chạy Piper gốc")?;
        let max_bytes = u64::from(self.sample_rate) * 2 * 20;
        let mut output = child.stdout.take().context("Không có stdout của Piper")?.take(max_bytes + 1);
        let reader = thread::spawn(move || -> std::io::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            output.read_to_end(&mut bytes)?;
            Ok(bytes)
        });
        let input = child.stdin.take().context("Không có stdin của Piper")?;
        let write_result = write_phrase(input, phrase);
        let status = match write_result.and_then(|_| wait_until(&mut child, deadline)) {
            Ok(status) => status,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Err(error.into());
            }
        };
        let bytes = reader.join().map_err(|_| anyhow::anyhow!("Bộ đọc đầu ra Piper gặp lỗi"))??;
        ensure!(status.success(), "Piper kết thúc với trạng thái {status}");
        ensure!(bytes.len() as u64 <= max_bytes, "Câu Piper vượt quá giới hạn kích thước");
        ensure!(bytes.len().is_multiple_of(2), "Piper phát ra PCM bị cắt cụt");
        let samples: Vec<_> = bytes.chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        ensure!(samples.iter().any(|&sample| sample != 0), "Piper không phát ra mẫu âm thanh nghe được");
        Ok(MonoPcm { sample_rate: self.sample_rate, samples })
    }
}

fn write_phrase(mut input: impl Write, phrase: &str) -> std::io::Result<()> {
    writeln!(input, "{phrase}")
}

fn wait_until(child: &mut Child, deadline: Instant) -> std::io::Result<std::process::ExitStatus> {
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "Piper gốc hết thời gian chờ"));
        }
        thread::sleep(remaining.min(Duration::from_millis(10)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_mono_pcm16_wav_with_exact_samples() {
        let mut output = Vec::new();
        MonoPcm { sample_rate: 22_050, samples: vec![1, -2] }.write_wav(&mut output).unwrap();
        assert_eq!(&output[..4], b"RIFF");
        assert_eq!(&output[8..12], b"WAVE");
        assert_eq!(&output[22..24], &1_u16.to_le_bytes());
        assert_eq!(&output[24..28], &22050_u32.to_le_bytes());
        assert_eq!(&output[44..], &[1, 0, 254, 255]);
    }
}

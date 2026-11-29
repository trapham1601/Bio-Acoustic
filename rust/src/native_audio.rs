//! Explicit playback of a cue WAV through the operating system audio API.
#[cfg(target_os = "linux")]
use anyhow::Context;
use anyhow::{Result, ensure};
use std::path::Path;

#[cfg(windows)]
pub fn play_wav(path: &Path, device: Option<&str>) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "winmm")]
    unsafe extern "system" {
        fn PlaySoundW(filename: *const u16, module: isize, flags: u32) -> i32;
    }

    ensure!(
        device.is_none_or(|device| device == "default"),
        "WinMM playback uses the default device"
    );
    let path = path.canonicalize()?;
    let name: Vec<_> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SND_FILENAME | SND_NODEFAULT. PlaySoundW is synchronous by default.
    let played = unsafe { PlaySoundW(name.as_ptr(), 0, 0x0002_0002) };
    ensure!(played != 0, "WinMM could not play {}", path.display());
    Ok(())
}

#[cfg(target_os = "linux")]
mod alsa {
    use super::*;
    use std::ffi::{CStr, CString, c_char, c_int, c_long, c_uint, c_ulong, c_void};

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            unsafe { dlclose(self.0) };
        }
    }
    impl Library {
        fn symbol<T: Copy>(&self, name: &CStr) -> Result<T> {
            let pointer = unsafe { dlsym(self.0, name.as_ptr()) };
            ensure!(!pointer.is_null(), "missing ALSA symbol {name:?}");
            ensure!(
                std::mem::size_of::<T>() == std::mem::size_of_val(&pointer),
                "incompatible ALSA symbol"
            );
            Ok(unsafe { std::mem::transmute_copy(&pointer) })
        }
    }

    type Device = *mut c_void;
    type Close = unsafe extern "C" fn(Device) -> c_int;
    struct Pcm(Device, Close);
    impl Drop for Pcm {
        fn drop(&mut self) {
            unsafe { (self.1)(self.0) };
        }
    }

    fn read_wav(raw: &[u8]) -> Result<(u32, u32, &[u8])> {
        ensure!(
            raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WAVE",
            "expected a WAV file"
        );
        let u16_at = |bytes: &[u8]| u16::from_le_bytes(bytes[..2].try_into().unwrap());
        let u32_at = |bytes: &[u8]| u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let mut format = None;
        let mut audio = None;
        let mut pos = 12;
        while pos + 8 <= raw.len() {
            let size = u32_at(&raw[pos + 4..]) as usize;
            let start = pos + 8;
            let end = start.checked_add(size).context("invalid WAV chunk size")?;
            let chunk = raw.get(start..end).context("truncated WAV chunk")?;
            match &raw[pos..pos + 4] {
                b"fmt " => format = Some(chunk),
                b"data" => audio = Some(chunk),
                _ => {}
            }
            pos = end + (size & 1);
        }
        let format = format.context("missing WAV format")?;
        ensure!(
            format.len() >= 16 && u16_at(format) == 1 && u16_at(&format[14..]) == 16,
            "expected PCM16"
        );
        let channels = u16_at(&format[2..]) as u32;
        let rate = u32_at(&format[4..]);
        let audio = audio.context("missing WAV data")?;
        ensure!(
            (1..=2).contains(&channels)
                && (8_000..=192_000).contains(&rate)
                && !audio.is_empty()
                && audio.len() % (channels as usize * 2) == 0,
            "invalid WAV stream"
        );
        Ok((channels, rate, audio))
    }

    pub fn play(path: &Path, device: Option<&str>) -> Result<()> {
        let data = std::fs::read(path)?;
        let (channels, rate, audio) = read_wav(&data)?;
        let name = CString::new(device.unwrap_or("default"))?;
        let library = unsafe { dlopen(c"libasound.so.2".as_ptr(), 2) };
        ensure!(!library.is_null(), "libasound.so.2 is unavailable");
        let lib = Library(library);
        let open: unsafe extern "C" fn(*mut Device, *const c_char, c_int, c_int) -> c_int =
            lib.symbol(c"snd_pcm_open")?;
        let close: Close = lib.symbol(c"snd_pcm_close")?;
        let params: unsafe extern "C" fn(
            Device,
            c_int,
            c_int,
            c_uint,
            c_uint,
            c_int,
            c_uint,
        ) -> c_int = lib.symbol(c"snd_pcm_set_params")?;
        let write: unsafe extern "C" fn(Device, *const c_void, c_ulong) -> c_long =
            lib.symbol(c"snd_pcm_writei")?;
        let recover: unsafe extern "C" fn(Device, c_int, c_int) -> c_int =
            lib.symbol(c"snd_pcm_recover")?;
        let drain: unsafe extern "C" fn(Device) -> c_int = lib.symbol(c"snd_pcm_drain")?;
        let strerror: unsafe extern "C" fn(c_int) -> *const c_char = lib.symbol(c"snd_strerror")?;
        let check = |code: c_int| -> Result<()> {
            if code < 0 {
                let message = unsafe { CStr::from_ptr(strerror(code)) };
                anyhow::bail!("ALSA: {}", message.to_string_lossy());
            }
            Ok(())
        };

        let mut handle = std::ptr::null_mut();
        // SND_PCM_STREAM_PLAYBACK, default blocking device.
        check(unsafe { open(&mut handle, name.as_ptr(), 0, 0) })?;
        let pcm = Pcm(handle, close);
        // SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED.
        check(unsafe { params(pcm.0, 2, 3, channels, rate, 1, 60_000) })?;
        let block = channels as usize * 2;
        let mut cursor = 0;
        let mut attempts = 0;
        while cursor < audio.len() {
            let frames = ((audio.len() - cursor) / block).min(2048);
            let written =
                unsafe { write(pcm.0, audio[cursor..].as_ptr().cast(), frames as c_ulong) };
            if written < 0 {
                attempts += 1;
                ensure!(attempts <= 4, "ALSA exhausted recovery attempts");
                check(unsafe { recover(pcm.0, written as c_int, 1) })?;
            } else {
                ensure!(
                    written > 0 && written as usize <= frames,
                    "ALSA returned an invalid frame count"
                );
                cursor += written as usize * block;
                attempts = 0;
            }
        }
        check(unsafe { drain(pcm.0) })
    }
}

#[cfg(target_os = "linux")]
pub fn play_wav(path: &Path, device: Option<&str>) -> Result<()> {
    alsa::play(path, device)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn play_wav(_path: &Path, _device: Option<&str>) -> Result<()> {
    anyhow::bail!("native WAV playback is unavailable on this platform")
}

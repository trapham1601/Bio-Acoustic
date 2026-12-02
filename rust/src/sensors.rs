//! Đọc thô khoảng cách và hướng trên Linux i2c-dev.
//!
//! Các chuỗi thao tác thanh ghi được chuyển từ trình điều khiển Adafruit MIT đã ghim phiên bản trong dự án.
//! Mẫu ToF chỉ bao phủ trường nhìn của chính nó. Vị trí lắp và hợp nhất vật thể
//! vẫn chưa được hiệu chuẩn.

use serde::Serialize;
use std::io;
use std::thread;
use std::time::{Duration, Instant};

const TOF_ADDRESS: u8 = 0x29;
const IMU_ADDRESS: u8 = 0x28;
const TOF_READY_TIMEOUT: Duration = Duration::from_secs(2);
const TOF_POLL_PERIOD: Duration = Duration::from_millis(10);
const TOF_START: u16 = 0x0087;
const TOF_INTERRUPT: u16 = 0x0086;
const TOF_INITIAL_CONFIG: &[u8] = &[
    0x00, 0x00, 0x00, 0x01, 0x02, 0x00, 0x02, 0x08, 0x00, 0x08, 0x10, 0x01, 0x01, 0x00, 0x00, 0x00,
    0x00, 0xff, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x0b, 0x00, 0x00, 0x02, 0x0a, 0x21,
    0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0xc8, 0x00, 0x00, 0x38, 0xff, 0x01, 0x00, 0x08, 0x00,
    0x00, 0x01, 0xcc, 0x0f, 0x01, 0xf1, 0x0d, 0x01, 0x68, 0x00, 0x80, 0x08, 0xb8, 0x00, 0x00, 0x00,
    0x00, 0x0f, 0x89, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x0d, 0x0e, 0x0e, 0x00,
    0x00, 0x02, 0xc7, 0xff, 0x9b, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
];

pub trait RegisterBus {
    fn write(&mut self, address: u8, bytes: &[u8]) -> io::Result<()>;
    fn write_read(&mut self, address: u8, command: &[u8], bytes: &mut [u8]) -> io::Result<()>;
}

fn read<const N: usize>(
    bus: &mut impl RegisterBus,
    address: u8,
    command: &[u8],
) -> io::Result<[u8; N]> {
    let mut result = [0; N];
    bus.write_read(address, command, &mut result)?;
    Ok(result)
}

fn tof_write(
    bus: &mut impl RegisterBus,
    address: u8,
    register: u16,
    bytes: &[u8],
) -> io::Result<()> {
    let mut payload = Vec::with_capacity(bytes.len() + 2);
    payload.extend(register.to_be_bytes());
    payload.extend(bytes);
    bus.write(address, &payload)
}

fn tof_ready(bus: &mut impl RegisterBus, address: u8) -> io::Result<bool> {
    let [status] = read(bus, address, &0x0031_u16.to_be_bytes())?;
    let [control] = read(bus, address, &0x0030_u16.to_be_bytes())?;
    Ok((status & 1 != 0) == (control & 0x10 == 0))
}

fn init_tof(bus: &mut impl RegisterBus, address: u8, timeout: Duration) -> io::Result<()> {
    let model: [u8; 3] = read(bus, address, &0x010f_u16.to_be_bytes())?;
    if model != [0xea, 0xcc, 0x10] {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Mã mô hình VL53L1X không khớp",
        ));
    }

    tof_write(bus, address, 0x002d, TOF_INITIAL_CONFIG)?;
    let initial_sample = (|| {
        tof_write(bus, address, TOF_START, &[0x40])?;
        let deadline = Instant::now() + timeout;
        while !tof_ready(bus, address)? {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "VL53L1X chưa sẵn sàng trong vòng {} giây kể từ khi khởi tạo",
                        timeout.as_secs_f64()
                    ),
                ));
            }
            thread::sleep(TOF_POLL_PERIOD.min(remaining));
        }
        tof_write(bus, address, TOF_INTERRUPT, &[1])
    })();
    let stopped = tof_write(bus, address, TOF_START, &[0]);
    initial_sample.and(stopped)?;

    // Hoàn tất hiệu chuẩn tham chiếu, sau đó dùng chế độ tầm xa với giới hạn 100 ms.
    for (register, values) in [
        (0x0008, &[0x09][..]),
        (0x000b, &[0x00][..]),
        (0x004b, &[0x0a][..]),
        (0x0060, &[0x0f][..]),
        (0x0063, &[0x0d][..]),
        (0x0069, &[0xb8][..]),
        (0x0078, &[0x0f, 0x0d][..]),
        (0x007a, &[0x0e, 0x0e][..]),
        (0x005e, &[0x01, 0xcc][..]),
        (0x0061, &[0x01, 0xea][..]),
    ] {
        tof_write(bus, address, register, values)?;
    }
    if let Err(error) = tof_write(bus, address, TOF_START, &[0x40]) {
        let _ = tof_write(bus, address, TOF_START, &[0]);
        return Err(error);
    }
    Ok(())
}

fn init_imu(bus: &mut impl RegisterBus, address: u8, pause: impl Fn(Duration)) -> io::Result<()> {
    let [model] = read(bus, address, &[0x00])?;
    if model != 0xa0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Mã chip BNO055 không khớp",
        ));
    }
    bus.write(address, &[0x3d, 0])?;
    pause(Duration::from_millis(20));
    // Lệnh đặt lại có thể khiến thiết bị NACK thao tác ghi trước khi truyền bus kết thúc.
    let _ = bus.write(address, &[0x3f, 0x20]);
    pause(Duration::from_millis(700));
    let [model_after_reset] = read(bus, address, &[0x00])?;
    if model_after_reset != 0xa0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Mã BNO055 không khớp sau khi đặt lại",
        ));
    }
    bus.write(address, &[0x3e, 0])?;
    bus.write(address, &[0x07, 0])?;
    bus.write(address, &[0x3f, 0])?;
    bus.write(address, &[0x07, 1])?;
    // Giữ nguyên các trường khác trong thanh ghi trang 1.
    for (register, mask, setting) in [(0x08, 0xfc, 1), (0x0a, 0x38, 0), (0x09, 0x78, 5)] {
        let [value] = read(bus, address, &[register])?;
        bus.write(address, &[register, (value & mask) | setting])?;
    }
    bus.write(address, &[0x07, 0])?;
    bus.write(address, &[0x3d, 0x0c])?;
    pause(Duration::from_millis(20));
    Ok(())
}

#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SensorState {
    Missing,
    Ready,
    Cached,
    Unavailable,
    Error,
}

#[derive(Debug, Serialize, Clone)]
pub struct RangeReading {
    pub state: SensorState,
    pub distance_m: Option<f64>,
    pub fresh: bool,
    pub age_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Serialize, Clone)]
pub struct Orientation {
    pub state: SensorState,
    pub euler_degrees_driver_order: Option<[f64; 3]>,
    pub quaternion_driver_order: Option<[f64; 4]>,
    pub calibration_sys_gyro_accel_mag: Option<[u8; 4]>,
    pub calibrated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Serialize, Clone)]
pub struct SensorSample {
    pub acquired_monotonic_s: f64,
    pub vl53l1x: RangeReading,
    pub bno055: Orientation,
    pub mounting_calibrated: bool,
    pub object_distance_fusion: &'static str,
    pub range_scope: &'static str,
}

pub struct SensorSampler<B: RegisterBus> {
    bus: B,
    tof: Option<u8>,
    imu: Option<u8>,
    last_range: Option<(f64, Duration)>,
    stale_after: Duration,
}

impl<B: RegisterBus> SensorSampler<B> {
    pub fn open(bus: B) -> (Self, std::collections::BTreeMap<&'static str, String>) {
        Self::open_with(bus, TOF_READY_TIMEOUT, thread::sleep)
    }

    fn open_with(
        mut bus: B,
        timeout: Duration,
        pause: impl Fn(Duration),
    ) -> (Self, std::collections::BTreeMap<&'static str, String>) {
        let mut errors = std::collections::BTreeMap::new();
        let tof = match init_tof(&mut bus, TOF_ADDRESS, timeout) {
            Ok(()) => Some(TOF_ADDRESS),
            Err(error) => {
                errors.insert("vl53l1x", error.to_string());
                None
            }
        };
        let imu = match init_imu(&mut bus, IMU_ADDRESS, pause) {
            Ok(()) => Some(IMU_ADDRESS),
            Err(error) => {
                errors.insert("bno055", error.to_string());
                None
            }
        };
        (
            Self {
                bus,
                tof,
                imu,
                last_range: None,
                stale_after: Duration::from_millis(500),
            },
            errors,
        )
    }

    pub fn set_stale_after(&mut self, stale_after: Duration) {
        self.stale_after=stale_after;
    }

    pub fn sample(&mut self, acquired_at: Duration) -> SensorSample {
        SensorSample {
            acquired_monotonic_s: acquired_at.as_secs_f64(),
            vl53l1x: self.read_range(acquired_at),
            bno055: self.read_orientation(),
            mounting_calibrated: false,
            object_distance_fusion: "NOT_CALIBRATED",
            range_scope: "Chỉ trong trường nhìn của VL53L1X",
        }
    }

    fn read_range(&mut self, now: Duration) -> RangeReading {
        let mut output = RangeReading {
            state: SensorState::Missing,
            distance_m: None,
            fresh: false,
            age_s: None,
            error: None,
        };
        if let Some(address) = self.tof {
            let reading: io::Result<Option<u16>> = (|| {
                if !tof_ready(&mut self.bus, address)? {
                    return Ok(None);
                }
                let value = (|| {
                    let [status] = read(&mut self.bus, address, &0x0089_u16.to_be_bytes())?;
                    if status != 9 {
                        return Ok(0);
                    }
                    Ok(u16::from_be_bytes(read(
                        &mut self.bus,
                        address,
                        &0x0096_u16.to_be_bytes(),
                    )?))
                })();
                let cleared = tof_write(&mut self.bus, address, TOF_INTERRUPT, &[1]);
                value.and_then(|mm| cleared.map(|()| Some(mm)))
            })();
            match reading {
                Ok(Some(mm)) if (1..=4000).contains(&mm) => {
                    self.last_range = Some((f64::from(mm) / 1000., now));
                    output.fresh = true;
                }
                Ok(Some(_)) => self.last_range = None,
                Ok(None) => {}
                Err(error) => {
                    self.last_range = None;
                    output.state = SensorState::Error;
                    output.error = Some(error.to_string());
                    return output;
                }
            }
            output.state = SensorState::Unavailable;
            if let Some((meters, measured_at)) = self.last_range {
                let age = now.saturating_sub(measured_at);
                output.age_s = Some(age.as_secs_f64());
                if age <= self.stale_after {
                    output.distance_m = Some(meters);
                    output.state = if output.fresh {
                        SensorState::Ready
                    } else {
                        SensorState::Cached
                    };
                }
            }
        }
        output
    }

    fn read_orientation(&mut self) -> Orientation {
        let mut output = Orientation {
            state: SensorState::Missing,
            euler_degrees_driver_order: None,
            quaternion_driver_order: None,
            calibration_sys_gyro_accel_mag: None,
            calibrated: false,
            error: None,
        };
        if let Some(address) = self.imu {
            let data = (|| -> io::Result<([u8; 6], [u8; 8], u8)> {
                let euler = read(&mut self.bus, address, &[0x1a])?;
                let quaternion = read(&mut self.bus, address, &[0x20])?;
                let [calibration] = read(&mut self.bus, address, &[0x35])?;
                Ok((euler, quaternion, calibration))
            })();
            match data {
                Ok((euler, quaternion, calibration)) => {
                    let scale = |bytes: &[u8], i: usize, denominator: f64| {
                        f64::from(i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
                            / denominator
                    };
                    output.state = SensorState::Ready;
                    output.euler_degrees_driver_order =
                        Some(std::array::from_fn(|i| scale(&euler, i, 16.)));
                    output.quaternion_driver_order =
                        Some(std::array::from_fn(|i| scale(&quaternion, i, 16384.)));
                    output.calibration_sys_gyro_accel_mag =
                        Some([6, 4, 2, 0].map(|shift| (calibration >> shift) & 3));
                    output.calibrated = calibration == 0xff;
                }
                Err(error) => {
                    output.state = SensorState::Error;
                    output.error = Some(error.to_string());
                }
            }
        }
        output
    }

    pub fn close(&mut self) -> io::Result<()> {
        if let Some(address) = self.tof.take() {
            tof_write(&mut self.bus, address, TOF_START, &[0])
        } else {
            Ok(())
        }
    }
}

impl<B: RegisterBus> Drop for SensorSampler<B> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(any(target_os = "linux", test))]
struct SamplingClock {
    interval: Duration,
    gap_limit: Duration,
    next: Duration,
    last: Option<Duration>,
    maximum_gap: Duration,
    gaps_over_limit: u64,
    skipped_slots: u64,
}

#[cfg(any(target_os = "linux", test))]
impl SamplingClock {
    fn new(interval: Duration, gap_limit: Duration) -> Self {
        Self {
            interval,
            gap_limit,
            next: Duration::ZERO,
            last: None,
            maximum_gap: Duration::ZERO,
            gaps_over_limit: 0,
            skipped_slots: 0,
        }
    }

    fn record_gap(&mut self, now: Duration) {
        if let Some(last) = self.last {
            let gap = now.saturating_sub(last);
            self.maximum_gap = self.maximum_gap.max(gap);
            self.gaps_over_limit += u64::from(gap > self.gap_limit);
        }
    }

    fn acquire(&mut self, now: Duration) {
        self.record_gap(now);
        let late = now.saturating_sub(self.next);
        if late >= self.interval {
            let skipped =
                u64::try_from(late.as_nanos() / self.interval.as_nanos()).unwrap_or(u64::MAX);
            self.skipped_slots = self.skipped_slots.saturating_add(skipped);
            self.next = now;
        }
        self.last = Some(now);
        self.next += self.interval;
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::RegisterBus;
    use std::ffi::{c_int, c_ulong};
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::fd::AsRawFd;

    const I2C_RDWR: c_ulong = 0x0707;
    const I2C_M_RD: u16 = 1;

    #[repr(C)]
    struct I2cMessage {
        address: u16,
        flags: u16,
        len: u16,
        data: *mut u8,
    }

    #[repr(C)]
    struct I2cTransfer {
        messages: *mut I2cMessage,
        count: u32,
    }

    unsafe extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    pub struct I2cDev(File);

    impl I2cDev {
        pub fn open(number: u8) -> io::Result<Self> {
            OpenOptions::new()
                .read(true)
                .write(true)
                .open(format!("/dev/i2c-{number}"))
                .map(Self)
        }

        fn transfer(&self, messages: &mut [I2cMessage]) -> io::Result<()> {
            let mut data = I2cTransfer {
                messages: messages.as_mut_ptr(),
                count: messages.len() as u32,
            };
            // Cấu trúc này khớp với struct UAPI I2C của Linux. Bộ đệm thông điệp
            // tiếp tục tồn tại và chỉ được mượn duy nhất cho tới khi ioctl đồng bộ trả về.
            let result =
                unsafe { ioctl(self.0.as_raw_fd(), I2C_RDWR, &mut data as *mut I2cTransfer) };
            if result < 0 {
                Err(io::Error::last_os_error())
            } else if result as usize != messages.len() {
                Err(io::Error::other("giao dịch I2C chưa hoàn tất"))
            } else {
                Ok(())
            }
        }
    }

    fn message(address: u8, flags: u16, bytes: &mut [u8]) -> io::Result<I2cMessage> {
        let len = u16::try_from(bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "Thông điệp I2C quá dài"))?;
        Ok(I2cMessage {
            address: address.into(),
            flags,
            len,
            data: bytes.as_mut_ptr(),
        })
    }

    impl RegisterBus for I2cDev {
        fn write(&mut self, address: u8, bytes: &[u8]) -> io::Result<()> {
            let mut bytes = bytes.to_vec();
            self.transfer(&mut [message(address, 0, &mut bytes)?])
        }

        fn write_read(&mut self, address: u8, command: &[u8], buffer: &mut [u8]) -> io::Result<()> {
            let mut command = command.to_vec();
            self.transfer(&mut [
                message(address, 0, &mut command)?,
                message(address, I2C_M_RD, buffer)?,
            ])
        }
    }
}

#[cfg(target_os = "linux")]
pub struct LinuxSensorSampler {
    sampler: SensorSampler<linux::I2cDev>,
}

#[cfg(target_os = "linux")]
impl LinuxSensorSampler {
    pub fn open(bus: u8) -> io::Result<(Self, std::collections::BTreeMap<&'static str, String>)> {
        let device=linux::I2cDev::open(bus)?;
        let (sampler,errors)=SensorSampler::open(device);
        Ok((Self { sampler },errors))
    }

    pub fn sample(&mut self, acquired_at: Duration) -> SensorSample {
        self.sampler.sample(acquired_at)
    }

    pub fn set_stale_after(&mut self, stale_after: Duration) {
        self.sampler.set_stale_after(stale_after);
    }

    pub fn close(&mut self) -> io::Result<()> {
        self.sampler.close()
    }
}

#[cfg(target_os = "linux")]
pub fn run_sensor_stream(bus: u8, seconds: u64) -> anyhow::Result<()> {
    use anyhow::Context;
    use serde_json::json;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    anyhow::ensure!(
        (1..=7200).contains(&seconds),
        "thời lượng cảm biến phải từ 1 đến 7200 giây"
    );
    let device = linux::I2cDev::open(bus).with_context(|| format!("không mở được /dev/i2c-{bus}"))?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_signal = Arc::clone(&stop);
    ctrlc::set_handler(move || stop_signal.store(true, Ordering::Relaxed))?;

    let (mut sampler, errors) = SensorSampler::open(device);
    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "{}",
        json!({
            "kind": "START",
            "state": if errors.is_empty() {"OPENED"} else {"PARTIAL"},
            "errors": errors, "bus": bus, "tof_address": "0x29", "imu_address": "0x28",
            "timing_budget_ms": 100, "physical_calibration": "NOT_TESTED"
        })
    )?;
    stdout.flush()?;

    let mut timing = SamplingClock::new(Duration::from_millis(100), Duration::from_millis(500));
    let started = Instant::now();
    let limit = Duration::from_secs(seconds);
    let mut samples = 0_u64;
    let mut bad_samples = 0_u64;
    let mut failures = 0_u64;
    let mut observed = std::collections::BTreeSet::new();
    let mut first_sample = None;
    while !stop.load(Ordering::Relaxed) {
        let now = started.elapsed();
        if now >= limit {
            break;
        }
        first_sample.get_or_insert(now);
        timing.acquire(now);
        let sample = sampler.sample(now);
        samples += 1;
        if sample.vl53l1x.state == SensorState::Ready {
            observed.insert("vl53l1x");
        }
        if sample.bno055.state == SensorState::Ready {
            observed.insert("bno055");
        }
        if !matches!(
            sample.vl53l1x.state,
            SensorState::Ready | SensorState::Cached
        ) || sample.bno055.state != SensorState::Ready
        {
            bad_samples += 1;
            failures += u64::from(now >= sampler.stale_after);
        }
        serde_json::to_writer(&mut stdout, &sample)?;
        stdout.write_all(b"\n")?;
        stdout.flush()?;
        thread::sleep(timing.next.min(limit).saturating_sub(started.elapsed()));
    }
    timing.record_gap(started.elapsed().min(limit));
    let observed_hz = first_sample
        .zip(timing.last)
        .filter(|(first, last)| last > first)
        .map(|(first, last)| (samples - 1) as f64 / (last - first).as_secs_f64());
    let closed = sampler.close();
    let stop_error = closed.as_ref().err().map(ToString::to_string);
    writeln!(
        stdout,
        "{}",
        json!({
            "kind": "SUMMARY", "samples": samples, "requested_hz": 10,
            "observed_hz": observed_hz, "unavailable_or_error_samples": bad_samples,
            "unavailable_after_initial_grace": failures, "devices_with_data": observed,
            "initialization_errors": errors, "skipped_sample_slots": timing.skipped_slots,
            "sample_gaps_over_limit": timing.gaps_over_limit,
            "maximum_sample_gap_s": timing.maximum_gap.as_secs_f64(), "stop_error": stop_error,
            "hardware_calibration": "NOT_TESTED"
        })
    )?;
    stdout.flush()?;
    closed?;
    anyhow::ensure!(
        !stop.load(Ordering::Relaxed)
            && errors.is_empty()
            && failures == 0
            && timing.gaps_over_limit == 0
            && observed.len() == 2,
        "luồng cảm biến bị ngắt hoặc suy giảm, xem SUMMARY"
    );
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn run_sensor_stream(_bus: u8, _seconds: u64) -> anyhow::Result<()> {
    anyhow::bail!("I2C gốc cần thiết bị Linux /dev/i2c-N")
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Registers {
        writes: Vec<(u8, Vec<u8>)>,
        tof_model: [u8; 3],
        ready: bool,
        range_status: u8,
        range_error: bool,
        imu_missing: bool,
        imu_error: bool,
    }

    impl Default for Registers {
        fn default() -> Self {
            Self {
                writes: Vec::new(),
                tof_model: [0xea, 0xcc, 0x10],
                ready: true,
                range_status: 9,
                range_error: false,
                imu_missing: false,
                imu_error: false,
            }
        }
    }

    impl RegisterBus for Registers {
        fn write(&mut self, address: u8, bytes: &[u8]) -> io::Result<()> {
            self.writes.push((address, bytes.to_vec()));
            Ok(())
        }

        fn write_read(&mut self, address: u8, command: &[u8], bytes: &mut [u8]) -> io::Result<()> {
            match (address, command) {
                (TOF_ADDRESS, [0x01, 0x0f]) => bytes.copy_from_slice(&self.tof_model),
                (TOF_ADDRESS, [0, 0x31]) => bytes[0] = u8::from(self.ready),
                (TOF_ADDRESS, [0, 0x30]) => bytes[0] = 1,
                (TOF_ADDRESS, [0, 0x89]) => bytes[0] = self.range_status,
                (TOF_ADDRESS, [0, 0x96]) if self.range_error => {
                    return Err(io::Error::other("lỗi đọc ToF giả lập"));
                }
                (TOF_ADDRESS, [0, 0x96]) => bytes.copy_from_slice(&1250_u16.to_be_bytes()),
                (IMU_ADDRESS, [0]) if self.imu_missing => {
                    return Err(io::Error::other("injected IMU address NACK"));
                }
                (IMU_ADDRESS, [0]) => bytes[0] = 0xa0,
                (IMU_ADDRESS, [0x1a]) if self.imu_error => {
                    return Err(io::Error::other("lỗi đọc IMU giả lập"));
                }
                (IMU_ADDRESS, [0x1a]) => bytes.copy_from_slice(&[0x40, 0x01, 0xc0, 0xff, 0, 0]),
                (IMU_ADDRESS, [0x20]) => bytes.copy_from_slice(&[0, 0x40, 0, 0, 0, 0, 0, 0]),
                (IMU_ADDRESS, [0x35]) => bytes[0] = 0xff,
                (IMU_ADDRESS, [0x08..=0x0a]) => bytes[0] = 0x80,
                _ => panic!("lần đọc bus không mong đợi: {address:#x} {command:02x?}"),
            }
            Ok(())
        }
    }

    fn fixture(
        bus: Registers,
    ) -> (
        SensorSampler<Registers>,
        std::collections::BTreeMap<&'static str, String>,
    ) {
        SensorSampler::open_with(bus, Duration::ZERO, |_| ())
    }

    #[test]
    fn initializes_both_sensors_and_decodes_raw_range_orientation_and_calibration() {
        let (mut sampler, errors) = fixture(Registers::default());
        assert!(errors.is_empty());
        assert_eq!(sampler.bus.writes[0].0, TOF_ADDRESS);
        assert_eq!(&sampler.bus.writes[0].1[..2], &[0, 0x2d]);
        assert_eq!(sampler.bus.writes[0].1.len(), 93);
        assert!(
            sampler
                .bus
                .writes
                .contains(&(TOF_ADDRESS, vec![0, 0x5e, 0x01, 0xcc]))
        );
        assert!(
            sampler
                .bus
                .writes
                .contains(&(IMU_ADDRESS, vec![0x3d, 0x0c]))
        );

        let sample = sampler.sample(Duration::ZERO);
        assert_eq!(sample.vl53l1x.state, SensorState::Ready);
        assert_eq!(sample.vl53l1x.distance_m, Some(1.25));
        assert_eq!(
            sample.bno055.euler_degrees_driver_order,
            Some([20., -4., 0.])
        );
        assert_eq!(
            sample.bno055.quaternion_driver_order,
            Some([1., 0., 0., 0.])
        );
        assert_eq!(sample.bno055.calibration_sys_gyro_accel_mag, Some([3; 4]));
        assert!(sample.bno055.calibrated && !sample.mounting_calibrated);
        sampler.close().unwrap();
        assert_eq!(
            sampler.bus.writes.last(),
            Some(&(TOF_ADDRESS, vec![0, 0x87, 0]))
        );
    }

    #[test]
    fn never_ready_tof_stops_and_leaves_imu_operational() {
        let (mut sampler, errors) = fixture(Registers {
            ready: false,
            ..Registers::default()
        });
        assert!(errors["vl53l1x"].contains("chưa sẵn sàng"));
        assert!(!errors.contains_key("bno055"));
        assert_eq!(
            sampler.bus.writes[..3]
                .iter()
                .map(|entry| entry.0)
                .collect::<Vec<_>>(),
            [TOF_ADDRESS; 3]
        );
        assert_eq!(sampler.bus.writes[2].1, [0, 0x87, 0]);
        let sample = sampler.sample(Duration::ZERO);
        assert_eq!(sample.vl53l1x.state, SensorState::Missing);
        assert_eq!(sample.bno055.state, SensorState::Ready);
    }

    #[test]
    fn raw_range_expiration_and_independent_errors() {
        let (mut sampler, _) = fixture(Registers::default());
        assert_eq!(
            sampler.sample(Duration::ZERO).vl53l1x.state,
            SensorState::Ready
        );
        sampler.bus.ready = false;
        sampler.bus.imu_error = true;
        let sample = sampler.sample(Duration::from_millis(200));
        assert_eq!(sample.vl53l1x.state, SensorState::Cached);
        assert_eq!(sample.bno055.state, SensorState::Error);
        let stale = sampler.sample(Duration::from_millis(501)).vl53l1x;
        assert_eq!(stale.state, SensorState::Unavailable);
        assert_eq!(stale.distance_m, None);
        sampler.bus.ready = true;
        sampler.bus.imu_error = false;
        sampler.bus.range_error = true;
        let sample = sampler.sample(Duration::from_millis(600));
        assert_eq!(sample.vl53l1x.state, SensorState::Error);
        assert_eq!(sample.bno055.state, SensorState::Ready);
        assert_eq!(
            sampler.bus.writes.last(),
            Some(&(TOF_ADDRESS, vec![0, 0x86, 1]))
        );
        sampler.bus.range_error = false;
        sampler.bus.range_status = 4;
        assert_eq!(
            sampler.sample(Duration::from_millis(700)).vl53l1x.state,
            SensorState::Unavailable
        );
        sampler.bus.range_status = 9;
        assert_eq!(
            sampler.sample(Duration::from_millis(800)).vl53l1x.state,
            SensorState::Ready
        );
    }

    #[test]
    fn wrong_tof_model_gets_no_writes_and_missing_imu_reports_missing() {
        let (mut invalid_tof, errors) = fixture(Registers {
            tof_model: [0x12, 0x34, 0x56],
            ..Registers::default()
        });
        assert!(errors.contains_key("vl53l1x"));
        assert!(
            invalid_tof
                .bus
                .writes
                .iter()
                .all(|(address, _)| *address == IMU_ADDRESS)
        );
        let sample = invalid_tof.sample(Duration::ZERO);
        assert_eq!(sample.vl53l1x.state, SensorState::Missing);
        assert_eq!(sample.bno055.state, SensorState::Ready);

        let (mut missing_imu, errors) = fixture(Registers {
            imu_missing: true,
            ..Registers::default()
        });
        assert!(errors["bno055"].contains("NACK"));
        let sample = missing_imu.sample(Duration::ZERO);
        assert_eq!(sample.vl53l1x.state, SensorState::Ready);
        assert_eq!(sample.bno055.state, SensorState::Missing);
    }

    #[test]
    fn sampling_clock_rebases_after_long_gap() {
        let ms = Duration::from_millis;
        let mut timing = SamplingClock::new(ms(100), ms(250));
        timing.acquire(ms(0));
        timing.acquire(ms(100));
        timing.acquire(ms(750));
        assert_eq!(timing.skipped_slots, 5);
        assert_eq!(timing.gaps_over_limit, 1);
        assert_eq!(timing.maximum_gap, ms(650));
        assert_eq!(timing.next, ms(850));
        timing.acquire(ms(851));
        assert_eq!(timing.next, ms(950));
        assert_eq!(timing.gaps_over_limit, 1);
    }
}

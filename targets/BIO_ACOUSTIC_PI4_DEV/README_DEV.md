# BIO ACOUSTIC Pi 4 development transfer

Development candidate for Raspberry Pi 4 with 4GB RAM and Raspberry Pi OS 64-bit.
The source, selected CPU models, Vietnamese voice, SOFA and licensed object
recordings are included. Linux dependencies are installed on the Pi with
scripts/setup_pi4.sh and are fetched from the package repositories.

## Mở bằng một nút trên Pi 4

1. Chép cả thư mục bộ cài sang Raspberry Pi OS 64-bit.
2. Mở Terminal **trên Pi**, tại thư mục đã chép, rồi chạy
   `bash 00_MO_PI4.sh`. Lệnh này dùng được trên Raspberry Pi OS Desktop
   và Lite. Trên Pi có giao diện, bạn cũng có thể mở biểu tượng
   **00_MO_BIO_ACOUSTIC_PI4.desktop** nếu trình quản lý tệp cho phép thực thi.
   Windows File Explorer dùng để xem và chép bộ cài sang Pi.
3. Chọn **1. Rust**, **2. Python** hoặc **3. Tự động**. Bộ khởi động dùng
   các phụ thuộc đã cài và tự cài phần còn thiếu cho bản được chọn.
   Lượt cài có thể cần mạng và mật khẩu sudo.

**Tự động** ưu tiên Rust nếu đã sẵn sàng. Nếu chỉ Python sẵn sàng, bộ khởi động
dùng Python. Khi cả hai cần cài, bộ khởi động thử chuẩn bị Rust trước rồi
thử Python nếu bước chuẩn bị Rust thất bại. Mỗi lượt chỉ chạy một bản.

Sau lần mở đầu tiên, chọn **BIO-ACOUSTIC Pi 4** trong menu ứng dụng. Có thể
dùng `bash 00_MO_PI4.sh --rust`, `bash 00_MO_PI4.sh --python` hoặc
`bash 00_MO_PI4.sh --auto` từ Terminal để chọn ngay. Nhấn Ctrl+C để dừng.

Các lệnh mở riêng vẫn dùng được nếu cần. Biểu tượng Python riêng do
`bash scripts/setup_pi4.sh` tạo, còn biểu tượng Rust riêng do
`bash rust/CAI_NUT_MO_RUST_PI4.sh` tạo.

For separate hardware checks, use `bash scripts/pi_check.sh --probe --seconds 60`.
Để ghi kết quả chạy hai giờ, dùng
`.venv/bin/python tools/target_acceptance.py run --target pi4 --out "$HOME/.local/state/bioacoustic/pi4/reports/pi4_soak"`.
Báo cáo hệ thống và nhật ký cảm biến mặc định nằm trong
`~/.local/state/bioacoustic/pi4/reports` hoặc trong `XDG_STATE_HOME` nếu đã đặt.
Đặt `BIO_ACOUSTIC_REPORT_DIR` để đổi nơi lưu báo cáo hệ thống và cảm biến.

The UVC camera mode is requested at 1280x720 and 30 FPS. Detector throughput,
range calibration, sound localization and complete hardware behavior require
measurements on a Pi. The detector uses three ONNX CPU threads and relative depth
uses one, with idle spinning disabled. The current COCO detector has 80 classes
including refrigerator and bottle. Fan, shoe rack and semantic wall or corner
coverage are incomplete in this CPU target. The acceptance manifest requires a
detector rate of at least 30 FPS.

The Pi package includes the new doorbell, electric kettle, vacuum cleaner and
washing-machine recordings in its sound catalog. The current Pi COCO detector
does not identify those four classes, so their cues cannot auto-trigger in this
profile yet. Windows YOLOE has those four prompts enabled.

Recognized objects with a local recording start a spatial auditory icon that
repeats with a class-specific quiet gap while the track remains active. The cue's
stereo position follows the track, fades when tracking expires, and is limited to
two simultaneous sources. TTS scheduling remains independent. These are recorded
class cues, not a live microphone recording of the detected object. Recording credits are in
assets/real_sounds/catalog_*.json. Run the following command to verify class coverage
.venv/bin/python tools/check_object_audio_catalog.py --profile pi4

 The objects_and_alerts mode reads a short Vietnamese
name after the class is stable for at least 0.18 seconds across new camera
samples. Gaps of up to 0.35 seconds preserve confirmation. Each sustained
presence is named once, with at least three seconds between object announcements. A class becomes eligible again after it has been
absent for four seconds. Stale names expire, stable warnings take priority and
the post-speech pause is 1.35 seconds. Run
bash scripts/start_pi4.sh --speech-mode alerts_only to limit speech to warnings.
Accepted utterances are spoken serially to completion. A stable warning moves
ahead of waiting object names but never interrupts the sentence already playing;
the shared audio stream lowers object cues while speech is active.

Use BNO055 at I2C address 0x28 and VL53L1X at 0x29. The preflight identifies
the sensors. After enabling I2C bus 1, install optional sensor drivers with
bash scripts/setup_pi_sensors.sh, then run .venv/bin/python
tools/pi_sensor_stream.py --duration 60. The stream reads actual ToF centimeters
and converts to meters, checks sample age, and records raw BNO055 orientation
and calibration status. The stream log rotates at 4MB with two backups.
Calibration and range/orientation fusion require measurements on the assembled
device. The live Pi process now polls these sensors asynchronously. A calibrated
front-facing VL53L1X reading can reinforce a close-front warning; the BNO055 can
filter corridor hypotheses during camera turns only when its mounting is
calibrated. Relative depth can suggest paired side surfaces but cannot measure
clearance. Keep sensors.mounting_calibrated=false until the camera and sensors
are fixed in their final positions and checked against known targets. See
docs/CORRIDOR_ASSIST.md. The configured storage budget is 120000000000 bytes.

Python Pi launcher đã nối cảm biến vào luồng sống. Mã nguồn Rust trong thư mục
phát triển cũng đã có nhánh này, nhưng binary ARM64 đóng gói sẵn chưa được dựng
lại; dùng bản Python để nhận cải tiến hiện tại cho tới khi dựng lại Rust.

The setup script creates native virtual environments on the Pi. SHA256 values
for all copied files are in TRANSFER_MANIFEST.json. This is a development
transfer tree with release gate BLOCKED.

## Bản Rust phát triển

Để mở thẳng Rust bằng một biểu tượng riêng, chạy
`bash rust/CAI_NUT_MO_RUST_PI4.sh` bằng tài khoản desktop. Nút chung
**BIO-ACOUSTIC Pi 4** vẫn cho chọn cả hai bản.
Dùng `bash 01_MO_RUST_PI4.sh --check` để kiểm tra tệp và hồ sơ.
Rust ARM64 hiện được biên dịch release với V4L2 bật và mục tiêu CPU Cortex-A72 cho Pi 4. Rust chạy với ONNX Runtime ARM64 và 122 câu tiếng Việt đã tạo sẵn. Bộ cài
kèm Piper native ARM64 để tổng hợp các câu ngoài bộ nhớ. Câu quá hạn bị bỏ qua.
Phép đo trên Pi 4 thật, tích hợp cảm biến và 720p30 vẫn chờ nghiệm thu.

The Pi Python ONNX detector also accepts a custom detect checkpoint when its
ordered class list is placed beside the model as `<model-stem>.labels.json`.
The model and labels must be copied together. The current Pi model remains the
default until a new model is evaluated on the actual Pi. See
`docs/OBJECT_MODEL_TRAINING.md` for the expanded-class process.

The Python and Rust sources contain optional YAMNet microphone event detection
for footsteps, horns, engine-like sounds, doorbells, barking, fans, sirens, and
alarms. Python is disabled by default. List Python inputs with
`bash scripts/start_pi4.sh --list-audio-input-devices`; opt in with
`bash scripts/start_pi4.sh --audio-events --audio-input-device INDEX`.
The currently packaged Rust ARM64 binary predates microphone support, so its
launcher prints a warning and runs the other Rust functions. Rebuild it from a
full repository clone with `bash scripts/build_rust_pi4.sh`; the launcher then
enables microphone classification. Choose an input by setting
`BIO_RUST_MIC_DEVICE` to its index or exact name. Rust source/build requires
Rust 1.88+, `pkg-config`, and ALSA development headers. The script backs up the
ARM64 binary before replacing it. After rebuilding, list microphone inputs
with `./rust/bin/bioacoustic-rust-pi4-aarch64 --project-root . --config
configs/raspberry_pi_4.json list-audio-inputs`.
The microphone buffer stays in RAM and is not saved. Events are spoken as
non-directional sound categories through the queued TTS. Pi inference load,
audio output, and long-run behavior remain unmeasured on Pi hardware.

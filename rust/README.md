# BIO-ACOUSTIC bằng Rust

Bản phát triển dùng mã Rust, thư viện ONNX Runtime native và tài nguyên cục bộ của BIO-ACOUSTIC. Chọn hồ sơ Pi để chạy YOLOv8n và Depth Anything V2 Small. Độ sâu là tương đối và chưa hiệu chuẩn theo mét.

## Mở bằng một nút

- Windows. Mở `MO_RUST_WINDOWS.cmd` trong thư mục `rust/`. Nút gọi hồ sơ P10 CUDA, camera và đầu ra mặc định của Windows. Thêm `--check` khi cần xác minh tài nguyên từ dòng lệnh. Chạy `MO_RUST_WINDOWS.cmd --check-camera` để đo riêng hình camera qua Media Foundation, không tải mô hình hoặc mở âm thanh. Log phiên nằm ngoài mã nguồn tại `Documents/BIO-ACOUSTIC-ARCHIVE/sessions/windows-rust`.
- Raspberry Pi OS 64-bit. Cây `targets/BIO_ACOUSTIC_PI4_DEV` có sẵn bản ARM64, launcher và ONNX Runtime. Chạy `bash scripts/setup_pi4.sh` bằng tài khoản desktop để cài các mục mở. Sau đó mở **BIO-ACOUSTIC Rust Pi 4** trong menu ứng dụng hoặc mở tệp `rust/00_MO_BIO_ACOUSTIC_RUST_PI4.desktop`. Có thể tạo lại biểu tượng bằng `bash rust/CAI_NUT_MO_RUST_PI4.sh` sau khi chuyển thư mục.
- Binary ARM64 đóng gói sẵn cần được dựng lại để có YAMNet: từ bản clone đầy đủ, chạy `bash scripts/build_rust_pi4.sh` trong thư mục target Pi sau khi cài Rust 1.88+. Script sao lưu binary hiện tại trước khi thay.
- Nhấn Ctrl+C để dừng. `bash rust/MO_RUST_PI4.sh --check` kiểm tra tệp trên AArch64. Bản thử phát qua ALSA mặc định và dùng bộ câu Piper có sẵn. Có thể đặt `BIO_RUST_PIPER_EXE` tới Piper native để tạo câu ngoài bộ nhớ.

## Chạy bằng dòng lệnh trên Windows

Mở PowerShell ở thư mục gốc BIO-ACOUSTIC. Bản dựng cần thư viện `onnxruntime.dll` của dự án. Nếu thư viện nằm ở đường dẫn khác, truyền `--ort-lib DUONG_DAN` cho lệnh.

```powershell
$exe = '.\rust\bin\bioacoustic-rust.exe'
& $exe check
& $exe --help
```

After changing Rust source or cloning an updated revision, run
`powershell -ExecutionPolicy Bypass -File .\rust\build_windows.ps1` to rebuild
the launcher binary. The script backs up an existing binary outside the source
tree before replacing it.

Viết âm ghi của tủ lạnh thành WAV stereo với bộ lọc góc trái, rồi thử tạo câu tiếng Việt với Piper native. Hai tệp đầu ra phải có tên mới.

```powershell
& $exe cue --label refrigerator --azimuth -35 --output '.\tu-lanh-trai.wav'
$piper = '.\path\to\piper.exe'
& $exe speak --engine $piper --text 'Tủ lạnh.' --output '.\tu-lanh-tts.wav'
```

Chỉ khi cần nghe qua thiết bị mặc định của Windows, thêm `--audio-device default --cues-dir .\rust-cues-moi` vào lệnh `run`. Để phân loại âm thanh môi trường, thêm `--audio-events`; có thể chọn microphone bằng `--audio-input-device INDEX`, tên thiết bị hoặc `default`. Dùng `list-audio-inputs` để xem thiết bị. Nút Rust Windows bật YAMNet mặc định; Pi bật sau khi dựng lại binary ARM64. Model chạy CPU với cửa sổ 0,96 giây, xét lại mỗi 0,48 giây; ngưỡng xác nhận, cooldown và câu tiếng Việt lấy từ profile. Âm thanh microphone chỉ nằm trong RAM, không được ghi xuống đĩa. YAMNet phân loại nhóm âm thanh, không xác định hướng hoặc vị trí nguồn. Microphone phải được hệ điều hành cho phép. Log phiên và bản backup Rust Windows được lưu tại `Documents/BIO-ACOUSTIC-ARCHIVE`, ngoài cây mã nguồn.

Thư mục cue phải chưa tồn tại. Bản thu vật thể phát có hạn dùng ngắn. TTS phát tuần tự hết từng câu; cảnh báo được xếp trước các câu đang chờ, nhưng không ngắt câu hiện tại. Sau mỗi câu có khoảng nghỉ 1,35 giây. Bộ câu tiếng Việt có sẵn dùng cùng giọng Piper của dự án. Chỉ định `--piper-exe $piper` để tạo thêm câu ngoài bộ nhớ sẵn có. Lệnh `play-wav --input TEP_WAV` phát một tệp riêng.

## Hồ sơ Windows P10 trên RTX 3060

Ba mô hình ONNX xuất từ checkpoint gốc nằm trong thư mục kiểm thử, cùng dấu SHA-256 của mô hình và prompt. Rust kiểm tra các dấu này trước khi mở hồ sơ.

Hồ sơ này gọi YOLO26m, YOLO26s-depth và YOLOE-26s bằng ONNX Runtime CUDA. Rust kiểm tra checksum của 17 prompt gốc trong ONNX receipt; gói prompt hiện tại giữ nguyên 17 vector đó rồi thêm bốn lớp cho Python. ONNX Rust vẫn là mô hình tĩnh 17 lớp, nên bốn lớp thêm chưa được detector Rust nhận diện cho tới khi xuất lại ONNX. Phiên chạy trả khoảng cách mét ước lượng ở trường `estimated_m_unverified`. Các phép thử phát lại và báo cáo riêng được lưu ngoài repository.

## Dựng và chạy trên Pi

Dựng với Rust từ thư mục gốc. Raspberry Pi OS 64-bit cần thư viện ONNX Runtime AArch64 tương thích và quyền truy cập V4L2, ALSA hoặc I²C tương ứng với lệnh chạy.

```bash
cargo build --release --locked --manifest-path rust/Cargo.toml
cargo test --release --locked --manifest-path rust/Cargo.toml
./rust/target/release/bioacoustic-rust --ort-lib /duong-dan/libonnxruntime.so check
```

Dùng `run --camera` để đọc camera native. Dùng `sensors --bus 1 --seconds 20` để kiểm tra ToF và IMU. `--audio-device null` chọn đầu ra ALSA giả nếu hệ thống cung cấp thiết bị đó. Dùng `--audio-device default` khi muốn nghe bằng thiết bị thật. Khi chạy `run` có âm thanh, chỉ định một `--cues-dir` mới.

## Phạm vi đã kiểm

Chạy `cargo test --manifest-path rust/Cargo.toml` để kiểm thử unit trên máy phát triển. Lệnh này không thay cho kiểm thử phát âm trên loa, camera trực tiếp hoặc Raspberry Pi thật. Giữ báo cáo kiểm định bên ngoài repository. Bản dựng ARM64 có V4L2 nằm ở `rust/bin/bioacoustic-rust-pi4-aarch64`; hiệu năng 720p30 và đầu ra ALSA trên Pi thật vẫn cần nghiệm thu.

## Pi 4 ARM64 đã dựng

Generic Rust detector profiles using `yolov8_onnx` can load a custom detect
model with an ordered JSON label array beside it as `<model-stem>.labels.json`.
Export the raw YOLO head (not end-to-end NMS output) so its class dimension
matches the sidecar. The P10 CUDA export profile remains pinned to its original
model and prompt hashes. The shipped Pi ARM64 executable must be rebuilt from
the updated Rust source before it can use this custom-label support.

Bản đi kèm trong `targets/BIO_ACOUSTIC_PI4_DEV` được dựng release cho `aarch64-unknown-linux-gnu`, bật V4L2 và biên dịch mục tiêu CPU Cortex-A72. ELF đã được kiểm tra kiến trúc và linker động. Đây là xác minh biên dịch; khởi chạy, âm thanh ALSA, camera và thông lượng trên Pi thật vẫn chưa kiểm tra.

## Hỗ trợ hành lang hai bên

Mã nguồn Rust dùng YOLOE phân đoạn trên Windows để ghép giả thuyết tường hai
bên từ các vùng ảnh. Trên Linux Pi, depth tương đối tìm mẫu hai bên gần hơn
vùng giữa; BNO055 chỉ lọc khi cấu hình xác nhận gắn cứng cùng camera và cảm
biến đã hiệu chuẩn. VL53L1X chỉ bổ sung cảnh báo phía trước khi còn dữ liệu mới
và cấu hình vị trí lắp đã được xác nhận. Cả hai nền tảng chỉ nói lối có thể
hẹp; không tính bề rộng hay xác nhận đường đi an toàn.

Mã nguồn đã được cập nhật nhưng binary ARM64 đóng gói sẵn chưa được dựng lại
trong thay đổi này. Cần dựng lại binary từ thư mục rust trước khi dùng tính
năng hành lang trong ứng dụng Rust đã đóng gói. Chưa kiểm tra biên dịch hoặc
chạy phần cứng cho các thay đổi này.

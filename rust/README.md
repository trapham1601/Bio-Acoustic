# BIO-ACOUSTIC bằng Rust

Bản phát triển dùng mã Rust, thư viện ONNX Runtime gốc và tài nguyên cục bộ của BIO-ACOUSTIC. Chọn hồ sơ Pi để chạy YOLOv8n và Depth Anything V2 Small. Độ sâu là tương đối và chưa hiệu chuẩn theo mét.

## Mở bằng một nút

Hồ sơ hiện bật `audio.speech_front_only=true` và `speech_mode=alerts_only`:
TTS chỉ đọc cảnh báo vật cản hoặc tường phía trước. Tên vật thể, mô tả,
thông báo hai bên, tình trạng thiết bị và sự kiện YAMNet không được đọc.
Âm thanh vật thể vẫn hoạt động; YAMNet vẫn có thể phân loại và ghi sự kiện.

- Windows. Mở `MO_RUST_WINDOWS.cmd` trong thư mục `rust/`. Nút gọi hồ sơ P10 CUDA, máy quay và đầu ra mặc định của Windows. Thêm `--check` khi cần xác minh tài nguyên từ dòng lệnh. Chạy `MO_RUST_WINDOWS.cmd --check-camera` để đo riêng hình máy quay qua Media Foundation, không tải mô hình hoặc mở âm thanh. Nhật ký phiên nằm ngoài mã nguồn tại `Documents/BIO-ACOUSTIC/Archive/sessions/windows-rust`.
- Raspberry Pi OS 64-bit. Thư mục `targets/BIO_ACOUSTIC_PI4_DEV` có sẵn bản ARM64, trình khởi chạy và ONNX Runtime. Chạy `bash scripts/setup_pi4.sh` bằng tài khoản trên môi trường đồ họa để cài mục khởi chạy. Sau đó mở **BIO-ACOUSTIC Rust Pi 4** trong menu ứng dụng hoặc mở tệp `rust/00_MO_BIO_ACOUSTIC_RUST_PI4.desktop`. Có thể tạo lại biểu tượng bằng `bash rust/CAI_NUT_MO_RUST_PI4.sh` sau khi chuyển thư mục.
- Tệp thực thi ARM64 đóng gói sẵn cần được dựng lại để có YAMNet và quy tắc TTS chỉ cảnh báo phía trước: từ bản sao kho mã đầy đủ, chạy `bash scripts/build_rust_pi4.sh` trong thư mục đích Pi sau khi cài Rust 1.88 trở lên. Tập lệnh sao lưu tệp hiện tại trước khi thay.
- Nhấn Ctrl+C để dừng. `bash rust/MO_RUST_PI4.sh --check` kiểm tra tệp trên AArch64. Bản thử phát âm thanh qua ALSA mặc định và dùng bộ câu Piper có sẵn. Có thể đặt `BIO_RUST_PIPER_EXE` tới chương trình Piper gốc để tạo câu ngoài bộ nhớ đệm.

## Chạy bằng dòng lệnh trên Windows

Hai nút mở Rust Windows bật sẵn cửa sổ **Xem trực tiếp camera**. Cửa sổ dùng
khung hình đã có trong luồng Rust, hiển thị tên vật thể tiếng Việt, độ tin cậy,
khoảng cách ước lượng khi có dữ liệu, cảnh báo tường và FPS đo được. Khung vật
thể được vẽ trên ảnh đã dùng để suy luận; khi dữ liệu cũ hoặc camera gián đoạn,
khung cũ được ẩn. Nhấn **Q**, **Esc** hoặc nút đóng cửa sổ để dừng toàn bộ phiên.
Khi gọi dòng lệnh trực tiếp, thêm `run --camera --preview`; bỏ `--preview`
để chạy không có cửa sổ. Cửa sổ gốc này hiện chỉ hỗ trợ Windows.

Mở PowerShell ở thư mục gốc BIO-ACOUSTIC. Bản dựng cần thư viện `onnxruntime.dll` của dự án. Nếu thư viện nằm ở đường dẫn khác, truyền `--ort-lib DUONG_DAN` cho lệnh.

```powershell
$exe = '.\rust\bin\bioacoustic-rust.exe'
& $exe check
& $exe --help
```

Sau khi sửa mã Rust hoặc sao chép bản cập nhật, chạy
`powershell -ExecutionPolicy Bypass -File .\rust\build_windows.ps1` để dựng lại
tệp thực thi khởi chạy. Tập lệnh sao lưu tệp hiện tại bên ngoài cây mã nguồn trước
khi thay thế.

Tạo bản ghi âm tủ lạnh thành WAV hai kênh với bộ lọc hướng sang trái, rồi thử tạo câu tiếng Việt bằng chương trình Piper gốc. Hai tệp đầu ra phải có tên mới.

```powershell
& $exe cue --label refrigerator --azimuth -35 --output '.\tu-lanh-trai.wav'
$piper = '.\path\to\piper.exe'
& $exe speak --engine $piper --text 'Tủ lạnh.' --output '.\tu-lanh-tts.wav'
```

Chỉ khi cần nghe qua thiết bị mặc định của Windows, thêm `--audio-device default --cues-dir .\rust-cues-moi` vào lệnh `run`. Để phân loại âm thanh môi trường, thêm `--audio-events`; có thể chọn micrô bằng `--audio-input-device INDEX`, tên thiết bị hoặc `default`. Dùng `list-audio-inputs` để xem thiết bị. Nút Rust Windows bật YAMNet mặc định; Pi bật sau khi dựng lại tệp thực thi ARM64. Mô hình chạy CPU với cửa sổ 0,96 giây, xét lại mỗi 0,48 giây; ngưỡng xác nhận, thời gian chờ và câu tiếng Việt lấy từ hồ sơ. Âm thanh micrô chỉ nằm trong RAM, không được ghi xuống đĩa. YAMNet phân loại nhóm âm thanh, không xác định hướng hoặc vị trí nguồn. Hệ điều hành phải cấp quyền sử dụng micrô. Nhật ký phiên và bản sao lưu Rust Windows được lưu tại `Documents/BIO-ACOUSTIC/Archive`, ngoài cây mã nguồn.

Thư mục âm hiệu phải chưa tồn tại. Bản thu vật thể được phát trong khoảng thời gian ngắn. TTS phát tuần tự hết từng câu; cảnh báo được xếp trước các câu đang chờ, nhưng không ngắt câu hiện tại. Sau mỗi câu có khoảng nghỉ 1,35 giây. Bộ câu tiếng Việt có sẵn dùng cùng giọng Piper của dự án. Chỉ định `--piper-exe $piper` để tạo thêm câu chưa có trong bộ nhớ đệm. Lệnh `play-wav --input TEP_WAV` phát một tệp riêng.

## Hồ sơ Windows P10 trên RTX 3060

Ba mô hình ONNX xuất từ tệp trọng số gốc nằm trong thư mục kiểm thử, kèm mã SHA-256 của mô hình và câu nhắc. Rust kiểm tra các mã này trước khi mở hồ sơ.

Hồ sơ này gọi YOLO26m, YOLO26s-depth và YOLOE-26s bằng ONNX Runtime CUDA. Rust kiểm tra mã băm của 17 câu nhắc gốc trong tệp biên nhận ONNX; gói câu nhắc hiện tại giữ nguyên 17 vector đó rồi thêm bốn lớp cho Python. ONNX Rust vẫn là mô hình tĩnh 17 lớp, nên bộ nhận diện Rust chưa nhận diện được bốn lớp thêm cho tới khi xuất lại ONNX. Phiên chạy trả khoảng cách mét ước lượng trong trường `estimated_m_unverified`. Các phép thử phát lại và báo cáo riêng được lưu ngoài kho mã.

## Dựng và chạy trên Pi

Dựng với Rust từ thư mục gốc. Raspberry Pi OS 64-bit cần thư viện ONNX Runtime AArch64 tương thích và quyền truy cập V4L2, ALSA hoặc I²C tương ứng với lệnh chạy.

```bash
cargo build --release --locked --manifest-path rust/Cargo.toml
cargo test --release --locked --manifest-path rust/Cargo.toml
./rust/target/release/bioacoustic-rust --ort-lib /duong-dan/libonnxruntime.so check
```

Dùng `run --camera` để đọc máy quay trực tiếp qua API gốc. Dùng `sensors --bus 1 --seconds 20` để kiểm tra ToF và IMU. `--audio-device null` chọn đầu ra ALSA mô phỏng nếu hệ thống cung cấp thiết bị đó. Dùng `--audio-device default` khi muốn nghe bằng thiết bị thật. Khi chạy `run` có âm thanh, chỉ định một `--cues-dir` mới.

## Phạm vi đã kiểm

Chạy `cargo test --manifest-path rust/Cargo.toml` để kiểm thử đơn vị trên máy phát triển. Lệnh này không thay cho kiểm thử phát âm trên loa, máy quay trực tiếp hoặc Raspberry Pi thật. Giữ báo cáo kiểm định bên ngoài kho mã. Bản dựng ARM64 có V4L2 nằm ở `rust/bin/bioacoustic-rust-pi4-aarch64`; hiệu năng 720p30 và đầu ra ALSA trên Pi thật vẫn cần nghiệm thu.

## Pi 4 ARM64 đã dựng

Các hồ sơ bộ nhận diện Rust thông thường dùng `yolov8_onnx` có thể nạp mô hình
phát hiện tùy chỉnh nếu đặt mảng nhãn JSON có thứ tự cạnh mô hình dưới tên
`<model-stem>.labels.json`. Hãy xuất đầu ra thô của YOLO (không dùng đầu ra NMS
đầu-cuối) để số chiều lớp khớp với tệp nhãn đi kèm. Hồ sơ xuất P10 CUDA vẫn
được ghim theo mã băm mô hình và câu nhắc gốc. Cần dựng lại chương trình Pi ARM64
được đóng gói từ mã Rust đã cập nhật trước khi dùng hỗ trợ nhãn tùy chỉnh này.

Bản đi kèm trong `targets/BIO_ACOUSTIC_PI4_DEV` được dựng ở chế độ phát hành cho `aarch64-unknown-linux-gnu`, bật V4L2 và biên dịch cho CPU Cortex-A72. ELF đã được kiểm tra kiến trúc và bộ liên kết động. Đây là xác minh biên dịch; khởi chạy, âm thanh ALSA, máy quay và thông lượng trên Pi thật vẫn chưa kiểm tra.

## Hỗ trợ hành lang hai bên

Mã nguồn Rust dùng YOLOE phân đoạn trên Windows để ghép giả thuyết tường hai
bên từ các vùng ảnh. Trên Linux Pi, độ sâu tương đối tìm mẫu hai bên có vẻ gần hơn
vùng giữa; BNO055 chỉ lọc khi cấu hình xác nhận gắn cứng cùng máy quay và cảm
biến đã hiệu chuẩn. VL53L1X chỉ bổ sung cảnh báo phía trước khi còn dữ liệu mới
và cấu hình vị trí lắp đã được xác nhận. Cả hai nền tảng chỉ nói lối có thể
hẹp; không tính bề rộng hay xác nhận đường đi an toàn.

Mã nguồn đã được cập nhật nhưng tệp thực thi ARM64 đóng gói sẵn chưa được dựng lại
trong thay đổi này. Cần dựng lại tệp thực thi từ thư mục rust trước khi dùng tính
năng hành lang trong ứng dụng Rust đã đóng gói. Chưa kiểm tra biên dịch hoặc
chạy phần cứng cho các thay đổi này.

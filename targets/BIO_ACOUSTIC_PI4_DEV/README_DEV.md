# BIO ACOUSTIC Pi 4 — bản chuyển giao phát triển

Ứng viên phát triển cho Raspberry Pi 4 RAM 4 GB và Raspberry Pi OS 64-bit. Gói gồm mã nguồn, các mô hình CPU đã chọn, giọng tiếng Việt, SOFA và bản thu vật thể có giấy phép. Phụ thuộc Linux được cài trên Pi bằng `scripts/setup_pi4.sh` và tải từ kho gói hệ điều hành.
Chữ tiếng Việt trên ảnh xem trước tự chọn DejaVu Sans; bộ cài cài phông này cùng Pillow.

## Mở bằng một nút trên Pi 4

1. Chép cả thư mục bộ cài sang Raspberry Pi OS 64-bit.
2. Mở Terminal **trên Pi**, tại thư mục đã chép, rồi chạy
   `bash 00_MO_PI4.sh`. Lệnh này dùng được trên Raspberry Pi OS có giao diện đồ họa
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

Để kiểm tra riêng phần cứng, dùng `bash scripts/pi_check.sh --probe --seconds 60`.
Để ghi nhận lượt chạy hai giờ, dùng
`.venv/bin/python tools/target_acceptance.py run --target pi4 --out "$HOME/.local/state/bioacoustic/pi4/reports/pi4_soak"`.
Báo cáo hệ thống và nhật ký cảm biến mặc định nằm trong
`~/.local/state/bioacoustic/pi4/reports`, hoặc trong `XDG_STATE_HOME` nếu đã đặt.
Đặt `BIO_ACOUSTIC_REPORT_DIR` để đổi nơi lưu báo cáo hệ thống và cảm biến.

Chế độ máy quay UVC yêu cầu 1280×720 ở 30 FPS. Tốc độ bộ nhận diện, hiệu chuẩn khoảng
cách, định vị âm thanh và hoạt động phần cứng đầy đủ cần được đo trên Pi thật.
Bộ nhận diện dùng ba luồng CPU chạy ONNX; độ sâu tương đối dùng một luồng và tắt quay chờ
khi rảnh. Bộ nhận diện COCO hiện tại có 80 lớp, gồm tủ lạnh và chai. Bản CPU này chưa
nhận diện đầy đủ quạt, kệ giày, tường hoặc góc tường. Tiêu chí nghiệm thu yêu cầu
bộ nhận diện đạt tối thiểu 30 FPS.

Gói Pi có thêm bản thu chuông cửa, ấm đun nước, máy hút bụi và máy giặt. Bộ nhận diện
COCO Pi hiện chưa nhận diện được bốn lớp đó nên cấu hình này chưa tự kích hoạt âm
của chúng. YOLOE trên Windows đã bật bốn câu nhắc tương ứng.

Vật thể được nhận diện nếu có bản thu cục bộ sẽ phát một dấu hiệu âm thanh không
gian. Âm lặp theo khoảng nghỉ riêng của lớp khi mã theo dõi còn hiệu lực; vị trí âm thanh hai kênh
bám theo mã theo dõi, âm tắt dần khi mã theo dõi hết hạn và tối đa hai nguồn phát đồng thời.
Lịch TTS hoạt động độc lập. Đây là âm gán cho lớp đã ghi sẵn, không phải bản thu
trực tiếp âm thanh do vật thể phát ra. Thông tin nguồn bản thu nằm trong
`assets/real_sounds/catalog_*.json`. Chạy lệnh sau để kiểm tra độ phủ lớp:

```bash
.venv/bin/python tools/check_object_audio_catalog.py --profile pi4
```

Chế độ đọc `objects_and_alerts` phát tên tiếng Việt ngắn sau khi lớp ổn định ít
nhất 0,18 giây qua các mẫu máy quay mới. Khoảng mất tối đa 0,35 giây vẫn giữ xác
nhận. Mỗi lần vật thể hiện diện liên tục chỉ đọc tên một lần; hai lần đọc cách
nhau tối thiểu ba giây. Lớp đủ điều kiện đọc lại sau khi vắng mặt bốn giây. Tên
đã cũ sẽ hết hạn; cảnh báo ổn định được ưu tiên; sau mỗi câu nghỉ 1,35 giây.
Dùng `bash scripts/start_pi4.sh --speech-mode alerts_only` để chỉ đọc cảnh báo.
Các câu được phát tuần tự đến hết. Cảnh báo ổn định được đưa lên trước các tên
đang chờ nhưng không ngắt câu đang phát; luồng âm thanh chung giảm âm vật thể
trong lúc đọc.

Dùng BNO055 tại địa chỉ I2C 0x28 và VL53L1X tại 0x29. Bước kiểm tra ban đầu
nhận diện các cảm biến. Sau khi bật bus I2C 1, cài trình điều khiển tùy chọn bằng
`bash scripts/setup_pi_sensors.sh`, sau đó chạy `.venv/bin/python
tools/pi_sensor_stream.py --duration 60`. Luồng đọc khoảng cách ToF thực tế theo
centimeter rồi đổi sang mét, kiểm tra tuổi mẫu và ghi hướng thô cùng trạng thái
hiệu chuẩn BNO055. Nhật ký xoay vòng ở 4 MB, giữ hai bản cũ. Cần đo trên bộ thiết
bị đã lắp để hiệu chuẩn và ghép khoảng cách/hướng. Tiến trình Pi trực tiếp hiện
đọc cảm biến bất đồng bộ. Số đo VL53L1X hướng trước đã hiệu chuẩn có thể củng cố
cảnh báo vật cản gần phía trước; BNO055 chỉ lọc giả thuyết hành lang khi máy quay
đang xoay và vị trí lắp đã hiệu chuẩn. Độ sâu tương đối có thể gợi ý hai mặt bên
nhưng không đo được khoảng hở. Giữ `sensors.mounting_calibrated=false` cho đến
khi máy quay và cảm biến được cố định đúng vị trí cuối cùng, rồi kiểm tra với mục
tiêu đã biết. Xem `docs/CORRIDOR_ASSIST.md`. Dung lượng lưu trữ cấu hình là
120000000000 byte.

Trình khởi chạy Python Pi đã nối cảm biến vào luồng trực tiếp. Mã Rust trong thư mục
phát triển cũng có nhánh này, nhưng tệp chạy ARM64 được đóng gói sẵn chưa được dựng lại;
dùng bản Python để nhận cải tiến hiện tại cho tới khi dựng lại Rust.

Tập lệnh cài đặt tạo môi trường ảo gốc trên Pi. SHA-256 của mọi tệp được chép
nằm trong `TRANSFER_MANIFEST.json`. Đây là cây chuyển giao phát triển với cổng
phát hành đang **BLOCKED**.

## Bản Rust phát triển

Để mở thẳng Rust bằng biểu tượng riêng, chạy
`bash rust/CAI_NUT_MO_RUST_PI4.sh` bằng tài khoản trên môi trường đồ họa. Nút chung
**BIO-ACOUSTIC Pi 4** vẫn cho chọn cả hai bản. Dùng
`bash 01_MO_RUST_PI4.sh --check` để kiểm tra tệp và cấu hình.
Rust ARM64 được biên dịch ở chế độ phát hành với V4L2 bật và mục tiêu CPU Cortex-A72 cho Pi 4.
Rust chạy với ONNX Runtime ARM64 và có sẵn 122 câu tiếng Việt. Bộ cài kèm Piper
gốc ARM64 để tổng hợp câu ngoài bộ đệm. Câu đã quá hạn sẽ bị bỏ qua. Tốc độ
trên Pi 4 thật, tích hợp cảm biến và 720p30 vẫn chưa nghiệm thu.

Bộ nhận diện ONNX Python trên Pi cũng nhận tệp trọng số tùy chỉnh cho tác vụ detect nếu đặt danh
sách lớp có thứ tự cạnh mô hình dưới tên `<model-stem>.labels.json`. Phải chép
mô hình và tệp nhãn cùng nhau. Mô hình Pi hiện tại vẫn là mặc định cho đến khi
mô hình mới được đánh giá trên Pi thật. Xem `docs/OBJECT_MODEL_TRAINING.md` để
biết quy trình mở rộng lớp.

Mã Python và Rust có tùy chọn nhận diện sự kiện âm thanh YAMNet từ micrô:
bước chân, còi xe, tiếng giống động cơ, chuông cửa, chó sủa, quạt, còi báo động
và chuông báo. Python mặc định tắt. Liệt kê đầu vào Python bằng
`bash scripts/start_pi4.sh --list-audio-input-devices`; bật bằng
`bash scripts/start_pi4.sh --audio-events --audio-input-device INDEX`.
Tệp chạy Rust ARM64 đang đóng gói cũ hơn phần hỗ trợ micrô nên trình khởi chạy cảnh
báo rồi chạy các chức năng Rust khác. Dựng lại từ bản sao kho mã đầy đủ bằng
`bash scripts/build_rust_pi4.sh`; sau đó trình khởi chạy mới bật phân loại micrô.
Chọn đầu vào bằng cách đặt `BIO_RUST_MIC_DEVICE` thành chỉ số hoặc tên chính xác.
Mã nguồn/bản dựng Rust cần Rust 1.88+, `pkg-config` và header phát triển ALSA.
Tập lệnh sao lưu tệp chạy ARM64 trước khi thay. Sau khi dựng lại, liệt kê đầu vào
micrô bằng lệnh:

```bash
./rust/bin/bioacoustic-rust-pi4-aarch64 --project-root . --config \
  configs/raspberry_pi_4.json list-audio-inputs
```

Bộ đệm micrô chỉ ở RAM, không được lưu. Sự kiện được đọc thành nhóm âm
không định hướng qua hàng đợi TTS. Tải suy luận trên Pi, đầu ra âm thanh và độ
ổn định chạy dài vẫn chưa được đo trên phần cứng Pi thật.

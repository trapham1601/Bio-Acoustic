# BIO ACOUSTIC Windows — cấu hình phát triển

Mục tiêu này chạy cục bộ trên Windows 64-bit với Python 3.11. RTX 3060 đã được
dùng để kiểm tra hồ sơ CUDA ban đầu. `START_WINDOWS.cmd` chọn CUDA nếu phép tính
PyTorch thật chạy được ở GPU; nếu không, nó chọn chế độ CPU thử nghiệm. Lần cài
đầu kiểm tra NVIDIA bằng `nvidia-smi`, cài wheel PyTorch CUDA 12.6 hoặc CPU phù
hợp, nâng cấp pip và lấy gói dùng chung từ PyPI. Môi trường CUDA đã cài đầy đủ
có thể chạy suy luận CPU mà không tải thêm wheel torch.

Dùng `START_WINDOWS.cmd --device cpu` để thử rõ chế độ CPU hoặc
`START_WINDOWS.cmd --device cuda` để bắt buộc có CUDA hoạt động. Muốn chọn wheel
CPU khi cài mới kể cả trên máy NVIDIA, chạy `set BIO_ACOUSTIC_INSTALL_DEVICE=cpu`
rồi `SETUP_WINDOWS.cmd` trong CMD. Cả ba tệp trọng số, câu nhắc đã lưu trong bộ đệm, giọng
tiếng Việt, SOFA và bản thu âm thanh đều được giữ. Chế độ CPU tắt luồng CUDA,
xếp tuần tự suy luận bằng cổng FIFO, giới hạn số luồng torch và giới hạn kích
thước/tốc độ theo RAM vật lý cùng dung lượng bộ nhớ cam kết của Windows. Các mức
có sẵn: `ultralite`, `lite`, `balanced`, `performance`. Có thể ghi đè bằng
`--device cpu --cpu-profile ultralite`. Đây là ước lượng chưa kiểm chứng, không
phải cam kết đủ RAM. Cả ba mô hình vẫn nằm trong bộ nhớ; chạy tuần tự giảm vùng
cấp phát chồng lấn nhưng không giảm trọng số mô hình. Hệ thống báo khi dung
lượng lần ghi nhận thay đổi thấp và dừng an toàn khi OOM nghiêm trọng. Máy quay tự động ở chế độ
CPU bắt đầu với DirectShow 640×480 YUY2 rồi thử độ phân giải khác khi cần. Tham
số máy quay tường minh được ưu tiên. Cấu hình phép đo hiệu năng nghiêm ngặt, logic nguy
hiểm và giới hạn độ mới vẫn giữ nguyên. Suy luận chậm có thể làm âm báo cũ hoặc
không khả dụng. Chế độ CPU **chưa được xác nhận dùng cho định hướng di chuyển**.
Không dùng nguyên mẫu này thay cho gậy hoặc thiết bị hỗ trợ di chuyển đã được
kiểm định. Gọi trực tiếp `bioacoustic.live` mà không có `--device` vẫn giữ hợp
đồng cấu hình nghiêm ngặt cho các lượt nghiệm thu hiện có. Hệ thống không tự
chuyển thiết bị sau khi mô hình khởi chạy; chưa hỗ trợ tăng tốc GPU AMD/Intel.

Chạy `.venv\Scripts\python.exe -m unittest discover -s tests -p test_hardware.py`
để kiểm tra logic chọn thiết bị mà không cần GPU thật. Vẫn cần thử mô hình, máy quay,
âm thanh và độ trễ thực tế trên Windows.

Dùng `START_WINDOWS.cmd --list-audio-devices` để xem thiết bị đầu ra và
`START_WINDOWS.cmd --audio-device INDEX` để chọn tai nghe hai kênh. Hồ sơ mặc định
tìm CX31993, ưu tiên WASAPI rồi dùng đầu ra mặc định của Windows nếu không thấy.
Hồ sơ máy quay Camo mặc định yêu cầu 1280×720 ở 30 FPS, cơ chế kết nối MSMF và định dạng
MJPG. Tốc độ máy quay và bộ nhận diện được đo riêng.

Để chọn máy quay đang kết nối trước khi chạy, nhấp đúp
`START_WINDOWS_CHOOSE_CAMERA.cmd` (hoặc chạy `START_WINDOWS.cmd --select-camera`).
Phép dò kiểm tra ID máy quay từ 0 đến 9 bằng MSMF/DirectShow, rồi hiện cơ chế kết nối,
kích thước khung hình thực tế và dấu hiệu ảnh tối nếu có. Sau đó chọn máy quay và
khởi chạy ứng dụng đúng ID/cơ chế kết nối đó; trong lượt chạy ấy không tự chuyển sang
máy quay khác. Dùng `START_WINDOWS.cmd --list-cameras` để xem máy quay mà chưa mở
bộ nhận diện. Với bản Rust Windows dùng API gốc, nhấp đúp
`rust\MO_RUST_WINDOWS_CHOOSE_CAMERA.cmd` (hoặc chạy
`rust\MO_RUST_WINDOWS.cmd --select-camera`); trình chọn tương tự nhưng chỉ dùng
cơ chế kết nối MSMF mà bản Rust hỗ trợ, rồi chuyển ID đã chọn cho Rust. Máy quay được
chọn phải xuất khung 1280×720 khi bật kiểm tra kích thước nghiêm ngặt. Phép dò
chỉ đọc một khung hình và FPS trình điều khiển báo cáo; chưa chứng minh duy trì 30 FPS.
Dùng thống kê phiên trực tiếp để đo tốc độ khung máy quay và bộ nhận diện thực nhận.

Chữ tiếng Việt trên ảnh xem trước dùng Pillow và tự chọn Segoe UI hoặc Arial của
Windows. Có thể đặt `BIOACOUSTIC_FONT` trỏ tới tệp `.ttf` khác nếu cần đổi phông.

Âm vật thể dùng bản thu bước chân, động cơ, còi, gió quạt, tiếng gõ gỗ, tiếng
máy nén tủ lạnh và tiếng nước chuyển động trong chai nhựa. `audio.volume` là âm
lượng tổng; `audio.recording_gain` điều chỉnh âm lượng bản thu vật thể. Tối đa
ba âm vật thể phát cùng lúc. Nhãn YOLOE như quạt và kệ giày có thể kích hoạt âm
ngay ở kết quả ngữ nghĩa đầu tiên đủ điều kiện. Nhãn YOLOE mới cho chuông cửa,
ấm đun nước, máy hút bụi và máy giặt dùng trích đoạn thu hiện trường CC0 ngắn
cùng tên tiếng Việt.

Vật thể được nhận diện nếu có bản thu cục bộ sẽ phát dấu hiệu âm thanh không
gian. Âm lặp theo khoảng nghỉ riêng của lớp khi mã theo dõi còn hiệu lực; vị trí âm thanh hai kênh
bám theo mã theo dõi, âm tắt dần khi mã theo dõi hết hạn và tối đa ba nguồn phát đồng thời.
Lịch TTS hoạt động độc lập. Đây là âm gán cho lớp đã ghi sẵn, không phải bản thu
micrô trực tiếp của vật thể. Thông tin nguồn bản thu ở
`assets/real_sounds/CATALOG_CREDITS.md`. Kiểm tra độ phủ lớp bằng lệnh:

```powershell
.venv\Scripts\python.exe tools\check_object_audio_catalog.py --profile windows
```

Chế độ đọc `objects_and_alerts` phát tên tiếng Việt ngắn sau khi lớp ổn định ít
nhất 0,18 giây qua mẫu máy quay mới. Khoảng mất tối đa 0,35 giây vẫn giữ xác nhận.
Mỗi lần vật thể hiện diện liên tục chỉ đọc tên một lần, cách nhau ít nhất ba
giây. Lớp đủ điều kiện đọc lại sau khi vắng mặt bốn giây. Tên cũ sẽ hết hạn,
cảnh báo ổn định được ưu tiên và sau mỗi câu nghỉ 1,35 giây.
`START_WINDOWS.cmd --speech-mode alerts_only` chỉ đọc cảnh báo. Các câu được phát
tuần tự đến hết. Cảnh báo ổn định được đưa lên trước tên đang chờ nhưng không
ngắt câu đang đọc; luồng âm thanh chung giảm âm vật thể trong lúc TTS phát.

Chạy lệnh sau để ghi nhận hai giờ vận hành theo tiêu chí kỹ thuật:

```powershell
.venv\Scripts\python.exe tools\target_acceptance.py run --target windows --out reports\windows_soak
```

Tốc độ bộ nhận diện dưới 30 FPS sẽ trượt phép kiểm tra nghiệm thu tương ứng. Đây là
mục tiêu phát triển, điều kiện phát hành đang bị chặn (**BLOCKED**) cho tới khi đo đủ thông lượng
duy trì, độ chính xác yêu cầu, khoảng cách và định vị.

Quy trình huấn luyện vật thể đời thường được mô tả tại
`docs/CUSTOM_OBJECT_TRAINING.md`. Công cụ tinh chỉnh ghi trọng số mới, ONNX, danh
sách nhãn có thứ tự và kiểm toán dữ liệu bên ngoài cây mã nguồn; nó không thay
tệp trọng số mặc định. Môi trường chạy cần cấu hình riêng cho tới khi mô hình mở
rộng vượt qua đánh giá độ chính xác trên dữ liệu giữ lại và phép đo thiết bị.

Phân loại sự kiện âm thanh micrô tùy chọn được mô tả ở
`docs/AUDIO_EVENT_DETECTION.md`. Tính năng mặc định tắt; dùng
`START_WINDOWS.cmd --list-audio-input-devices`, sau đó bật bằng
`START_WINDOWS.cmd --audio-events --audio-input-device INDEX`. Sự kiện nhận diện
được đưa vào hàng đợi TTS tiếng Việt tuần tự hiện có. Mô hình phân loại nhóm âm
thanh nhưng không xác định được nguồn thật hoặc hướng phát ra.

Hỗ trợ hành lang hai tường chỉ dùng phân đoạn từ máy quay Windows: khi hai mặt
tường cùng hiện ổn định, hệ thống nói lối có thể hẹp và chưa đo được bề rộng,
không dùng cảm biến ngoài. Dấu hiệu trái/phải do độ sâu đơn mắt được hạ mức khi
đã ghép được hai tường; cảnh báo vật cản phía trước vẫn giữ. Xem
`docs/CORRIDOR_ASSIST.md` để biết giới hạn và điều kiện sử dụng.

# Nhận diện sự kiện âm thanh bằng micrô tùy chọn

Bản Python Windows và Python Pi 4 có YAMNet với 521 nhãn sự kiện AudioSet. Bộ
giám sát tùy chọn nhận diện một nhóm ban đầu gồm tiếng bước chân, còi xe, âm
giống động cơ, chuông cửa, chó sủa, quạt cơ, còi báo động và chuông báo. Mô hình
dùng cửa sổ âm thanh 0,96 giây và đánh giá khoảng hai lần mỗi giây, nên không
thể báo sự kiện trước khi thu đủ âm thanh. Cổng xác nhận, khoảng nghỉ ít nhất
8 giây giữa các lần đọc sự kiện, thời gian chờ riêng cho từng sự kiện và hàng
đợi TTS dùng chung giúp hạn chế đọc lặp. Sự kiện đã xếp hàng chờ câu đang phát
kết thúc rồi mới được đọc.

Tính năng **mặc định tắt**. Trên Windows, chạy
`START_WINDOWS.cmd --list-audio-input-devices`, rồi bật bằng
`START_WINDOWS.cmd --audio-events --audio-input-device INDEX`. Trên Pi Python,
chạy `bash scripts/start_pi4.sh --list-audio-input-devices`, rồi bật bằng
`bash scripts/start_pi4.sh --audio-events --audio-input-device INDEX`. Có thể
đặt `audio_events.enabled` và `audio_events.device` trong hồ sơ JSON của nền tảng.
`sample_rate` bằng `0` sẽ dùng tần số mặc định của thiết bị và đổi mẫu cục bộ
thành 16 kHz.

Bộ giám sát chỉ giữ một bộ đệm cuộn ngắn trong RAM, không lưu hoặc tải âm thanh
micrô lên mạng. Nó báo nhóm sự kiện, không xác định nguồn vật lý, danh tính
vật thể hay hướng phát. Ví dụ, âm giống còi báo động không chứng minh xe cứu
thương đang hiện trong ảnh hoặc cho biết xe ở bên nào. Một micrô đơn lẻ
không thể định vị nguồn âm một cách tin cậy. Ngưỡng sự kiện trong hồ sơ là giá
trị kỹ thuật ban đầu, chưa hiệu chuẩn; cần đo tỷ lệ báo nhầm và bỏ sót trong
phòng và đường phố dự kiến sử dụng. Kết quả chỉ có tính tham khảo, không thay
thế hệ thống báo khói, cháy hoặc xe cộ đã được chứng nhận.

Mô hình âm thanh chạy trên ONNX Runtime CPU và dùng chung tài nguyên CPU với
máy quay/độ sâu. Ảnh hưởng tới FPS, nhiệt độ và độ ổn định chạy dài trên Pi 4 chưa
được đo trên bo thật. Hãy giữ tính năng tắt trên Pi cho tới khi ghi nhận các số
đo đó. Ứng dụng Rust chưa có phân loại sự kiện micrô; hiện chỉ áp dụng cho
các bản Python.

Kho mô hình và bản đồ lớp nằm trong `assets/audio_events/`; ghi nhận nguồn và
giấy phép ở `assets/audio_events/SOURCE_AND_LICENSES.md` và
`LICENSE_APACHE_2.0.txt`. Mô hình ONNX dùng trọng số ngoài trong tệp
`yamnet.data` đặt bên cạnh; phải giữ hai tệp cùng thư mục.

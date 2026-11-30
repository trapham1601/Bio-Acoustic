# Mở rộng nhận diện vật thể trên Pi 4

Bộ nhận diện Python của Pi hiện dùng mô hình ONNX COCO 80 lớp sẵn có. Bản chuyển giao
này không có tệp trọng số mới được huấn luyện. Danh sách lớp ứng viên và quy trình
tinh chỉnh an toàn được duy trì trong mục tiêu Windows, nơi RTX 3060 có thể huấn
luyện mô hình chỉ nhận diện vật thể mà không đụng tới tệp trọng số đang cài.

Không gian làm việc chuẩn bị trên máy tính phát triển có 80 lớp ban đầu và 19 lớp
vật thể đời thường ứng viên. Hiện chưa có ảnh được gán nhãn nên chưa huấn luyện.
Hãy gán nhãn cho cả tập huấn luyện và kiểm định, đồng thời thêm ví dụ phát lại
cho các lớp gốc, trước khi tinh chỉnh. Công cụ huấn luyện yêu cầu mỗi lớp có tối
thiểu 20 ảnh huấn luyện khác nhau và 30 hộp, cùng 5 ảnh kiểm định khác nhau và
10 hộp. Công cụ cũng từ chối ảnh trùng khớp tuyệt đối giữa hai tập. Đây là mức
dữ liệu tối thiểu, không phải cam kết về độ chính xác.

Hướng dẫn đầy đủ nằm tại
`targets/BIO_ACOUSTIC_WINDOWS_DEV/docs/CUSTOM_OBJECT_TRAINING.md`. Trên máy
Windows phát triển, từ thư mục mã nguồn Windows đó, chỉ tinh chỉnh sau khi dữ liệu đạt
độ phủ yêu cầu:

```powershell
.venv\Scripts\python.exe tools\train_custom_detector.py `
  --base C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt `
  --data C:\Users\Administrator\Documents\BIO-ACOUSTIC-DATA\daily_objects_v1\data.yaml `
  --project C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING `
  --name daily_objects_v1 `
  --device 0
```

Kết quả huấn luyện được ghi ngoài cây ứng dụng. Chưa chuyển Pi sang dùng mô hình
mới cho tới khi đánh giá độ chính xác trên dữ liệu giữ lại và hoàn tất kiểm tra
hiệu năng trên bo thật.

Để triển khai cho Pi Python, chép `best.onnx` đã xuất cùng tệp
`best.labels.json` đặt cạnh nó vào thư mục mô hình mới trong thư mục Pi này. Tạo bản
sao riêng của `configs/raspberry_pi_4.json`, đổi `detector.model` sang tệp ONNX
mới và chạy rõ cấu hình đó. Bộ nhận diện ONNX đọc danh sách lớp có thứ tự từ tệp
đi kèm. Giữ mô hình và cấu hình hiện tại để có thể quay lui cho tới khi đo được
độ chính xác, báo nhầm, FPS, RAM, nhiệt độ và độ ổn định dài hạn trên Pi 4 thật.

Mô hình xuất ra không tự thêm âm vật thể. Chỉ ánh xạ nhãn đã được chấp nhận tới
âm có sẵn trong `assets/real_sounds/` khi có bản thu phù hợp và được cấp phép;
phân biệt rõ âm gán sẵn với âm thanh micrô nhận được. Tính năng phân loại
micrô tùy chọn được mô tả trong `AUDIO_EVENT_DETECTION.md`; Rust hiện chưa
có tính năng đó.

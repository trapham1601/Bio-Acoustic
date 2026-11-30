# Mở rộng nhận diện vật thể đời thường

Bộ nhận diện COCO đang cài đã có các lớp phổ biến như người, phương tiện, chai, cốc,
ghế, tủ lạnh và thiết bị gia dụng. Mô hình YOLOE Windows tùy chọn có danh sách
câu nhắc giới hạn riêng. Đây là hai năng lực mô hình khác nhau: thêm tệp âm vào
danh mục không làm bộ nhận diện có thêm lớp.

Các lớp ứng viên được liệt kê trong
`configs/daily_object_training_candidates.json`. Ưu tiên đầu là phương tiện hỗ
trợ di chuyển và chướng ngại: xe lăn, gậy đi bộ, xe đẩy trẻ em, xe đẩy hàng, cọc
tiêu giao thông, bình chữa cháy, thùng rác, tay vịn, lề đường và cửa kính. Sau đó
mới mở rộng vật dụng trong nhà. Chỉ thêm lớp khi đã xác định tên, ví dụ và cách
âm thanh dự kiến hoạt động.

## Dữ liệu huấn luyện

Trong bản sao kho mã này chưa có tập dữ liệu được gán nhãn cho các lớp mới nên chưa
huấn luyện tệp trọng số mới. Không gian rỗng 99 lớp đã được chuẩn bị tại
`C:\Users\Administrator\Documents\BIO-ACOUSTIC-DATA\daily_objects_v1` (80 lớp
COCO ban đầu và 19 lớp ứng viên). Thư mục chưa có ảnh hay nhãn. Tệp trọng số detect
YOLO26n ban đầu được lưu riêng tại
`C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt`;
SHA-256 là `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`.
Cả hai đường dẫn đều nằm ngoài cây mã nguồn ứng dụng. Công cụ chuẩn bị từ chối
ghi đè không gian làm việc đã có dữ liệu; muốn tạo mẫu khác, chọn đường dẫn mới:

```powershell
python tools\prepare_daily_object_dataset.py `
  --base C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt `
  --output C:\Users\Administrator\Documents\BIO-ACOUSTIC-DATA\daily_objects_v2
```

Mỗi không gian mới có các lớp của mô hình ban đầu rồi đến các lớp bổ sung theo
thứ tự ưu tiên, cùng thư mục huấn luyện/kiểm định rỗng. Công cụ không tải hay
chép ảnh. Hãy thu thập và gán nhãn ảnh ở nhiều phòng, vỉa hè, khoảng cách, góc
nhìn, điều kiện sáng và mức che khuất khác nhau. Thêm mẫu khó phủ định và cảnh
có nhiều vật thể. Nếu dùng ảnh công khai, lưu nguồn và giấy phép cùng tập dữ
liệu. Open Images Dataset có nhãn hộp bao quanh cho 600 lớp; chỉ tải các lớp cần thiết
và kiểm tra giấy phép của từng ảnh thực tế, không tải toàn bộ bộ dữ liệu:
[Open Images Dataset](https://storage.googleapis.com/openimages/web/index.html).

Dùng cấu trúc YOLO cho tác vụ phát hiện (`detect`) gồm `images/train`, `images/val`, `labels/train` và
`labels/val`. Mỗi ảnh phải có tệp nhãn văn bản cùng tên; ảnh nền có chủ đích dùng
tệp rỗng. Mỗi dòng có dữ liệu phải theo dạng `class_id center_x center_y width
height`, với tọa độ đã chuẩn hóa. Giữ nguyên `class_names.json`; YAML dữ liệu xác
định ID lớp liên tục và phần chia kiểm định. Mặc định, công cụ yêu cầu tối thiểu
20 ảnh huấn luyện khác nhau và 30 hộp có nhãn, cùng 5 ảnh kiểm định khác nhau và
10 hộp cho mỗi lớp. Công cụ từ chối ảnh trùng khớp tuyệt đối giữa hai tập. Hãy
xem đây là ngưỡng dữ liệu thấp, không phải bằng chứng độ chính xác; cần nhiều
cảnh đa dạng hơn và đánh giá ở địa điểm khác.

Để giữ hành vi hiện tại trong một mô hình thống nhất, phải gồm dữ liệu gán nhãn
cho **tất cả các lớp trong tệp trọng số ban đầu** cùng lớp mới. YAML chỉ liệt kê
lớp bổ sung sẽ tạo mô hình không còn dự đoán các lớp cũ. Tập lệnh huấn luyện chặn
cấu hình đó trừ khi dùng rõ `--allow-reduced-classes` cho mục đích nghiên cứu.

## Tinh chỉnh trên GPU Windows

Dùng tệp trọng số cho tác vụ phát hiện (`detect`) đã huấn luyện trước, chẳng hạn `yolo26n.pt`; tệp
`yolo26m-seg.pt` hiện có là mô hình phân đoạn và bị công cụ phát hiện từ chối có
chủ đích. Giữ nguyên tệp trọng số gốc. Từ thư mục bản Windows, sau khi đã có
tệp trọng số và dữ liệu gán nhãn:

```powershell
python tools\train_custom_detector.py `
  --base C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt `
  --data C:\path\to\bioacoustic-dataset\data.yaml `
  --project C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING `
  --name daily_objects_v1 `
  --device 0
```

Tệp sinh ra nằm ngoài cây mã nguồn. Mỗi lượt tạo `best.pt` mới, `best.onnx` cho
ONNX Runtime CPU, tệp nhãn có thứ tự `best.labels.json`, báo cáo kiểm toán tập
dữ liệu và tệp kê khai có mã băm nguồn. Kết quả được đánh dấu
`TRAINED_NOT_ACCEPTANCE_TESTED`; chưa được cài vào hồ sơ mặc định.

Muốn thử kết quả, tạo bản sao riêng cho từng hồ sơ. Trỏ `detector.model` của
Python Windows tới `best.pt`; trỏ Python Pi và hồ sơ Rust ONNX thông thường tới
`best.onnx`, đồng thời đặt `best.labels.json` cạnh mô hình. Không đổi hồ sơ xuất
Rust P10 CUDA đang được ghim sang mô hình này. Tệp thực thi Rust Pi hiện đóng gói cũng
cần được dựng lại trước khi đọc được nhãn tùy chỉnh.

Với bộ nhận diện Python Pi hoặc bộ nhận diện Rust ONNX thông thường, đặt `detector.model`
tới tệp ONNX đã xuất và chép đúng `*.labels.json` cạnh mô hình. Khi đó chương trình
dùng thứ tự lớp trong tệp đi kèm thay vì mặc định 80 lớp COCO. Giữ mô hình/cấu
hình hiện tại để quay lui cho tới khi đo độ chính xác, báo nhầm, FPS, RAM, nhiệt
độ và hoạt động dài hạn trên phần cứng dự kiến.

## Điều kiện trước khi bật

Đánh giá từng lớp mới và các lớp gốc được giữ lại trên tập dữ liệu riêng từ cảnh
khác. Ghi độ chính xác/độ bao phủ từng lớp, các cặp nhầm lẫn, vật thể nhỏ/mảnh bị bỏ
sót và số báo nhầm mỗi phút. Sau đó đo tải máy quay 720p và bộ nhận diện trên Windows
cũng như Pi 4 thật. Pi chưa được xác minh cho tới khi chạy cùng mô hình trên bo mạch
thật và máy quay. Không mô tả bộ nhận diện hoặc giả thuyết về tường như xác nhận lối
đi an toàn.

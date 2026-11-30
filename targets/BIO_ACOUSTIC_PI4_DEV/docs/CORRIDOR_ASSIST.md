# Hỗ trợ lối hẹp trên Raspberry Pi 4

Pi dùng độ sâu đơn mắt hiện có để tìm dấu hiệu hai vùng hai bên có vẻ gần hơn
vùng giữa qua ít nhất hai dải ảnh. Nếu BNO055 được gắn cứng cùng máy quay và
`mounting_calibrated` đã được xác nhận, tốc độ quay lớn sẽ tạm dừng xác nhận dấu
hiệu để tránh báo khi đang xoay máy quay. Hệ thống thông báo có dấu hiệu hai bên
gần và lối có thể hẹp; không đo ra bề rộng. Màn hình hiện “Hai mặt bên - chưa
biết bề rộng”.

VL53L1X hiện là một điểm đo phía trước, không thấy hai mép lối. Nó chỉ bổ sung
cảnh báo phía trước khi dữ liệu còn mới, hướng lắp đã được hiệu chuẩn và
`sensors.mounting_calibrated` được đặt true; ngưỡng mặc định cấu hình là 0,9 m.
Khi chưa hiệu chuẩn (mặc định), giá trị chỉ xuất hiện trong chẩn đoán, không
được dùng để đưa ra hướng đi. BNO055 cũng chỉ tham gia lọc chuyển động khi đã
xác nhận gắn cùng hướng máy quay và cảm biến báo đã hiệu chuẩn.

Luồng I2C chạy trong luồng riêng, không giữ máy quay chờ cảm biến khởi động.
Trạng thái và tuổi mẫu được ghi trong `PERFORMANCE_MONITOR` dưới
`corridor_sensors`; lỗi trình điều khiển hoặc thiếu cảm biến được báo “không khả dụng” / “một phần”,
không làm ứng dụng giả vờ cảm biến hoạt động.

Độ sâu tương đối chưa hiệu chuẩn nên dấu hiệu bên trái/phải là giả thuyết thị
giác. Không xác nhận lối giữa thông thoáng và không dùng để tránh va chạm.
Một VL53L1X đơn không thể đo khoảng hở hai bên; muốn có số đo khoảng cách bên
trái/phải cần lắp thêm cảm biến hướng ngang, định danh địa chỉ/I2C phù hợp và
hiệu chuẩn trên bộ máy thực.

Gói hiện cấu hình ở `configs/raspberry_pi_4.json`. Pi 4, máy quay, I2C và cảm biến
chưa được kiểm tra vật lý trong thay đổi này; release gate tiếp tục bị chặn cho
tới khi đo và nghiệm thu trên phần cứng thật.

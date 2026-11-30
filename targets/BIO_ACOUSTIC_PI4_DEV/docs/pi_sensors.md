# Đọc VL53L1X và BNO055 trên Raspberry Pi 4

Tiện ích pi_sensor_stream đọc hai cảm biến thật trên I2C bus 1 và ghi trạng thái từng mẫu. Nó trả khoảng cách của vùng nhìn VL53L1X, hướng thô do BNO055 tính và trạng thái hiệu chuẩn. Phép đo vị trí gắn cảm biến với máy quay vẫn chưa được thực hiện trên bộ mạch này.

Trên Raspberry Pi OS 64-bit, bật I2C trong raspi-config rồi kiểm tra thiết bị /dev/i2c-1. BNO055 dùng địa chỉ 0x28 và VL53L1X dùng 0x29. GPIO2 là SDA trên chân vật lý 3, GPIO3 là SCL trên chân vật lý 5, GND có ở chân 6 và nguồn 3V3 ở chân 1. Đối chiếu chân VIN/GND/SDA/SCL trên đúng breakout VL53L1X và SEN0374 trước khi cấp nguồn. [GPIO Raspberry Pi](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html) · [DFRobot SEN0374](https://wiki.dfrobot.com/sen0374/docs/21868)

Cài phần tùy chọn bằng bash scripts/setup_pi_sensors.sh sau khi đã chạy scripts/setup_pi4.sh. Script này cài ba gói Adafruit theo phiên bản đã khai báo trong requirements-pi-sensors.txt. Chạy .venv/bin/python tools/pi_sensor_stream.py --duration 60 để đọc trong 60 giây. Có thể đặt --out các báo cáo/peripherals.jsonl và điều chỉnh --hz từ 1 đến 25.

VL53L1X dùng chế độ đo xa với timing budget 100 ms. Tiện ích chỉ lấy số đo mới khi data_ready bật, đổi centimeter sang mét rồi xóa ngắt dữ liệu. Mẫu cũ hết hạn sau 0,5 giây mặc định. Các trường fresh, age_s và state giúp phân biệt mẫu mới, mẫu bộ nhớ đệm và dữ liệu mất. [API VL53L1X](https://docs.circuitpython.org/projects/vl53l1x/en/latest/api.html)

BNO055 trả `euler_degrees_driver_order`, `quaternion_driver_order` và `calibration_sys_gyro_accel_mag` theo thứ tự nguyên bản của trình điều khiển. Trường `calibrated` phản ánh trạng thái hiệu chuẩn bên trong cảm biến. Cảm biến cần hiệu chuẩn ngoài hiện trường và đo vị trí trục so với máy quay trước khi dùng để đổi hướng âm thanh. Tài liệu Adafruit yêu cầu cập nhật phần sụn Pi và cấu hình chế độ kéo dài xung nhịp I2C phù hợp cho BNO055. [API BNO055](https://docs.circuitpython.org/projects/bno055/en/latest/api.html) · [BNO055 trên Raspberry Pi](https://learn.adafruit.com/adafruit-bno055-absolute-orientation-sensor/python-circuitpython) · [Kéo dài xung nhịp I2C](https://learn.adafruit.com/circuitpython-on-raspberrypi-linux/i2c-clock-stretching)

Nếu chỉ một cảm biến mở được, tiện ích vẫn ghi mẫu của cảm biến đó và báo `MISSING` hoặc `ERROR` cho thiết bị còn lại. Mã thoát 2 cho biết có dữ liệu không sẵn sàng hoặc lỗi. Khi dừng, tiện ích dừng phép đo khoảng cách và giải phóng bus. Tệp nhật ký xoay vòng sau 4.000.000 byte, giữ tối đa hai bản cũ.

Đã kiểm thử phần đổi đơn vị, dữ liệu cũ, mất một cảm biến và hướng chưa hiệu chuẩn bằng thiết bị giả. Chưa kiểm tra trên bộ Pi, VL53L1X hoặc SEN0374 thật. Khoảng cách đơn điểm của VL53L1X chưa được gán cho từng vật thể nhận diện.

# Hỗ trợ lối hẹp bằng máy quay Windows

Windows dùng riêng ảnh máy quay. YOLOE phân đoạn các vùng mang nhãn tường/góc
tường; bộ xử lý so sánh mép trong của hai vùng ở nhiều hàng ảnh và tìm mẫu
hai phía cùng xuất hiện, khoảng giữa mở rộng về phía đáy ảnh. Khi mẫu tồn tại
ổn định, hệ thống phát một câu ngắn: hai bên có vẻ là tường, lối có thể hẹp;
chưa đo được bề rộng, hãy đi chậm và kiểm tra bằng gậy. Câu được lặp tối đa
mỗi 60 giây khi dấu hiệu còn tồn tại.

Ứng dụng vẫn giữ cảnh báo vật cản phía trước. Khi đã ghép được hai tường, các
giả thuyết chỉ báo trái/phải từ độ sâu đơn mắt sẽ không được nâng thành cảnh báo
tường riêng lẻ; chúng cũng không bị biến thành kết luận lối đi thông thoáng.
Màn hình hiện nhãn “Hai tường song song - chưa biết bề rộng”.

Đây là suy luận phối cảnh trong ảnh, không dùng cảm biến bổ sung. Nó không đo
được chiều rộng thực, không chứng minh sàn ở giữa không có vật cản và có thể
bỏ lỡ tường kính, bề mặt không có nhãn, vùng bị che hoặc tường ngoài khung hình.
Không dùng kết quả này làm xác nhận tránh va chạm. Cấu hình hiện bật ở
configs/windows_p10_balanced.json, mục corridor_assist.

Chưa có phép thử hiện trường hay độ chính xác được xác nhận trong thay đổi này;
gates nghiệm thu vẫn phải giữ trạng thái chưa đạt/chưa kiểm tra.

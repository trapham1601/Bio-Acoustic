# Bản sao đầy đủ BIO-ACOUSTIC — 13/12/2026

Bản sao phục vụ lưu trữ và khôi phục toàn bộ dữ liệu dự án trên máy Windows.
Đây không phải bản phát hành phần mềm đã nghiệm thu.

## Phạm vi

Nguồn: `Documents/BIO-ACOUSTIC`. Kiểm kê ban đầu có **155.892 tệp**, **59.602.966.843 byte**
và 26 liên kết tượng trưng. Bao gồm cả tệp ẩn, môi trường Python, tệp thực thi,
mô hình, dữ liệu, ảnh/video/âm thanh, máy ảo, lịch sử Git, báo cáo và bản sao cũ.

| Nhóm gốc | Số tệp | Dung lượng gốc (byte) |
|---|---:|---:|
| Archive | 85.459 | 26.579.501.898 |
| Backups | 31 | 71.543.003 |
| Data | 4.060 | 22.025.729.106 |
| Projects | 37.242 | 7.108.468.643 |
| Reports | 174 | 36.547.732 |
| Toolchains | 28.895 | 3.720.181.411 |
| Training | 31 | 60.995.050 |

- [Báo cáo dạng tệp để đọc trực tiếp](../BAO_CAO/).
- [Các gói dữ liệu đầy đủ trên GitHub Releases](https://github.com/trapham1601/Bio-Acoustic/releases/tag/backup-complete-2026-12-13).
- [Biên nhận và SHA-256 của từng gói](backup-manifest.json).

**Chỉ xem bản sao là hoàn tất khi `backup-manifest.json` ghi `status: VERIFIED`.**
Trong lúc tải, số phần và trạng thái có thể còn chưa đầy đủ.

## Khôi phục đầy đủ

Cần Python 3.10 trở lên, 7-Zip và tối thiểu khoảng 100 GB trống cho dữ liệu gốc
cùng các gói tải. Có thể tải hai tệp nhỏ `khoi_phuc.py` và `backup-manifest.json`
từ trang Releases, đặt cạnh nhau trong một thư mục rồi chạy:

```powershell
python khoi_phuc.py --destination "C:\BIO-ACOUSTIC-PHUC-HOI"
```

Nếu đã có Git và muốn clone mã nguồn, có thể bỏ qua tải LFS ở bước clone vì
công cụ khôi phục sẽ tải các gói đầy đủ từ Releases:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/trapham1601/Bio-Acoustic.git Bio-Acoustic-restore
Remove-Item Env:\GIT_LFS_SKIP_SMUDGE
cd Bio-Acoustic-restore
python LUU_TRU_TOAN_BO/khoi_phuc.py --destination "C:\BIO-ACOUSTIC-PHUC-HOI"
```

Thư mục đích phải trống. Công cụ tải đủ các phần, kiểm tra SHA-256, giải nén,
tạo lại thư mục rỗng, kiểm tra lại SHA-256 của từng tệp và kiểm tra các liên kết.
Clone hoặc tải ZIP mã nguồn riêng lẻ không bao gồm toàn bộ dữ liệu lưu trữ;
cần chạy công cụ trên để lấy cả môi trường, mô hình, dữ liệu và bản sao cũ.

Gói `Archive` được mã hóa vì chứa khóa SSH của máy ảo cũ. Mật khẩu được cấp
riêng cho chủ dự án trong cuộc trò chuyện khi hoàn tất sao lưu; mật khẩu
không nằm trên GitHub. Cần giữ mật khẩu ở nơi riêng để khôi phục gói này.

Windows có thể yêu cầu quyền tạo liên kết tượng trưng. Nếu 7-Zip báo thiếu quyền,
hãy chạy lại công cụ khôi phục với quyền phù hợp; các phần đã tải không cần tải lại.

Đường dẫn tuyệt đối cũ trong môi trường hoặc công cụ có thể cần điều chỉnh nếu
khôi phục sang vị trí khác. Bản sao bảo toàn dữ liệu gốc; không chứng nhận hiệu năng
camera, mô hình, cảm biến hoặc khả năng chạy trên Raspberry Pi thật.

## Cách kiểm chứng

Mỗi tệp gốc được băm SHA-256 và CRC32. Các gói được kiểm tra bằng 7-Zip, đối chiếu
danh sách thành viên và CRC với dữ liệu gốc. Sau khi tải, dung lượng và SHA-256
do GitHub trả về được đối chiếu với gói trên máy. Bằng chứng khôi phục thử được
ghi trong biên nhận cuối cùng.

Thư mục `Reports/Chuyen-toan-bo-len-GitHub-20261213` chỉ chứa tệp điều khiển của
lượt sao lưu này và không được đưa ngược vào chính gói đang tạo. Danh mục, công cụ
khôi phục và biên nhận hoàn tất được lưu riêng trên GitHub.

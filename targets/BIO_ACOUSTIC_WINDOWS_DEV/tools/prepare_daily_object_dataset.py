"""Tạo không gian dữ liệu YOLO rỗng, có thứ tự, nằm ngoài thư mục ứng dụng."""
import argparse
import json
from pathlib import Path
import sys

from train_custom_detector import TARGET_ROOT, model_names


def main():
    parser = argparse.ArgumentParser(description="Chuẩn bị không gian gán nhãn cho COCO và các lớp vật thể đời thường.")
    parser.add_argument("--base", required=True, help="Tệp trọng số chỉ nhận diện lưu cục bộ, dùng để giữ nguyên tên các lớp.")
    parser.add_argument("--output", default=str(Path.home() / "Documents" / "BIO-ACOUSTIC-DATA" / "daily_objects_v1"),
                        help="Thư mục gốc tập dữ liệu mới, nằm ngoài cây mã nguồn ứng dụng.")
    args = parser.parse_args()

    base_path = Path(args.base).expanduser()
    if not base_path.is_absolute():
        base_path = TARGET_ROOT / base_path
    base_path = base_path.resolve()
    output = Path(args.output).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp trọng số nhận diện: {base_path}")
    if TARGET_ROOT == output or TARGET_ROOT in output.parents:
        raise ValueError("Ảnh và nhãn của tập dữ liệu phải được lưu ngoài cây mã nguồn BIO-ACOUSTIC.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Thư mục tập dữ liệu không rỗng; từ chối ghi đè: {output}")

    from ultralytics import YOLO
    base_model = YOLO(str(base_path))
    if getattr(base_model, "task", None) != "detect":
        raise ValueError("Mẫu lớp tập dữ liệu cần tệp trọng số chỉ nhận diện.")
    names = model_names(base_model)
    candidate_path = TARGET_ROOT / "configs" / "daily_object_training_candidates.json"
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))["priority_additions"]
    additions = [item["name"] for item in candidates if item["name"] not in names]
    all_names = names + additions

    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
    yaml_lines = [
        "path: " + json.dumps(output.as_posix(), ensure_ascii=False),
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    yaml_lines.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}"
                      for index, name in enumerate(all_names))
    (output / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (output / "class_names.json").write_text(json.dumps(all_names, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = (
        "Không gian tập dữ liệu vật thể đời thường BIO-ACOUSTIC\n\n"
        "Đặt ảnh nguồn trong images/train hoặc images/val. Tạo tệp nhãn văn bản tương ứng trong labels/train hoặc labels/val cho từng ảnh.\n"
        "Mỗi vật thể dùng một dòng nhận diện YOLO: class_id center_x center_y width height; mọi tọa độ khung bao phải chuẩn hóa trong khoảng 0..1.\n"
        "Tạo tệp nhãn rỗng cho ảnh nền được chủ ý để trống. Giữ nguyên thứ tự lớp trong class_names.json.\n"
        "Trước khi huấn luyện, thêm ví dụ đã gán nhãn cho mọi lớp của tệp trọng số gốc vào cả hai phần dữ liệu. Công cụ mặc định yêu cầu tối thiểu 20 ảnh huấn luyện riêng biệt và 30 khung bao, cùng 5 ảnh kiểm định riêng biệt và 10 khung bao cho mỗi lớp.\n"
        "Công cụ từ chối các tệp ảnh trùng khớp hoàn toàn giữa phần huấn luyện và kiểm định.\n"
        "Không tải ảnh chụp từ máy quay cá nhân lên khi chưa có sự đồng ý.\n"
    )
    (output / "README_DATA.txt").write_text(readme, encoding="utf-8")
    print(f"Đã tạo mẫu tập dữ liệu: {output}")
    print(f"Số lớp: {len(all_names)} ({len(names)} lớp gốc + {len(additions)} lớp bổ sung)")
    print("Không có ảnh hoặc nhãn nào được sao chép; hãy gán nhãn dữ liệu đại diện từ nguồn cục bộ/công khai trước khi huấn luyện.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, FileExistsError) as exc:
        print(f"DATASET_SETUP_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

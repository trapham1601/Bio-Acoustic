"""Tinh chỉnh mô hình YOLO chỉ dùng để phát hiện vật thể và xuất gói ONNX có thể chuyển sang thiết bị khác.

Toàn bộ đầu ra mô hình được ghi bên ngoài thư mục ứng dụng. Tệp trọng số
khởi đầu chỉ được mở để đọc; Ultralytics ghi kết quả vào thư mục lượt chạy mới.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


TARGET_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def yaml_data(path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Cần PyYAML; chạy công cụ này trong môi trường BIO-ACOUSTIC dành cho Windows.") from exc
    with Path(path).open("r", encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise ValueError("Tệp YAML tập dữ liệu phải chứa một ánh xạ.")
    return result


def ordered_names(value):
    if isinstance(value, list):
        names = value
    elif isinstance(value, dict):
        keys = sorted(value, key=lambda item: int(item))
        if [int(key) for key in keys] != list(range(len(keys))):
            raise ValueError("Mã lớp trong tập dữ liệu phải liên tục và bắt đầu từ 0.")
        names = [value[key] for key in keys]
    else:
        raise ValueError("Tệp YAML tập dữ liệu phải khai báo `names` dưới dạng danh sách hoặc ánh xạ mã sang tên.")
    names = [str(name).strip() for name in names]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Tên lớp trong tập dữ liệu không được để trống và phải là duy nhất.")
    return names


def split_images(dataset_root, value):
    entries = value if isinstance(value, list) else [value]
    images = []
    for entry in entries:
        location = Path(str(entry)).expanduser()
        if not location.is_absolute():
            location = dataset_root / location
        if location.is_file() and location.suffix.lower() == ".txt":
            for line in location.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line:
                    continue
                image = Path(line)
                if not image.is_absolute():
                    image = dataset_root / image
                images.append(image.resolve())
        elif location.is_dir():
            images.extend(p.resolve() for p in location.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif location.is_file() and location.suffix.lower() in IMAGE_SUFFIXES:
            images.append(location.resolve())
        else:
            raise FileNotFoundError(f"Đường dẫn phần tập dữ liệu bị thiếu hoặc không được hỗ trợ: {location}")
    images = sorted(set(images))
    if not images:
        raise ValueError(f"Phần tập dữ liệu không có ảnh: {value}")
    return images


def label_for_image(image):
    parts = list(image.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def inspect_split(images, names, split_name):
    counts = Counter()
    image_counts = Counter()
    instances = 0
    missing_labels = []
    for image in images:
        label_file = label_for_image(image)
        if not label_file.is_file():
            missing_labels.append(str(label_file))
            continue
        image_classes = set()
        for line_number, line in enumerate(label_file.read_text(encoding="utf-8-sig").splitlines(), 1):
            values = line.split()
            if not values:
                continue
            if len(values) != 5:
                raise ValueError(
                    f"{split_name}: {label_file}:{line_number} không phải nhãn detect; "
                    "cần class_id, cx, cy, width, height"
                )
            try:
                class_id = int(values[0])
                box = [float(value) for value in values[1:]]
            except ValueError as exc:
                raise ValueError(f"Nhãn số không hợp lệ tại {label_file}:{line_number}") from exc
            if not 0 <= class_id < len(names):
                raise ValueError(f"Mã lớp {class_id} nằm ngoài phạm vi 0..{len(names)-1} tại {label_file}:{line_number}")
            if (not all(0.0 <= value <= 1.0 for value in box) or box[2] <= 0 or box[3] <= 0
                    or box[0] - box[2] / 2 < 0 or box[1] - box[3] / 2 < 0
                    or box[0] + box[2] / 2 > 1 or box[1] + box[3] / 2 > 1):
                raise ValueError(f"Khung giới hạn phải có kích thước dương, được chuẩn hóa và nằm trọn trong ảnh tại {label_file}:{line_number}")
            counts[class_id] += 1
            image_classes.add(class_id)
            instances += 1
        image_counts.update(image_classes)
    if missing_labels:
        sample = "\n".join(missing_labels[:5])
        raise ValueError(
            f"Phần {split_name} có {len(missing_labels)} ảnh thiếu tệp nhãn. "
            "Với ảnh nền không có vật thể có chủ đích, hãy tạo tệp .txt rỗng. Ví dụ:\n" + sample
        )
    if instances == 0:
        raise ValueError(f"Phần {split_name} không có vật thể được gán nhãn.")
    return {"images": len(images), "instances": instances,
            "class_instances": {names[index]: counts[index] for index in range(len(names))},
            "class_images": {names[index]: image_counts[index] for index in range(len(names))}}


def model_names(model):
    names = model.names
    if isinstance(names, dict):
        return ordered_names(names)
    return ordered_names(list(names))


def main():
    parser = argparse.ArgumentParser(description="Tinh chỉnh tệp trọng số YOLO26 để bổ sung khả năng nhận diện vật thể đời thường.")
    parser.add_argument("--base", required=True, help="Tệp trọng số .pt hiện có, chỉ dùng cho nhận diện; không bao giờ bị ghi đè.")
    parser.add_argument("--data", required=True, help="Tệp data.yaml nhận diện YOLO cần có train, val và names.")
    parser.add_argument("--project", default=str(Path.home() / "Documents" / "BIO-ACOUSTIC-TRAINING"),
                        help="Thư mục đầu ra phải nằm ngoài cây mã nguồn ứng dụng.")
    parser.add_argument("--name", default="daily_objects", help="Tên mới, không trùng cho thư mục lần chạy")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0", help="Chỉ số CUDA, ví dụ 0, hoặc cpu.")
    parser.add_argument("--min-train-images-per-class", type=int, default=20,
                        help="Số ảnh huấn luyện riêng biệt tối thiểu cho mỗi lớp")
    parser.add_argument("--min-val-images-per-class", type=int, default=5,
                        help="Số ảnh kiểm định riêng biệt tối thiểu cho mỗi lớp")
    parser.add_argument("--min-train-instances-per-class", type=int, default=30,
                        help="Số khung bao huấn luyện có nhãn tối thiểu cho mỗi lớp")
    parser.add_argument("--min-val-instances-per-class", type=int, default=10,
                        help="Số khung bao kiểm định có nhãn tối thiểu cho mỗi lớp")
    parser.add_argument("--allow-reduced-classes", action="store_true",
                        help="Chỉ dùng cho nghiên cứu: cho phép bỏ lớp khỏi tệp trọng số ban đầu.")
    args = parser.parse_args()

    base_path = Path(args.base).expanduser()
    if not base_path.is_absolute():
        base_path = TARGET_ROOT / base_path
    base_path = base_path.resolve()
    data_path = Path(args.data).expanduser().resolve()
    project = Path(args.project).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp trọng số gốc: {base_path}")
    if base_path.stat().st_size < 1024:
        raise ValueError("Tệp trọng số gốc quá nhỏ để là tệp mô hình hợp lệ.")
    try:
        with base_path.open("rb") as stream:
            header = stream.read(1024)
    except OSError as exc:
        raise ValueError(f"Không đọc được tệp trọng số gốc: {exc}") from exc
    if b"git-lfs.github.com/spec" in header or header.startswith(b"version https://git-lfs"):
        raise ValueError("Tệp trọng số gốc là tệp trỏ Git LFS, không phải trọng số mô hình; trước tiên hãy tải tệp đầy đủ.")
    if not data_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp YAML tập dữ liệu: {data_path}")
    if TARGET_ROOT == project or TARGET_ROOT in project.parents:
        raise ValueError("Đầu ra huấn luyện phải được lưu ngoài cây mã nguồn BIO-ACOUSTIC.")
    if (args.epochs < 1 or args.imgsz < 64 or args.batch < 1 or args.workers < 0
            or min(args.min_train_images_per_class,args.min_val_images_per_class,
                   args.min_train_instances_per_class,args.min_val_instances_per_class) < 1):
        raise ValueError("Tùy chọn huấn luyện và ngưỡng độ phủ từng lớp nằm ngoài phạm vi hợp lệ.")

    data = yaml_data(data_path)
    names = ordered_names(data.get("names"))
    dataset_root = Path(data.get("path", data_path.parent)).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = data_path.parent / dataset_root
    dataset_root = dataset_root.resolve()
    if not data.get("train") or not data.get("val"):
        raise ValueError("Tệp YAML tập dữ liệu phải khai báo cả hai phần train và val.")
    train_images = split_images(dataset_root, data["train"])
    val_images = split_images(dataset_root, data["val"])
    train_hashes = {sha256(image): image for image in train_images}
    overlap = [(str(train_hashes[digest]), str(image)) for image in val_images
               if (digest := sha256(image)) in train_hashes]
    if overlap:
        examples = "\n".join(f"train={train}; val={val}" for train, val in overlap[:5])
        raise ValueError("Có tệp ảnh trùng khớp hoàn toàn trong cả hai phần train và val:\n" + examples)
    dataset_audit = {
        "train": inspect_split(train_images, names, "train"),
        "val": inspect_split(val_images, names, "val"),
    }

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Cần Ultralytics; hãy dùng môi trường Python BIO-ACOUSTIC trên Windows.") from exc
    model = YOLO(str(base_path))
    if getattr(model, "task", None) != "detect":
        raise ValueError(f"Tác vụ của tệp trọng số gốc phải là 'detect', nhưng nhận được {getattr(model, 'task', None)!r}")
    base_names = model_names(model)
    missing_base = [label for label in base_names if label not in names]
    if missing_base and not args.allow_reduced_classes:
        raise ValueError(
            "Từ chối tạo bản có thể triển khai vì sẽ bỏ các lớp của mô hình ban đầu. "
            "Hãy thêm ví dụ phát lại đã gán nhãn cho mọi lớp gốc, hoặc dùng "
            "--allow-reduced-classes để tạo mô hình chỉ dành cho nghiên cứu. Còn thiếu: " + ", ".join(missing_base)
        )

    below_minimum = []
    for label in names:
        train_images = dataset_audit["train"]["class_images"][label]
        train_instances = dataset_audit["train"]["class_instances"][label]
        val_images = dataset_audit["val"]["class_images"][label]
        val_instances = dataset_audit["val"]["class_instances"][label]
        if (train_images < args.min_train_images_per_class
                or train_instances < args.min_train_instances_per_class
                or val_images < args.min_val_images_per_class
                or val_instances < args.min_val_instances_per_class):
            below_minimum.append(
                f"{label}: train {train_instances} boxes/{train_images} images; "
                f"val {val_instances} boxes/{val_images} images")
    if below_minimum:
        raise ValueError(
            "Độ phủ tập dữ liệu thấp hơn mức tối thiểu cho từng lớp. Mặc định cần "
            f"{args.min_train_instances_per_class} khung train trên "
            f"{args.min_train_images_per_class} ảnh và phần kiểm định có "
            f"{args.min_val_instances_per_class} khung trên "
            f"{args.min_val_images_per_class} ảnh cho mỗi lớp. "
            "Ví dụ: " + "; ".join(below_minimum[:12]))

    run_dir = project / args.name
    if run_dir.exists():
        raise FileExistsError(f"Thư mục lượt chạy đã tồn tại; hãy chọn --name mới: {run_dir}")
    audit_path = run_dir.with_name(run_dir.name + "_dataset_audit.json")
    if audit_path.exists():
        raise FileExistsError(f"Bản kiểm tra tập dữ liệu đã tồn tại; hãy chọn --name mới: {audit_path}")
    project.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps({"dataset_yaml": str(data_path), "class_names": names,
                                     **dataset_audit}, ensure_ascii=False, indent=2), encoding="utf-8")

    results = model.train(
        data=str(data_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=args.patience, workers=args.workers, device=args.device,
        project=str(project), name=args.name, exist_ok=False, cache=False,
        val=True, plots=True, save=True, deterministic=True,
        amp=str(args.device).lower() != "cpu",
    )
    run_dir = Path(getattr(results, "save_dir", run_dir)).resolve()
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Huấn luyện kết thúc nhưng không tạo best.pt: {best_pt}")

    trained = YOLO(str(best_pt))
    trained_names = model_names(trained)
    if trained_names != names:
        raise ValueError(f"Thứ tự lớp của mô hình đã huấn luyện khác với tập dữ liệu: {trained_names!r}")
    onnx_path = Path(trained.export(format="onnx", imgsz=args.imgsz, end2end=False,
                                    dynamic=False, simplify=False)).resolve()
    labels_path = onnx_path.with_suffix(".labels.json")
    labels_path.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "state": "TRAINED_NOT_ACCEPTANCE_TESTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "detect",
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": sha256(base_path),
        "dataset_yaml": str(data_path),
        "dataset_yaml_sha256": sha256(data_path),
        "class_names": names,
        "retained_starting_classes": not bool(missing_base),
        "dropped_starting_classes": missing_base,
        "epochs_requested": args.epochs,
        "image_size": args.imgsz,
        "device_requested": args.device,
        "minimum_per_class_coverage": {
            "train_images": args.min_train_images_per_class,
            "train_instances": args.min_train_instances_per_class,
            "validation_images": args.min_val_images_per_class,
            "validation_instances": args.min_val_instances_per_class,
        },
        "weights_pt": str(best_pt),
        "onnx_model": str(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "labels_sidecar": str(labels_path),
        "dataset_audit": str(audit_path),
        "acceptance_note": "Kết quả huấn luyện/kiểm định không chứng minh độ chính xác thực địa, thông lượng trên Pi hoặc độ an toàn sản phẩm.",
    }
    (run_dir / "bioacoustic_training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Tệp kết quả huấn luyện: {run_dir}")
    print(f"Tệp trọng số Windows: {best_pt}")
    print(f"Mô hình ONNX cho Pi/Rust: {onnx_path}")
    print(f"Danh sách nhãn có thứ tự: {labels_path}")
    print("Trạng thái: TRAINED_NOT_ACCEPTANCE_TESTED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, FileExistsError) as exc:
        print(f"TRAINING_SETUP_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

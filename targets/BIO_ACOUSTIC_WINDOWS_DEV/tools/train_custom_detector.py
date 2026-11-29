"""Fine-tune a detect-only YOLO model and export a portable ONNX bundle.

All model outputs are written outside the application tree. The starting
checkpoint is opened read-only; Ultralytics writes a new run directory.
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
        raise RuntimeError("PyYAML is required; run this tool in the Windows BIO-ACOUSTIC environment") from exc
    with Path(path).open("r", encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise ValueError("Dataset YAML must contain a mapping")
    return result


def ordered_names(value):
    if isinstance(value, list):
        names = value
    elif isinstance(value, dict):
        keys = sorted(value, key=lambda item: int(item))
        if [int(key) for key in keys] != list(range(len(keys))):
            raise ValueError("Dataset class IDs must be contiguous from zero")
        names = [value[key] for key in keys]
    else:
        raise ValueError("Dataset YAML must define `names` as a list or ID-to-name mapping")
    names = [str(name).strip() for name in names]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Dataset class names must be non-empty and unique")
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
            raise FileNotFoundError(f"Dataset split path is missing or unsupported: {location}")
    images = sorted(set(images))
    if not images:
        raise ValueError(f"Dataset split contains no images: {value}")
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
                    f"{split_name}: {label_file}:{line_number} is not a detect label; "
                    "expected class_id, cx, cy, width, height"
                )
            try:
                class_id = int(values[0])
                box = [float(value) for value in values[1:]]
            except ValueError as exc:
                raise ValueError(f"Invalid numeric label at {label_file}:{line_number}") from exc
            if not 0 <= class_id < len(names):
                raise ValueError(f"Class ID {class_id} is outside 0..{len(names)-1} at {label_file}:{line_number}")
            if (not all(0.0 <= value <= 1.0 for value in box) or box[2] <= 0 or box[3] <= 0
                    or box[0] - box[2] / 2 < 0 or box[1] - box[3] / 2 < 0
                    or box[0] + box[2] / 2 > 1 or box[1] + box[3] / 2 > 1):
                raise ValueError(f"Box must be positive, normalized, and fully inside the image at {label_file}:{line_number}")
            counts[class_id] += 1
            image_classes.add(class_id)
            instances += 1
        image_counts.update(image_classes)
    if missing_labels:
        sample = "\n".join(missing_labels[:5])
        raise ValueError(
            f"{split_name} has {len(missing_labels)} images without label files. "
            "Create an empty .txt file for intentional background images. Examples:\n" + sample
        )
    if instances == 0:
        raise ValueError(f"{split_name} has no labeled objects")
    return {"images": len(images), "instances": instances,
            "class_instances": {names[index]: counts[index] for index in range(len(names))},
            "class_images": {names[index]: image_counts[index] for index in range(len(names))}}


def model_names(model):
    names = model.names
    if isinstance(names, dict):
        return ordered_names(names)
    return ordered_names(list(names))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a YOLO26 detect checkpoint for additional everyday objects")
    parser.add_argument("--base", required=True, help="Existing detect-only .pt checkpoint; never overwritten")
    parser.add_argument("--data", required=True, help="YOLO detect data.yaml with train, val, and names")
    parser.add_argument("--project", default=str(Path.home() / "Documents" / "BIO-ACOUSTIC-TRAINING"),
                        help="Output root outside the application source tree")
    parser.add_argument("--name", default="daily_objects", help="New, unique run folder name")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0", help="CUDA index such as 0, or cpu")
    parser.add_argument("--min-train-images-per-class", type=int, default=20,
                        help="Minimum distinct training images for every class")
    parser.add_argument("--min-val-images-per-class", type=int, default=5,
                        help="Minimum distinct validation images for every class")
    parser.add_argument("--min-train-instances-per-class", type=int, default=30,
                        help="Minimum labeled training boxes for every class")
    parser.add_argument("--min-val-instances-per-class", type=int, default=10,
                        help="Minimum labeled validation boxes for every class")
    parser.add_argument("--allow-reduced-classes", action="store_true",
                        help="Research only: allow dropping classes from the starting checkpoint")
    args = parser.parse_args()

    base_path = Path(args.base).expanduser()
    if not base_path.is_absolute():
        base_path = TARGET_ROOT / base_path
    base_path = base_path.resolve()
    data_path = Path(args.data).expanduser().resolve()
    project = Path(args.project).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {base_path}")
    if base_path.stat().st_size < 1024:
        raise ValueError("Base checkpoint is too small to be a valid model file")
    try:
        with base_path.open("rb") as stream:
            header = stream.read(1024)
    except OSError as exc:
        raise ValueError(f"Cannot read base checkpoint: {exc}") from exc
    if b"git-lfs.github.com/spec" in header or header.startswith(b"version https://git-lfs"):
        raise ValueError("Base checkpoint is a Git LFS pointer, not model weights; download the real checkpoint first")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    if TARGET_ROOT == project or TARGET_ROOT in project.parents:
        raise ValueError("Training outputs must be kept outside the BIO-ACOUSTIC source tree")
    if (args.epochs < 1 or args.imgsz < 64 or args.batch < 1 or args.workers < 0
            or min(args.min_train_images_per_class,args.min_val_images_per_class,
                   args.min_train_instances_per_class,args.min_val_instances_per_class) < 1):
        raise ValueError("Training options and per-class coverage thresholds are outside valid ranges")

    data = yaml_data(data_path)
    names = ordered_names(data.get("names"))
    dataset_root = Path(data.get("path", data_path.parent)).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = data_path.parent / dataset_root
    dataset_root = dataset_root.resolve()
    if not data.get("train") or not data.get("val"):
        raise ValueError("Dataset YAML must define both train and val splits")
    train_images = split_images(dataset_root, data["train"])
    val_images = split_images(dataset_root, data["val"])
    train_hashes = {sha256(image): image for image in train_images}
    overlap = [(str(train_hashes[digest]), str(image)) for image in val_images
               if (digest := sha256(image)) in train_hashes]
    if overlap:
        examples = "\n".join(f"train={train}; val={val}" for train, val in overlap[:5])
        raise ValueError("Exact duplicate image files occur in both train and val splits:\n" + examples)
    dataset_audit = {
        "train": inspect_split(train_images, names, "train"),
        "val": inspect_split(val_images, names, "val"),
    }

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required; use the Windows BIO-ACOUSTIC Python environment") from exc
    model = YOLO(str(base_path))
    if getattr(model, "task", None) != "detect":
        raise ValueError(f"Base checkpoint task must be 'detect', got {getattr(model, 'task', None)!r}")
    base_names = model_names(model)
    missing_base = [label for label in base_names if label not in names]
    if missing_base and not args.allow_reduced_classes:
        raise ValueError(
            "Refusing a deployable run that would drop starting-model classes. "
            "Add annotated replay examples for all original classes, or use "
            "--allow-reduced-classes for a research-only model. Missing: " + ", ".join(missing_base)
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
            "Dataset coverage is below the per-class minimum. Defaults require "
            f"train {args.min_train_instances_per_class} boxes across "
            f"{args.min_train_images_per_class} images and validation "
            f"{args.min_val_instances_per_class} boxes across "
            f"{args.min_val_images_per_class} images per class. "
            "Examples: " + "; ".join(below_minimum[:12]))

    run_dir = project / args.name
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists; choose a new --name: {run_dir}")
    audit_path = run_dir.with_name(run_dir.name + "_dataset_audit.json")
    if audit_path.exists():
        raise FileExistsError(f"Dataset audit already exists; choose a new --name: {audit_path}")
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
        raise FileNotFoundError(f"Training finished without best.pt: {best_pt}")

    trained = YOLO(str(best_pt))
    trained_names = model_names(trained)
    if trained_names != names:
        raise ValueError(f"Trained model class order differs from dataset: {trained_names!r}")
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
        "acceptance_note": "Training/validation output is not proof of field accuracy, Pi throughput, or product safety.",
    }
    (run_dir / "bioacoustic_training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Training artifacts: {run_dir}")
    print(f"Windows checkpoint: {best_pt}")
    print(f"Pi/Rust ONNX model: {onnx_path}")
    print(f"Ordered labels: {labels_path}")
    print("State: TRAINED_NOT_ACCEPTANCE_TESTED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, FileExistsError) as exc:
        print(f"TRAINING_SETUP_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

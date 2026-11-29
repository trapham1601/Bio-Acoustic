"""Create an empty, ordered YOLO dataset workspace outside the app tree."""
import argparse
import json
from pathlib import Path
import sys

from train_custom_detector import TARGET_ROOT, model_names


def main():
    parser = argparse.ArgumentParser(description="Prepare a labeling workspace for COCO plus everyday-object classes")
    parser.add_argument("--base", required=True, help="Local detect-only checkpoint used to preserve its class names")
    parser.add_argument("--output", default=str(Path.home() / "Documents" / "BIO-ACOUSTIC-DATA" / "daily_objects_v1"),
                        help="New dataset root outside the application source tree")
    args = parser.parse_args()

    base_path = Path(args.base).expanduser()
    if not base_path.is_absolute():
        base_path = TARGET_ROOT / base_path
    base_path = base_path.resolve()
    output = Path(args.output).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Detect checkpoint not found: {base_path}")
    if TARGET_ROOT == output or TARGET_ROOT in output.parents:
        raise ValueError("Dataset images and labels must be kept outside the BIO-ACOUSTIC source tree")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dataset folder is not empty; refusing to overwrite: {output}")

    from ultralytics import YOLO
    base_model = YOLO(str(base_path))
    if getattr(base_model, "task", None) != "detect":
        raise ValueError("Dataset class template requires a detect-only checkpoint")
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
        "BIO-ACOUSTIC daily-object dataset workspace\n\n"
        "Put source images in images/train or images/val. Create a matching text label file under labels/train or labels/val for every image.\n"
        "Use one YOLO detection row per object: class_id center_x center_y width height; all box coordinates must be normalized to 0..1.\n"
        "Create an empty label file for an intentional background image. Keep the class order in class_names.json unchanged.\n"
        "Before training, include labeled replay examples for every original checkpoint class in both splits. The default trainer requires at least 20 distinct train images and 30 boxes, plus 5 distinct validation images and 10 boxes, for each class.\n"
        "The trainer rejects exact image file duplicates shared between train and validation.\n"
        "Do not upload personal camera captures without consent.\n"
    )
    (output / "README_DATA.txt").write_text(readme, encoding="utf-8")
    print(f"Created dataset template: {output}")
    print(f"Classes: {len(all_names)} ({len(names)} base + {len(additions)} candidates)")
    print("No images or labels were copied; annotate representative local/public data before training.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, FileExistsError) as exc:
        print(f"DATASET_SETUP_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

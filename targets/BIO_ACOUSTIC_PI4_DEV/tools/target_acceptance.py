"""Đo khả năng hoạt động liên tục và mức lưu trữ so với tiêu chí đã công bố.

Cách dùng từ thư mục gốc dự án:
  python tools/target_acceptance.py storage --target windows --out reports/storage.json
  python tools/target_acceptance.py run --target windows --seconds 120 --out reports/windows_smoke
  python tools/target_acceptance.py run --target pi4 --out reports/pi4_soak

Lượt chạy ngắn báo cáo các phép đo đã thực hiện; tiêu chí chạy liên tục hai giờ vẫn chưa được xác nhận.
Chỉ các lượt chạy đúng thời lượng trên thiết bị thật mới xác nhận được hoạt động liên tục. Độ chính xác trên dữ liệu đã gán nhãn
và bằng chứng nghe thử là các phép đo riêng, có tiêu chí nghiệm thu riêng.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import stat
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bioacoustic.pi_hardware import read_pi_emulation_indicators

MANIFESTS = {"windows": "acceptance_windows.json", "pi4": "acceptance_pi4.json"}
MAX_RAW_LOG_BYTES = 8_000_000
MAX_RUN_SECONDS = 8 * 60 * 60
MAX_OBSERVATIONS = 4000
PREFIXES = ("PERFORMANCE_MONITOR ", "SESSION_STATS ")


def manifest_for(target):
    path = ROOT / "configs" / MANIFESTS[target]
    return json.loads(path.read_text(encoding="utf-8"))


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def criterion(values, predicate, required):
    observed = [value for value in values if finite_number(value)]
    failures = [value for value in observed if not predicate(value)]
    state = "FAIL" if failures else "PASS" if observed and len(observed) == len(values) else "NOT_TESTED"
    return {"state": state, "required": required, "samples": len(observed),
            "missing_samples": len(values) - len(observed),
            "minimum": min(observed) if observed else None,
            "maximum": max(observed) if observed else None}


def overall(checks):
    states = [check["state"] for check in checks.values()]
    return "FAIL" if "FAIL" in states else "NOT_TESTED" if "NOT_TESTED" in states else "PASS"


def storage_audit(root, maximum_bytes=120_000_000_000):
    root = Path(root).resolve()
    groups, errors, links = {}, [], []
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        info = entry.stat(follow_symlinks=False)
                        if entry.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
                            links.append(str(Path(entry.path).relative_to(root)))
                        elif stat.S_ISDIR(info.st_mode):
                            pending.append(Path(entry.path))
                        elif stat.S_ISREG(info.st_mode):
                            group = Path(entry.path).relative_to(root).parts[0]
                            bucket = groups.setdefault(group, {"bytes": 0, "files": 0})
                            bucket["bytes"] += info.st_size
                            bucket["files"] += 1
                    except OSError as exc:
                        errors.append({"path": str(Path(entry.path).relative_to(root)), "error": str(exc)})
        except OSError as exc:
            errors.append({"path": str(directory), "error": str(exc)})
    total = sum(group["bytes"] for group in groups.values())
    state = "FAIL" if total > maximum_bytes else "NOT_TESTED" if errors or links else "PASS"
    return {"state": state, "root": str(root), "measured_bytes": total,
            "decimal_gb": total / 1_000_000_000, "maximum_bytes": maximum_bytes,
            "remaining_budget_bytes": maximum_bytes - total,
            "groups": dict(sorted(groups.items(), key=lambda item: -item[1]["bytes"])),
            "unreadable": errors, "unfollowed_links": links,
            "scope": "Các tệp hiện nằm trong thư mục này; không tính hệ điều hành và bộ nhớ đệm bên ngoài."}


def camera_rate(record, manifest):
    status = record.get("camera_status", {})
    size = status.get("observed_resolution") or {}
    health = status.get("frame_health") or {}
    if (size.get("width") != manifest["camera_width"]
            or size.get("height") != manifest["camera_height"]
            or status.get("usable_frame_seen") is not True
            or health.get("suspected_blank_or_dark") is not False
            or status.get("frame_size_mismatch") is True):
        return None
    age = status.get("last_frame_age_ms")
    if not finite_number(age) or not 0 <= age <= 1200:
        return None
    # StageMeter đếm các khung hình duy nhất được nhận sau bộ lọc trùng DirectShow.
    return record.get("camera", {}).get("recent_hz")


def evaluate(document, manifest):
    meta = document.get("run", {})
    observations = document.get("observations", [])
    rows = [item for item in observations if finite_number(item.get("elapsed_seconds"))
            and item["elapsed_seconds"] >= manifest["warmup_seconds"]
            and item.get("kind") == "PERFORMANCE_MONITOR"]
    rows.sort(key=lambda item: item["elapsed_seconds"])
    records = [item["record"] for item in rows]
    target_fps = manifest["target_fps"]
    lower_rate = target_fps * (1 - manifest["capture_rate_tolerance_fraction"])
    upper_rate = target_fps * (1 + manifest["capture_rate_tolerance_fraction"])
    minimum_coverage = manifest["minimum_unique_detection_fraction"]
    minimum_detector_fps = manifest["minimum_detector_fps"]
    criteria = {}
    expected_platform = manifest["platform"]
    host_ok = meta.get("platform") == expected_platform
    if manifest.get("machine"):
        host_ok = host_ok and str(meta.get("machine") or "").lower() == manifest["machine"]
    if manifest["target"] == "pi4":
        host_ok = host_ok and "raspberry pi 4" in str(meta.get("device_model") or "").lower()
    hardware = {"state": "PASS" if host_ok else "FAIL" if meta else "NOT_TESTED",
                "expected": expected_platform, "observed": meta.get("platform"),
                "device_model": meta.get("device_model")}
    if manifest["target"] == "pi4" and host_ok:
        indicators = meta.get("emulation_indicators")
        hardware["emulation_indicators"] = indicators
        if not isinstance(indicators, list):
            hardware.update(state="NOT_TESTED", reason="Chưa ghi nhận dấu hiệu giả lập.")
        elif indicators:
            hardware.update(state="FAIL", reason="QEMU devices identified")
    criteria["target_hardware"] = hardware
    actual_duration = rows[-1]["elapsed_seconds"] - rows[0]["elapsed_seconds"] if len(rows) > 1 else 0
    criteria["sustained_duration"] = {
        "state": "PASS" if actual_duration >= manifest["sustained_seconds"] else "NOT_TESTED",
        "measured_seconds": actual_duration, "required_seconds": manifest["sustained_seconds"]}
    criteria["clean_process_exit"] = {
        "state": "PASS" if meta.get("exit_code") == 0 else "FAIL" if meta.get("exit_code") is not None else "NOT_TESTED",
        "exit_code": meta.get("exit_code"), "termination": meta.get("termination")}
    criteria["useful_camera_720p_rate"] = criterion(
        [camera_rate(record, manifest) for record in records],
        lambda rate: lower_rate <= rate <= upper_rate,
        {"target_fps": target_fps, "capture_interval_fps": [lower_rate, upper_rate]})
    criteria["detector_processing_p95"] = criterion(
        [record.get("detector", {}).get("latency_ms_p95") for record in records],
        lambda ms: 0 < ms <= manifest["maximum_inference_p95_ms"],
        {"maximum_ms": manifest["maximum_inference_p95_ms"]})
    gaps, coverages, detector_rates, late_intervals = [], [], [], []
    for previous, current in zip(rows, rows[1:]):
        elapsed = current["elapsed_seconds"] - previous["elapsed_seconds"]
        gaps.append(elapsed)
        old, new = previous["record"], current["record"]
        camera_counts = [record.get("camera", {}).get("processed") for record in (old, new)]
        detection_counts = [record.get("detector", {}).get("processed") for record in (old, new)]
        if not all(finite_number(value) for value in camera_counts + detection_counts) or elapsed <= 0:
            coverages.append(None)
            detector_rates.append(None)
            continue
        camera_delta = camera_counts[1] - camera_counts[0]
        detector_delta = detection_counts[1] - detection_counts[0]
        coverages.append(detector_delta / camera_delta if camera_delta > 0 and detector_delta >= 0 else None)
        detector_rates.append(detector_delta / elapsed if detector_delta >= 0 else None)
        missed = [record.get("detector", {}).get("deadline_misses") for record in (old, new)]
        if all(finite_number(value) for value in missed):
            late_intervals.append({"start_seconds": previous["elapsed_seconds"],
                                   "end_seconds": current["elapsed_seconds"],
                                   "processed": detector_delta,
                                   "deadline_misses": missed[1] - missed[0]})
    criteria["observation_continuity"] = criterion(
        gaps, lambda gap: 0 < gap <= manifest["maximum_observation_gap_seconds"],
        {"maximum_seconds": manifest["maximum_observation_gap_seconds"]})
    criteria["fresh_detection_coverage"] = criterion(
        coverages, lambda fraction: minimum_coverage <= fraction <= 1.01,
        {"minimum_fraction_of_accepted_camera_frames": minimum_coverage})
    criteria["fresh_detection_delivery_rate"] = criterion(
        detector_rates, lambda rate: rate >= minimum_detector_fps,
        {"minimum_detector_fps": minimum_detector_fps})
    criteria["ready_observations"] = {
        "state": "PASS" if records and all(record.get("device_health") == "READY" for record in records)
        else "FAIL" if records else "NOT_TESTED",
        "ready": sum(record.get("device_health") == "READY" for record in records), "samples": len(records)}
    criteria["audio_underruns"] = criterion(
        [record.get("audio", {}).get("underruns") for record in records], lambda number: number == 0,
        {"maximum": 0})
    criteria["tts_errors"] = {
        "state": "FAIL" if any(record.get("tts", {}).get("last_error") for record in records)
        else "PASS" if records else "NOT_TESTED"}
    frozen_manifest = document.get("criteria_manifest")
    if frozen_manifest is not None and frozen_manifest != manifest:
        criteria["frozen_criteria"] = {"state": "FAIL", "reason": "Tiêu chí khác với bản kê đã ghi trước lượt chạy."}
    else:
        criteria["frozen_criteria"] = {"state": "PASS" if frozen_manifest else "NOT_TESTED"}
    if document.get("errors"):
        criteria["evidence_integrity"] = {"state": "FAIL", "errors": document["errors"]}
    else:
        criteria["evidence_integrity"] = {"state": "PASS" if meta.get("origin") == "target_acceptance.run" else "NOT_TESTED"}
    external = {
        "detection_accuracy": {"state": "NOT_TESTED", "protocol": manifest["accuracy"]["protocol"],
                               "reason": "Cần dữ liệu gán nhãn cho mọi lớp yêu cầu và cố định ngưỡng trước khi đánh giá."},
        "metric_distance_accuracy": {"state": "NOT_TESTED", "reason": "Cần khoảng cách đã đo giữa máy quay và các mục tiêu"},
        "sound_identity_and_direction": {"state": "NOT_TESTED", "reason": "Cần đo độ chính xác nhãn vật thể và khả năng định vị âm thanh của người nghe."},
        "sparse_speech_observer_review": {"state": "NOT_TESTED", "reason": "Cần nghe và đánh giá lịch đọc TTS được yêu cầu."},
    }
    return {"schema_version": 1, "target": manifest["target"], "criteria": criteria,
            "runtime_result": overall(criteria), "external_measurements": external,
            "full_acceptance": overall({**criteria, **external}),
            "post_warmup_observations": len(rows), "thresholds": manifest,
            "measurement_resolution": "Phân vị 95 xấu nhất trong cửa sổ trượt 300 kết quả và số mẫu đếm theo từng khoảng 10 giây.",
            "late_frame_intervals": late_intervals,
            "late_frames_state": "MEASURED" if late_intervals else "NOT_TESTED"}


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_device_model():
    path = Path("/proc/device-tree/model")
    return path.read_text(encoding="utf-8").strip("\x00\n") if path.is_file() else platform.processor()


def run_target(args, manifest):
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence_path = output / "observations.json"
    if evidence_path.exists():
        raise FileExistsError("Chọn thư mục --out mới để giữ lại các số đo trước đó.")
    config = Path(args.config or ROOT / manifest["config"]).resolve()
    requested_seconds = args.seconds or manifest["warmup_seconds"] + manifest["sustained_seconds"] + 30
    if not 0 < requested_seconds <= MAX_RUN_SECONDS:
        raise ValueError("Thời lượng chạy phải từ 1 đến 28800 giây.")
    metadata = {"origin": "target_acceptance.run", "target": args.target,
                "platform": platform.system(), "machine": platform.machine(),
                "device_model": read_device_model(), "python": sys.version,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "configuration": str(config), "configuration_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                "requested_seconds": requested_seconds}
    if metadata["platform"] != manifest["platform"]:
        raise RuntimeError("Hãy chạy mục tiêu này trên phần cứng " + manifest["platform"])
    if args.target == "pi4":
        metadata["emulation_indicators"] = read_pi_emulation_indicators()
    command = [sys.executable, "-B", "-u", "-m", "bioacoustic.live", "--config", str(config),
               "--seconds", str(math.ceil(requested_seconds))]
    if args.headless:
        command.append("--headless")
    if args.audio_device is not None:
        command.extend(["--audio-device", str(args.audio_device)])
    document = {"run": metadata, "criteria_manifest": manifest, "observations": [], "errors": []}
    lines = queue.Queue(maxsize=256)
    start = time.perf_counter()
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})

    def read_lines():
        for raw in iter(process.stdout.readline, b""):
            lines.put((time.perf_counter() - start, raw))
        lines.put(None)

    reader = threading.Thread(target=read_lines, name="acceptance-output", daemon=True)
    reader.start()
    written = 0
    deadline = start + requested_seconds + 90
    try:
        with (output / "runtime.log").open("wb") as raw_log:
            while True:
                if time.perf_counter() > deadline:
                    metadata["termination"] = "Hết thời gian chờ bộ chạy sau thời lượng yêu cầu cộng thêm 90 giây."
                    process.terminate()
                    break
                try:
                    item = lines.get(timeout=.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                elapsed, raw = item
                if written < MAX_RAW_LOG_BYTES:
                    part = raw[:MAX_RAW_LOG_BYTES - written]
                    raw_log.write(part)
                    written += len(part)
                line = raw.decode("utf-8", errors="replace").strip()
                if "Traceback (most recent call last)" in line or "CRITICAL ERROR" in line:
                    document["errors"].append(line[:200])
                for prefix in PREFIXES:
                    if not line.startswith(prefix):
                        continue
                    try:
                        record = json.loads(line[len(prefix):])
                    except ValueError:
                        document["errors"].append("Malformed " + prefix.strip())
                        continue
                    if len(document["observations"]) >= MAX_OBSERVATIONS:
                        raise RuntimeError("Đã đạt giới hạn thời gian quan sát.")
                    document["observations"].append({"elapsed_seconds": elapsed,
                                                     "kind": prefix.strip(), "record": record})
                    write_json(evidence_path, document)
                    detector = record.get("detector", {})
                    print(f"{elapsed:.1f}s {record.get('device_health')} detector={detector.get('recent_hz')} FPS", flush=True)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            metadata["exit_code"] = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            metadata["exit_code"] = process.wait()
        metadata["elapsed_seconds"] = time.perf_counter() - start
        metadata["raw_log_limit_bytes"] = MAX_RAW_LOG_BYTES
        write_json(evidence_path, document)
    result = evaluate(document, manifest)
    result["storage"] = storage_audit(ROOT, manifest["maximum_storage_bytes"])
    if result["storage"]["state"] != "PASS":
        result["full_acceptance"] = "FAIL" if result["storage"]["state"] == "FAIL" else result["full_acceptance"]
    write_json(output / "acceptance.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--target", choices=MANIFESTS, required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--config")
    run.add_argument("--seconds", type=float)
    run.add_argument("--headless", action="store_true")
    run.add_argument("--audio-device", type=int)
    evaluate_command = commands.add_parser("evaluate")
    evaluate_command.add_argument("--target", choices=MANIFESTS, required=True)
    evaluate_command.add_argument("--evidence", required=True)
    evaluate_command.add_argument("--out", required=True)
    storage = commands.add_parser("storage")
    storage.add_argument("--target", choices=MANIFESTS, required=True)
    storage.add_argument("--root", default=str(ROOT))
    storage.add_argument("--out", required=True)
    args = parser.parse_args()
    manifest = manifest_for(args.target)
    if args.command == "run":
        report = run_target(args, manifest)
    elif args.command == "evaluate":
        report = evaluate(json.loads(Path(args.evidence).read_text(encoding="utf-8")), manifest)
        write_json(args.out, report)
    else:
        report = storage_audit(args.root, manifest["maximum_storage_bytes"])
        write_json(args.out, report)
    status = report.get("full_acceptance", report.get("state"))
    print(json.dumps({"target": args.target, "result": status}, ensure_ascii=False))
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

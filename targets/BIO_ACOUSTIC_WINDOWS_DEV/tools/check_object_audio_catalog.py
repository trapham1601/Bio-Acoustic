"""Kiểm tra độ phủ lớp, mã băm xuất xứ và phát âm thanh từ nhãn đã được chấp nhận."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bioacoustic.audio import SpatialAudioMixer
from bioacoustic.config import read_config
from bioacoustic.detector import COCO_LABELS
from bioacoustic.hrtf import SofaHRTF
from bioacoustic.real_sounds import SOUND_FILES
from bioacoustic.semantic_objects import SEMANTIC_AUDIO_LABELS

PROFILES = {"windows": "windows_p10_balanced", "pi4": "raspberry_pi_4"}
REQUIRED_CREDIT = ("source", "creator", "license", "license_url", "sound_kind", "description", "output_sha256")


def mixer_for(profile):
    config = read_config(ROOT / "configs" / (PROFILES[profile] + ".json"))
    settings, filters = config["audio"], config["hrtf"]
    hrtf = SofaHRTF(filters["file"], settings["sample_rate"], filters["elevation_deg"],
                    filters["azimuth_sign"], filters["output_gain"])
    mixer = SpatialAudioMixer(hrtf, max_sources=settings["max_simultaneous_sources"],
                              blocksize=settings["blocksize"], volume=settings["volume"],
                              sound_style=settings["sound_style"], real_sounds_dir=settings["real_sounds_dir"],
                              recording_gain=settings["recording_gain"], recording_mode=settings["recording_mode"])
    return mixer, settings


def accepted_object(label, track_id):
    return SimpleNamespace(track_id=track_id, class_name=label, status="active", confidence=.9,
                           azimuth_deg=-20, elevation_deg=0, distance_band="UNKNOWN",
                           proximity_strength=None)


def verify_catalog(mixer, folder):
    errors = []
    catalog = mixer.sound_library.catalog_metadata
    for label, entry in catalog.items():
        path = folder / "catalog" / entry["filename"]
        info = sf.info(path)
        if not all(entry.get(field) for field in REQUIRED_CREDIT):
            errors.append(f"{label}: thiếu thông tin nguồn")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("output_sha256"):
            errors.append(f"{label}: mã băm tệp khác với thông tin nguồn")
        if info.samplerate != 48000 or info.channels != 1 or info.subtype != "PCM_16":
            errors.append(f"{label}: cần tệp WAV PCM16 mono 48 kHz")
    return errors


def check(profile):
    mixer, settings = mixer_for(profile)
    folder = Path(settings["real_sounds_dir"])
    library = mixer.sound_library
    labels = set(COCO_LABELS)
    if profile == "windows":
        labels.update(SEMANTIC_AUDIO_LABELS)

    checked = {}
    for track, label in enumerate(sorted(labels.intersection(library.available())), start=1):
        mixer.update_scene([accepted_object(label, track)])
        first_block = mixer.render()
        onset = np.flatnonzero(np.max(np.abs(first_block), axis=1) > 1e-6)
        entry = library.catalog_metadata.get(label)
        checked[label] = {
            "file": "catalog/" + entry["filename"] if entry else SOUND_FILES[label],
            "sample_rate": library.target_rate,
            "first_sample_ms": round(1000 * int(onset[0]) / library.target_rate, 3) if onset.size else None,
            "peak_first_block": round(float(np.max(np.abs(first_block))), 7),
            "recording_provenance": entry,
        }
        mixer.render(library.one_shot_length(label))
        mixer.update_scene([])
    absent = sorted(labels - checked.keys())
    failed = [label for label, record in checked.items() if record["first_sample_ms"] is None]
    errors = verify_catalog(mixer, folder)
    return {
        "scope": "Nhãn lớp của bộ nhận diện được đưa trực tiếp vào bộ trộn không gian khi chạy. Không khẳng định đã dùng máy quay, người nghe hoặc phần cứng đích.",
        "profile": profile,
        "detector_labels": len(labels),
        "labels_with_recordings": len(checked),
        "coverage_state": "PASS" if not absent else "FAIL",
        "stereo_mixer_state": "PASS" if not failed and not errors else "FAIL",
        "first_sound_within_block_ms": mixer.blocksize * 1000 / library.target_rate,
        "missing": absent,
        "first_block_failed": failed,
        "catalog_errors": errors,
        "per_class": checked,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    evidence = check(args.profile)
    if args.out:
        args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in evidence.items() if key != "per_class"}, ensure_ascii=False))
    return 0 if evidence["coverage_state"] == evidence["stereo_mixer_state"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

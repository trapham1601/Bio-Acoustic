#!/usr/bin/env bash
# Raspberry Pi OS 64-bit, Pi 4, máy quay UVC qua USB và âm thanh hai kênh qua USB.
set -euo pipefail
mode="${1:-}"
if (( $# > 1 )) || [[ "$mode" != "" && "$mode" != --runtime-only && "$mode" != --check-runtime ]]; then
    printf '%s\n' 'Cách dùng: bash scripts/setup_pi4.sh [--runtime-only | --check-runtime]' >&2
    exit 2
fi
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$task_root"

app_imports='import cv2, h5py, numpy, onnxruntime, scipy.signal, smbus2, sounddevice, soundfile; from PIL import Image, ImageDraw, ImageFont'
piper_imports='import onnxruntime; from piper.config import PiperConfig; from piper.voice import PiperVoice'
if [[ "$mode" == --check-runtime ]]; then
    .venv/bin/python -B -I -c "$app_imports"
    exec .venv-piper/bin/python -B -I -c "$piper_imports"
fi

python3 - <<'PY'
import platform, sys
if sys.platform != 'linux' or platform.machine().lower() not in ('aarch64', 'arm64'):
    raise SystemExit('Thiết lập Pi 4 cần hệ điều hành Linux ARM 64-bit.')
if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise SystemExit('Hãy dùng Python 3.11, 3.12 hoặc 3.13 với gói cài nhị phân ARM64.')
PY
apt=(apt-get)
if (( EUID != 0 )); then
    apt=(sudo apt-get)
fi
"${apt[@]}" update
"${apt[@]}" install --yes python3-venv fonts-dejavu-core libportaudio2 libsndfile1 build-essential pkg-config libasound2-dev v4l-utils i2c-tools alsa-utils

install_runtime_packages() {
    local venv="$1" imports="$2" status
    shift 2
    if [[ ! -x "$venv/bin/python" ]]; then
        python3 -m venv "$venv"
    fi
    local -a pip=("$venv/bin/python" -m pip install --disable-pip-version-check --only-binary=:all:)
    "${pip[@]}" "$@"
    if "$venv/bin/python" -B -I -c "$imports"; then
        "$venv/bin/python" -m pip check
    else
        status=$?
        if (( status == 130 || status == 143 )); then
            return "$status"
        fi
        printf 'Không nạp được các thư viện trong %s. Đang cài lại những gói này.\n' "$venv" >&2
        "${pip[@]}" --force-reinstall "$@"
        "$venv/bin/python" -B -I -c "$imports"
        "$venv/bin/python" -m pip check
    fi
}

install_runtime_packages .venv "$app_imports" -r requirements-pi.txt
install_runtime_packages .venv-piper "$piper_imports" piper-tts==1.8.0
.venv/bin/python -B tools/pi_hardware_preflight.py --system-only
if [[ "$mode" == --runtime-only ]]; then
    printf '%s\n' 'Đã thiết lập xong môi trường Python.'
    exit 0
fi
.venv/bin/python -B tools/install_pi4_launcher.py --unified
.venv/bin/python -B tools/install_pi4_launcher.py
if [[ -f rust/CAI_NUT_MO_RUST_PI4.sh && -f rust/bin/bioacoustic-rust-pi4-aarch64 ]]; then
    bash rust/CAI_NUT_MO_RUST_PI4.sh
    printf '%s\n' 'Rust: mở 00_MO_BIO_ACOUSTIC_RUST_PI4.desktop trong thư mục này.'
fi
printf '%s\n' 'Đã thiết lập xong. Mở 00_MO_BIO_ACOUSTIC_PI4.desktop hoặc chạy bash 00_MO_PI4.sh. Để kiểm tra phần cứng, chạy bash scripts/pi_check.sh --probe --seconds 60.'

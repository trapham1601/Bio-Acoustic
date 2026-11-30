#!/usr/bin/env bash
# Chạy sau khi bật bus I2C 1 trong Raspberry Pi OS và nối dây khi bo mạch đã tắt nguồn.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$task_root"
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Trước tiên hãy chạy bash scripts/setup_pi4.sh.' >&2
    exit 2
fi
if [[ ! -e /dev/i2c-1 ]]; then
    printf '%s\n' 'Bật bus I2C 1 trong Raspberry Pi OS, sau đó chạy lại bước thiết lập tùy chọn này.' >&2
    exit 2
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements-pi-sensors.txt
.venv/bin/python -m pip check
printf '%s\n' 'Đọc thiết bị ngoại vi bằng .venv/bin/python tools/pi_sensor_stream.py --duration 60'

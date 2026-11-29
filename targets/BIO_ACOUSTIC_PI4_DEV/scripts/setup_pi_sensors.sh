#!/usr/bin/env bash
# Run after enabling I2C bus 1 in Raspberry Pi OS and wiring the powered-down board.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$task_root"
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Run bash scripts/setup_pi4.sh first.' >&2
    exit 2
fi
if [[ ! -e /dev/i2c-1 ]]; then
    printf '%s\n' 'Enable I2C bus 1 in Raspberry Pi OS, then rerun this optional setup.' >&2
    exit 2
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements-pi-sensors.txt
.venv/bin/python -m pip check
printf '%s\n' 'Read peripherals with .venv/bin/python tools/pi_sensor_stream.py --duration 60'

#!/usr/bin/env bash
# Kiểm tra môi trường đích mà không cài đặt hoặc thay đổi nó.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$task_root"
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Thiếu .venv. Trước tiên hãy chạy bash scripts/setup_pi4.sh.' >&2
    exit 2
fi
exec .venv/bin/python -B tools/pi_hardware_preflight.py "$@"

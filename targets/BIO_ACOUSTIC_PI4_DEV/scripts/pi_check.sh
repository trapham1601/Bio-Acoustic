#!/usr/bin/env bash
# Inspect the target without installing or changing the environment.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$task_root"
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Missing .venv. Run bash scripts/setup_pi4.sh first.' >&2
    exit 2
fi
exec .venv/bin/python -B tools/pi_hardware_preflight.py "$@"

#!/bin/bash
# Open the Rust and Python selector on Raspberry Pi OS.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$project_dir/scripts/launch_pi4.sh" "$@"

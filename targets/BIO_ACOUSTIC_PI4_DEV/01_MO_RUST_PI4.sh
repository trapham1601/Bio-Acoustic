#!/bin/bash
# BIO-ACOUSTIC Rust dành cho Raspberry Pi OS 64-bit.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$project_dir/rust/MO_RUST_PI4.sh" "$@"

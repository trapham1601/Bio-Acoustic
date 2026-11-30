#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
repo="$(cd -- "$project/../.." && pwd)"
manifest="$repo/rust/Cargo.toml"
binary="$project/rust/bin/bioacoustic-rust-pi4-aarch64"

die() { printf 'Loi: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -m)" == aarch64 || "$(uname -m)" == arm64 ]] || die 'Can chay tren Raspberry Pi OS 64-bit (aarch64).'
[[ -f "$manifest" ]] || die 'Khong tim thay rust/Cargo.toml. Hay clone day du repository Bio-Acoustic, khong chi giai nen rieng thu muc target.'
command -v cargo >/dev/null 2>&1 || die 'Chua cai Rust/Cargo 1.88 tro len. Cai toolchain Rust chinh thuc truoc khi dung script.'
command -v rustc >/dev/null 2>&1 || die 'Khong tim thay rustc.'
command -v pkg-config >/dev/null 2>&1 || die 'Thieu pkg-config; cai bang: sudo apt install build-essential pkg-config libasound2-dev'
pkg-config --exists alsa || die 'Thieu ALSA headers; cai bang: sudo apt install build-essential pkg-config libasound2-dev'

version="$(rustc --version | awk '{print $2}')"
major="${version%%.*}"
minor="${version#*.}"
minor="${minor%%.*}"
(( major > 1 || (major == 1 && minor >= 88) )) || die "Can Rust 1.88 tro len; hien tai la $version."

printf '%s\n' 'Dang bien dich BIO-ACOUSTIC Rust cho Pi 4. Qua trinh co the mat vai phut.'
export CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4
export CARGO_BUILD_JOBS=2
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS='-C target-cpu=cortex-a72'
cargo build --release --locked --manifest-path "$manifest"
built="$repo/rust/target/release/bioacoustic-rust"
[[ -x "$built" ]] || die 'Cargo build khong tao ra binary Pi.'

mkdir -p -- "$(dirname -- "$binary")"
if [[ -f "$binary" ]]; then
    backup="$binary.pre-yamnet.$(date -u +%Y%m%dT%H%M%SZ)"
    cp -a -- "$binary" "$backup"
    printf 'Da sao luu binary cu: %s\n' "$backup"
fi
install -m 0755 -- "$built" "$binary"
"$binary" run --help 2>&1 | grep -q -- '--audio-events' || die 'Binary moi khong co tuy chon audio-events.'
printf 'Da cap nhat Rust Pi. Mo lai nut BIO-ACOUSTIC Rust Pi 4.\n'

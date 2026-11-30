#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
repo="$(cd -- "$project/../.." && pwd)"
manifest="$repo/rust/Cargo.toml"
binary="$project/rust/bin/bioacoustic-rust-pi4-aarch64"

die() { printf 'Lỗi: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -m)" == aarch64 || "$(uname -m)" == arm64 ]] || die 'Hãy chạy trên Raspberry Pi OS 64-bit (aarch64).'
[[ -f "$manifest" ]] || die 'Không tìm thấy rust/Cargo.toml. Hãy sao chép đầy đủ kho mã Bio-Acoustic, không chỉ giải nén riêng thư mục target.'
command -v cargo >/dev/null 2>&1 || die 'Chưa cài Rust/Cargo 1.88 trở lên. Hãy cài bộ công cụ Rust chính thức trước khi dùng tập lệnh.'
command -v rustc >/dev/null 2>&1 || die 'Không tìm thấy rustc.'
command -v pkg-config >/dev/null 2>&1 || die 'Thiếu pkg-config; cài bằng: sudo apt install build-essential pkg-config libasound2-dev'
pkg-config --exists alsa || die 'Thiếu header ALSA; cài bằng: sudo apt install build-essential pkg-config libasound2-dev'

version="$(rustc --version | awk '{print $2}')"
major="${version%%.*}"
minor="${version#*.}"
minor="${minor%%.*}"
(( major > 1 || (major == 1 && minor >= 88) )) || die "Cần Rust 1.88 trở lên; phiên bản hiện tại là $version."

printf '%s\n' 'Đang biên dịch BIO-ACOUSTIC Rust cho Pi 4. Quá trình có thể mất vài phút.'
export CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4
export CARGO_BUILD_JOBS=2
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS='-C target-cpu=cortex-a72'
cargo build --release --locked --manifest-path "$manifest"
built="$repo/rust/target/release/bioacoustic-rust"
[[ -x "$built" ]] || die 'Cargo build không tạo được tệp thực thi cho Pi.'

mkdir -p -- "$(dirname -- "$binary")"
if [[ -f "$binary" ]]; then
    backup="$binary.pre-yamnet.$(date -u +%Y%m%dT%H%M%SZ)"
    cp -a -- "$binary" "$backup"
    printf 'Đã sao lưu tệp chạy cũ: %s\n' "$backup"
fi
install -m 0755 -- "$built" "$binary"
"$binary" run --help 2>&1 | grep -q -- '--audio-events' || die 'Tệp chạy mới không có tùy chọn audio-events.'
printf 'Đã cập nhật Rust Pi. Mở lại nút BIO-ACOUSTIC Rust Pi 4.\n'

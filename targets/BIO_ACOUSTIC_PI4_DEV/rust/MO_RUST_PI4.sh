#!/bin/bash
set -euo pipefail

rust_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
project="$(cd -- "$rust_dir/.." && pwd -P)"
binary="$rust_dir/bin/bioacoustic-rust-pi4-aarch64"
profile="configs/raspberry_pi_4.json"

die() {
    printf '%s\n' "$*" >&2
    exit 2
}

mode="${1:---run}"
case "$mode" in
    --run|--desktop|--check) [[ $# -le 1 ]] || die "Cách dùng: bash rust/MO_RUST_PI4.sh [--check]" ;;
    *) die "Cách dùng: bash rust/MO_RUST_PI4.sh [--check]" ;;
esac

session=
on_exit() {
    local result=$?
    if [[ -n "$session" ]]; then
        if [[ -d "$session/cues" && ! -L "$session/cues" ]]; then
            rm -f -- "$session"/cues/track_*.wav || true
            rmdir -- "$session/cues" 2>/dev/null || true
        fi
        rmdir -- "$session" 2>/dev/null || true
    fi
    if [[ "$mode" == --desktop && "$result" -ne 0 && "$result" -ne 130 && "$result" -ne 143 && -t 0 ]]; then
        read -r -p 'Nhấn Enter để đóng.' unused || true
    fi
}
trap on_exit EXIT

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] ||
    die "Bản Rust Pi cần Raspberry Pi OS 64-bit (Linux AArch64)."
[[ -x "$binary" ]] ||
    die "Thiếu tệp chạy ARM64 hoặc quyền thực thi. Chạy bash rust/CAI_NUT_MO_RUST_PI4.sh."

if [[ "$mode" != --check ]]; then
    board="$(tr -d '\000' 2>/dev/null </proc/device-tree/model || true)"
    memory_kib="$(awk '$1 == "MemTotal:" {print $2; exit}' /proc/meminfo)"
    [[ "$board" == *"Raspberry Pi 4 Model B"* &&
        "$memory_kib" =~ ^[0-9]+$ && "$memory_kib" -ge 3000000 && "$memory_kib" -le 4500000 ]] ||
        die "Cần Raspberry Pi 4 Model B RAM 4 GB để chạy camera thật. Dùng --check để kiểm tra tệp cục bộ."
fi

ort="${ORT_DYLIB_PATH:-}"
if [[ -z "$ort" ]]; then
    for candidate in "$rust_dir/lib/libonnxruntime.so" "$rust_dir/lib/libonnxruntime.so.1.23.2" \
        "$project"/.venv/lib/python*/site-packages/onnxruntime/capi/libonnxruntime.so.1.23.2; do
        if [[ -f "$candidate" ]]; then
            ort="$candidate"
            break
        fi
    done
fi
[[ -f "$ort" && -r "$ort" ]] ||
    die "Thiếu ONNX Runtime ARM64 1.23.2. Cài bộ phụ thuộc Pi hoặc đặt ORT_DYLIB_PATH tới thư viện."

piper="${BIO_RUST_PIPER_EXE:-}"
bundled_piper="$rust_dir/bin/piper-aarch64/piper"
if [[ -z "$piper" && -f "$bundled_piper" ]]; then
    if [[ -x "$bundled_piper" ]] || chmod u+x -- "$bundled_piper"; then
        piper="$bundled_piper"
    else
        printf '%s\n' 'Chưa cấp được quyền chạy Piper. Dùng bộ câu tiếng Việt có sẵn.' >&2
    fi
fi
voice=()
if [[ -n "$piper" ]]; then
    [[ -f "$piper" && -x "$piper" ]] || die "BIO_RUST_PIPER_EXE cần trỏ tới chương trình Piper gốc có quyền thực thi."
    voice=(--piper-exe "$piper")
elif [[ ! -s "$project/assets/piper_phrase_cache/manifest.json" ]]; then
    die "Thiếu bộ câu tiếng Việt hoặc chương trình Piper gốc."
fi

native=("$binary" --project-root "$project" --config "$profile" --ort-lib "$ort")
if [[ "$mode" == --check ]]; then
    links="$(LC_ALL=C ldd "$ort" 2>&1)" || {
        printf '%s\n' "$links" >&2
        die "Không đọc được phụ thuộc của ONNX Runtime."
    }
    if [[ "$links" == *'not found'* ]]; then
        printf '%s\n' "$links" >&2
        die "Thiếu thư viện hệ thống của ONNX Runtime."
    fi
    summary="$("${native[@]}" check)"
    printf '%s\n' "$summary"
    [[ "$summary" == *'"native_vision_supported": true'* ]] ||
        die "Hồ sơ chưa hỗ trợ suy luận native."
    exit 0
fi

state_home="${XDG_STATE_HOME:-$HOME/.local/state}"
if [[ "$state_home" != /* ]]; then
    state_home="$HOME/.local/state"
fi
state="$state_home/bioacoustic-rust/pi4"
umask 077
mkdir -p -- "$state"
exec 9>"$state/launch.lock"
flock -n 9 || die "BIO-ACOUSTIC Rust đang chạy trên Pi."

log="$(mktemp "$state/run-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log")"
session="$(mktemp -d "$state/audio-XXXXXX")"
mic=()
if "$binary" run --help 2>&1 | grep -q -- '--audio-events'; then
    mic=(--audio-events)
    if [[ -n "${BIO_RUST_MIC_DEVICE:-}" ]]; then
        mic+=(--audio-input-device "$BIO_RUST_MIC_DEVICE")
    fi
else
    printf '%s\n' 'Tính năng YAMNet dùng micrô chưa được biên dịch vào tệp chạy Rust Pi này. Chạy bash scripts/build_rust_pi4.sh từ bản sao đầy đủ của dự án để cập nhật.' >&2
fi

printf 'BIO-ACOUSTIC Rust · Pi 4\nNhấn Ctrl+C để dừng.\nNhật ký %s\n' "$log"
printf 'Hiệu năng phần cứng 720p30 chưa được nghiệm thu.\n'
if "${native[@]}" run --camera --seconds "${BIO_RUST_SECONDS:-0}" \
    --audio-device "${BIO_RUST_ALSA_DEVICE:-default}" --cues-dir "$session/cues" \
    "${mic[@]}" "${voice[@]}" 2>&1 | (trap '' INT; exec tee "$log"); then
    exit 0
else
    result=$?
    printf 'Phiên chạy kết thúc với mã %s. Xem %s\n' "$result" "$log" >&2
    exit "$result"
fi


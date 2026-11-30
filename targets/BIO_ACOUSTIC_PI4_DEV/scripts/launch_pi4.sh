#!/usr/bin/env bash
# Trình khởi chạy duy nhất cho hai phiên bản Raspberry Pi 4.
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$project"
desktop=false
mode=
if [[ "${1:-}" == --desktop ]]; then
    desktop=true
    shift
fi

pause_on_failure() {
    local result=$?
    if "$desktop" && (( result != 0 && result != 130 && result != 143 )) && [[ -t 0 ]]; then
        read -r -p 'Nhấn Enter để đóng.' unused || true
    fi
}
trap pause_on_failure EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

exit_if_cancelled() {
    case "$1" in
        130|143) exit "$1" ;;
    esac
}

quiet_ready() {
    local result=0
    "$@" >/dev/null 2>&1 || result=$?
    exit_if_cancelled "$result"
    return "$result"
}

usage() {
    printf '%s\n' 'Cách dùng: bash scripts/launch_pi4.sh [--auto | --rust | --python]'
}
die() {
    printf '%s\n' "$*" >&2
    exit 2
}

if (( $# > 1 )); then
    usage >&2
    exit 2
fi
case "${1:-}" in
    --auto|--rust|--python) mode="${1#--}" ;;
    -h|--help) usage; exit 0 ;;
    '') ;;
    *) usage >&2; exit 2 ;;
esac

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] ||
    die 'Hãy mở bộ cài này trên Raspberry Pi OS 64-bit.'

if [[ -z "$mode" ]]; then
    printf '%s\n' 'BIO-ACOUSTIC · Raspberry Pi 4' \
        '1. Rust' '2. Python' '3. Tự động (Enter)' '0. Thoát'
    while IFS= read -r -p 'Chọn bản chạy: ' choice; do
        case "$choice" in
            1) mode=rust; break ;;
            2) mode=python; break ;;
            3|'') mode=auto; break ;;
            0) exit 0 ;;
            *) printf '%s\n' 'Nhập 1, 2, 3 hoặc 0.' ;;
        esac
    done
    [[ -n "$mode" ]] || exit 0
fi

state_home="${XDG_STATE_HOME:-$HOME/.local/state}"
[[ "$state_home" == /* ]] || state_home="$HOME/.local/state"
state="$state_home/bioacoustic/pi4"
umask 077
mkdir -p -- "$state"
exec 8>"$state/start.lock"
flock -n 8 || die 'BIO-ACOUSTIC đang cài hoặc đang chạy từ nút này.'

binary="$project/rust/bin/bioacoustic-rust-pi4-aarch64"

system_libraries() {
    if command -v ldconfig >/dev/null 2>&1; then
        ldconfig -p
    else
        /sbin/ldconfig -p
    fi
}

has_library() {
    local library="$1" cache="$2"
    awk -v soname="$library" '$1 == soname { found = 1 } END { exit !found }' <<< "$cache"
}

rust_files_ready() {
    [[ -f "$binary" ]] || {
        printf '%s\n' 'Thiếu tệp chạy Rust ARM64 trong bộ cài.' >&2
        return 1
    }
}

rust_ready() {
    local libraries
    rust_files_ready || return
    if [[ ! -x "$binary" ]]; then
        chmod u+x -- "$binary" || return
    fi
    libraries="$(system_libraries)" || return
    if ! has_library libasound.so.2 "$libraries"; then
        printf '%s\n' 'Thiếu thư viện ALSA libasound.so.2.' >&2
        return 1
    fi
    bash rust/MO_RUST_PI4.sh --check
}

prepare_rust() {
    local libraries
    local -a packages=() apt=(apt-get)
    rust_files_ready || return
    libraries="$(system_libraries)" || return
    has_library libasound.so.2 "$libraries" || packages+=(alsa-utils)
    has_library libstdc++.so.6 "$libraries" || packages+=(libstdc++6)
    has_library libgcc_s.so.1 "$libraries" || packages+=(libgcc-s1)
    if (( ${#packages[@]} )); then
        if (( EUID != 0 )); then
            apt=(sudo apt-get)
        fi
        printf 'Đang cài phụ thuộc Rust: %s\n' "${packages[*]}"
        "${apt[@]}" update || return
        "${apt[@]}" install --yes "${packages[@]}" || return
    fi
    rust_ready
}

python_ready() {
    local libraries
    [[ -x .venv/bin/python && -x .venv-piper/bin/python ]] || return 1
    libraries="$(system_libraries)" || return
    has_library libportaudio.so.2 "$libraries" && has_library libsndfile.so.1 "$libraries" || return 1
    bash scripts/setup_pi4.sh --check-runtime
}

prepare_python() {
    printf '%s\n' 'Đang cài phụ thuộc Python và Piper.'
    bash scripts/setup_pi4.sh --runtime-only || return
    python_ready
}

case "$mode" in
    rust)
        quiet_ready rust_ready || prepare_rust || {
            exit_if_cancelled "$?"
            die 'Bản Rust chưa sẵn sàng. Xem lỗi cài đặt bên trên.'
        }
        ;;
    python)
        quiet_ready python_ready || prepare_python || {
            exit_if_cancelled "$?"
            die 'Bản Python chưa sẵn sàng. Xem lỗi cài đặt bên trên.'
        }
        ;;
    auto)
        if quiet_ready rust_ready; then
            mode=rust
        elif quiet_ready python_ready; then
            mode=python
        elif prepare_rust; then
            mode=rust
        else
            exit_if_cancelled "$?"
            printf '%s\n' 'Rust chưa sẵn sàng. Đang chuẩn bị bản Python.' >&2
            prepare_python || {
                exit_if_cancelled "$?"
                die 'Chưa cài được bản Rust hoặc Python. Xem lỗi bên trên.'
            }
            mode=python
        fi
        ;;
esac

if command -v python3 >/dev/null 2>&1; then
    if ! python3 -B tools/install_pi4_launcher.py --unified; then
        printf '%s\n' 'Chưa đăng ký được mục menu. Vẫn có thể mở từ thư mục bộ cài.' >&2
    fi
fi

if [[ "$mode" == rust ]]; then
    printf '%s\n' 'Đang mở BIO-ACOUSTIC Rust. Nhấn Ctrl+C để dừng.'
    bash rust/MO_RUST_PI4.sh --run
else
    printf '%s\n' 'Đang mở BIO-ACOUSTIC Python. Nhấn Ctrl+C để dừng.'
    bash scripts/start_pi4.sh
fi

#!/bin/bash
set -euo pipefail

rust_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
project_dir="$(cd -- "$rust_dir/.." && pwd -P)"
binary="$rust_dir/bin/bioacoustic-rust-pi4-aarch64"
start="$rust_dir/MO_RUST_PI4.sh"
marker="X-BIOACOUSTIC-RustPi4=true"

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    printf '%s\n' 'Hãy cài nút mở trên Raspberry Pi OS 64-bit.' >&2
    exit 2
}
[[ -f "$binary" && -f "$start" ]] || {
    printf '%s\n' 'Thiếu tệp chạy Rust ARM64 hoặc trình khởi động.' >&2
    exit 2
}

# Thoát ký tự cho từng lớp của chuỗi freedesktop Exec trong một lượt.
quote_exec() {
    local argument="$1" character
    printf '"'
    while [[ -n "$argument" ]]; do
        character="${argument:0:1}"
        argument="${argument:1}"
        case "$character" in
            [\\\"\$]|$'\x60') printf '\\\\%s' "$character" ;;
            %) printf '%%%%' ;;
            $'\t') printf '\\t' ;;
            $'\n') printf '\\n' ;;
            $'\r') printf '\\r' ;;
            *) printf '%s' "$character" ;;
        esac
    done
    printf '"'
}

command="/bin/bash $(quote_exec "$start") --desktop"
write_entry() {
    local entry="$1" mode="$2" temporary
    if [[ -L "$entry" || ( -e "$entry" && ! -f "$entry" ) ]] ||
        { [[ -f "$entry" ]] && ! grep -Fxq -- "$marker" "$entry"; }; then
        printf 'Đã có tệp khác tại %s\n' "$entry" >&2
        return 2
    fi
    temporary="$(mktemp "${entry}.XXXXXX")"
    if ! printf '%s\n' '[Desktop Entry]' 'Type=Application' \
        'Name=BIO-ACOUSTIC Rust Pi 4' 'Name[vi]=Mở BIO-ACOUSTIC Rust Pi 4' \
        'Icon=audio-headphones' 'Terminal=true' 'Categories=Utility;' \
        "Exec=$command" "$marker" >"$temporary" ||
        ! chmod "$mode" "$temporary" || ! mv -fT -- "$temporary" "$entry"; then
        rm -f -- "$temporary"
        return 2
    fi
}

chmod u+x -- "$binary" "$start"
project_entry="$project_dir/00_MO_BIO_ACOUSTIC_RUST_PI4.desktop"
write_entry "$project_entry" 755
printf 'Nút mở trong dự án %s\n' "$project_entry"

if [[ $(id -u) != 0 ]]; then
    data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
    if [[ "$data_home" != /* ]]; then
        data_home="$HOME/.local/share"
    fi
    mkdir -p -- "$data_home/applications"
    write_entry "$data_home/applications/bio-acoustic-rust-pi4.desktop" 644
    printf '%s\n' 'Menu Ứng dụng → BIO-ACOUSTIC Rust Pi 4'
fi
printf '%s\n' 'Nếu chuyển thư mục dự án, chạy lại tệp cài nút mở tại vị trí mới.'


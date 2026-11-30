"""Cài trình khởi chạy Pi gốc trong dự án và trong menu ứng dụng."""
import argparse
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
FILENAME = "bio-acoustic-pi4.desktop"
PROJECT_FILENAME = "00_MO_BIO_ACOUSTIC.desktop"
UNIFIED_FILENAME = "bio-acoustic-pi4-unified.desktop"
UNIFIED_PROJECT_FILENAME = "00_MO_BIO_ACOUSTIC_PI4.desktop"
MANAGED = "X-BIOACOUSTIC-Managed=true"


def quote_exec(argument):
    """Trích dẫn đối số Exec trước khi thoát ký tự chuỗi mục ứng dụng."""
    escaped = "".join("\\" + char if char in '"`$\\' else char for char in argument)
    escaped = escaped.replace("%", "%%").replace("\\", "\\\\")
    escaped = escaped.replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")
    return f'"{escaped}"'


def launch_command(project_root, *, unified=False):
    script = "launch_pi4.sh" if unified else "start_pi4.sh"
    start = project_root.resolve() / "scripts" / script
    if not start.is_file():
        raise FileNotFoundError(f"Thiếu trình khởi chạy Pi: {start}")
    option = " --desktop" if unified else ""
    return f"/bin/bash {quote_exec(str(start))}{option}"


def write_entry(entry, command, label, *, executable=False):
    content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={label}\n"
        "Comment=Mở BIO-ACOUSTIC trên Raspberry Pi 4\n"
        "Icon=audio-headphones\n"
        "Terminal=true\n"
        "Categories=Utility;\n"
        f"Exec={command}\n"
        f"{MANAGED}\n"
    )
    if entry.is_symlink():
        raise FileExistsError(f"Từ chối thay thế liên kết tượng trưng: {entry}")
    if entry.exists():
        previous = entry.read_text(encoding="utf-8")
        if previous == content:
            if executable and os.name == "posix":
                mode = stat.S_IMODE(entry.stat().st_mode)
                if not mode & stat.S_IXUSR:
                    entry.chmod(mode | stat.S_IXUSR)
            return entry
        if MANAGED not in previous.splitlines():
            raise FileExistsError(f"Mục ứng dụng đã tồn tại: {entry}")
    entry.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                            dir=entry.parent, prefix=".bio-acoustic-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        if executable and os.name == "posix":
            temporary.chmod(0o755)
        temporary.replace(entry)
    finally:
        temporary.unlink(missing_ok=True)
    return entry


def install_project_launcher(project_root):
    entry = project_root.resolve() / PROJECT_FILENAME
    return write_entry(entry, launch_command(project_root), "Mở BIO-ACOUSTIC", executable=True)


def make_unified_launcher_executable(project_root):
    entry = project_root.resolve() / UNIFIED_PROJECT_FILENAME
    if entry.is_symlink() or not entry.is_file():
        raise FileNotFoundError(f"Trình khởi chạy Pi đi kèm bị thiếu hoặc không hợp lệ: {entry}")
    if os.name == "posix":
        mode = stat.S_IMODE(entry.stat().st_mode)
        if not mode & stat.S_IXUSR:
            entry.chmod(mode | stat.S_IXUSR)
    return entry


def install_launcher(project_root, *, unified=False):
    data_home = Path(os.environ.get("XDG_DATA_HOME", ""))
    if not data_home.is_absolute():
        data_home = Path.home() / ".local" / "share"
    filename = UNIFIED_FILENAME if unified else FILENAME
    label = "BIO-ACOUSTIC Pi 4" if unified else "BIO-ACOUSTIC"
    entry = data_home / "applications" / filename
    return write_entry(entry, launch_command(project_root, unified=unified), label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unified", action="store_true", help="cài trình chọn phiên bản Rust hoặc Python")
    args = parser.parse_args()
    try:
        if args.unified:
            project_entry = make_unified_launcher_executable(ROOT)
        else:
            project_entry = install_project_launcher(ROOT)
        print(f"Mở {project_entry.name} trong thư mục dự án.")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            print("Để thêm BIO-ACOUSTIC vào menu, hãy chạy công cụ hỗ trợ này bằng tài khoản máy tính để bàn của bạn.")
            return 0
        menu_entry = install_launcher(ROOT, unified=args.unified)
    except (OSError, ValueError) as exc:
        print(f"Không thể cài trình khởi chạy BIO-ACOUSTIC: {exc}")
        return 1
    print(f"Bạn cũng có thể mở BIO-ACOUSTIC từ menu ứng dụng ({menu_entry}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

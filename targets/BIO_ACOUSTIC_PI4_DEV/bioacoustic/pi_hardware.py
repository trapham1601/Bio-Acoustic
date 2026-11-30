"""Nhận diện dấu hiệu thiết bị QEMU đã biết trong sysfs của Linux."""

from pathlib import Path


def read_pi_emulation_indicators(sysfs_root=Path("/sys")):
    """Trả về các dấu hiệu xác nhận. Danh sách rỗng không chứng minh có phần cứng thực."""
    matches = []
    sources = (
        ("bus/usb/devices/*/manufacturer", "QEMU"),
        ("bus/mmc/devices/*/name", "QEMU!"),
    )
    for pattern, marker in sources:
        for path in sorted(sysfs_root.glob(pattern)):
            try:
                value = path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if value == marker:
                matches.append(f"{path.relative_to(sysfs_root).as_posix()}: {value}")
    return matches

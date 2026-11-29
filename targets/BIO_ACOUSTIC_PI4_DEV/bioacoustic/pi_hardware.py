"""Identify known QEMU device signatures in Linux sysfs."""

from pathlib import Path


def read_pi_emulation_indicators(sysfs_root=Path("/sys")):
    """Return positive markers. An empty list gives no guarantee of physical hardware."""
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

"""Đường dẫn chẩn đoán mặc định nằm ngoài thư mục cài ứng dụng Pi."""

import os
from pathlib import Path


def pi_report_path(filename: str) -> Path:
    override = os.environ.get("BIO_ACOUSTIC_REPORT_DIR")
    if override:
        return Path(override).expanduser() / filename
    state = Path(os.environ.get("XDG_STATE_HOME", ""))
    if not state.is_absolute():
        state = Path.home() / ".local" / "state"
    return state / "bioacoustic" / "pi4" / "reports" / filename

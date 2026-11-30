from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=1)
def _font_path():
    configured = os.environ.get("BIOACOUSTIC_FONT")
    candidates = [Path(configured)] if configured else []
    if os.name == "nt":
        font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        candidates.extend(font_dir / name for name in
                          ("segoeui.ttf", "arial.ttf", "tahoma.ttf", "calibri.ttf"))
    else:
        candidates.extend(Path(name) for name in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ))
        for root in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")):
            if root.is_dir():
                candidates.extend(root.rglob("DejaVuSans.ttf"))
                candidates.extend(root.rglob("NotoSans-Regular.ttf"))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "Không tìm thấy phông chữ Unicode hỗ trợ tiếng Việt. "
        "Trên Raspberry Pi, chạy scripts/setup_pi4.sh để cài DejaVu Sans."
    )


@lru_cache(maxsize=24)
def _font(size):
    return ImageFont.truetype(_font_path(), size=size)


def put_unicode_text(image_bgr, text, origin, font_scale=0.5,
                     color_bgr=(255, 255, 255), thickness=1, align="left"):
    """Vẽ chữ Unicode lên ảnh BGR; tọa độ y là đường chân chữ như OpenCV."""
    if not text:
        return image_bgr
    text = str(text)
    size = max(11, int(round(27 * float(font_scale))))
    stroke = max(1, (int(thickness) + 1) // 2)
    font = _font(size)
    bbox = font.getbbox(text, stroke_width=stroke)
    x, baseline = (int(origin[0]), int(origin[1]))
    if align == "right":
        draw_x = x - bbox[2]
    elif align == "center":
        draw_x = x - (bbox[0] + bbox[2]) // 2
    else:
        draw_x = x - bbox[0]
    draw_y = baseline - bbox[3]
    left = max(0, draw_x + bbox[0] - 2)
    top = max(0, draw_y + bbox[1] - 2)
    right = min(image_bgr.shape[1], draw_x + bbox[2] + 2)
    bottom = min(image_bgr.shape[0], draw_y + bbox[3] + 2)
    if right <= left or bottom <= top:
        return image_bgr
    roi = image_bgr[top:bottom, left:right]
    canvas = Image.fromarray(roi[:, :, ::-1].copy())
    rgb = tuple(int(channel) for channel in color_bgr[::-1])
    ImageDraw.Draw(canvas).text(
        (draw_x - left, draw_y - top), text, font=font, fill=rgb,
        stroke_width=stroke, stroke_fill=(0, 0, 0),
    )
    roi[:] = np.asarray(canvas)[:, :, ::-1]
    return image_bgr

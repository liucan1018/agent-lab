from __future__ import annotations

import base64
import hashlib
import io
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

_MIME_TO_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
}


def _image_asset_path(base_dir: Path, asset_path: str) -> Path:
    relative = Path(asset_path)
    if relative.anchor:
        raise ValueError("Session image path must be relative")
    base = base_dir.resolve()
    image_dir = base / "images"
    resolved = (base / relative).resolve()
    if resolved == image_dir or not resolved.is_relative_to(image_dir):
        raise ValueError("Session image path must resolve inside the images directory")
    return resolved


def save_image_asset(base_dir: Path, data_base64: str, mime_type: str) -> dict[str, Any]:
    """将 Base64 图片二进制资产溢出落盘至 <base_dir>/images/<sha256>.<ext>。

    内容寻址（Content-Addressed）：以 SHA-256 命名，天然去重、防篡改。
    """
    if data_base64.startswith("data:"):
        header, separator, data_base64 = data_base64.partition(",")
        if not separator or not header.lower().endswith(";base64"):
            raise ValueError("Expected a base64 image data URL")
    raw_bytes = base64.b64decode(data_base64)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    normalized_mime = mime_type.lower().split(";")[0].strip()
    ext = _MIME_TO_EXT.get(normalized_mime, ".png")

    asset_rel_path = f"images/{sha256}{ext}"
    asset_file = _image_asset_path(base_dir, asset_rel_path)
    asset_file.parent.mkdir(parents=True, exist_ok=True)

    if not asset_file.exists():
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=asset_file.parent, delete=False) as temp:
                temp_path = Path(temp.name)
                temp.write(raw_bytes)
            temp_path.replace(asset_file)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    width = 0
    height = 0
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
    except Exception:
        pass

    return {
        "type": "image",
        "asset_path": asset_rel_path,
        "sha256": sha256,
        "mime_type": normalized_mime,
        "width": width,
        "height": height,
        "size_bytes": len(raw_bytes),
    }


def load_image_asset(base_dir: Path, asset_path: str) -> str:
    """从磁盘文件加载图片资产并转回 Base64 字符串（供大模型 Provider 请求组装）。"""
    raw_bytes = _image_asset_path(base_dir, asset_path).read_bytes()
    return base64.b64encode(raw_bytes).decode("ascii")

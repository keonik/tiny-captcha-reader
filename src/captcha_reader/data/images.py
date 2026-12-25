"""Decoding rules shared by validation and preprocessing."""

import hashlib
import io
from pathlib import Path

from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_PALETTE = 3


class ImageError(ValueError):
    pass


def open_rgb(path: Path) -> Image.Image:
    """Decode a supported PNG or JPEG to RGB. Alpha is dropped, not composited."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError as error:
        raise ImageError("missing file") from error
    except OSError as error:
        raise ImageError(f"cannot read: {error.strerror}") from error
    if data.startswith(PNG_SIGNATURE) and len(data) > 25:
        depth, colour_type = data[24], data[25]
        if colour_type == PNG_PALETTE:
            raise ImageError("unsupported PNG kind: palette")
        if depth != 8:
            raise ImageError(f"unsupported PNG kind: {depth}-bit")
    try:
        image = Image.open(io.BytesIO(data), formats=("PNG", "JPEG"))
        image.load()
    except Exception as error:  # Pillow raises many types for damaged input
        raise ImageError(f"undecodable image: {error}") from error
    if image.mode not in ("L", "LA", "RGB", "RGBA"):
        raise ImageError(f"unsupported image mode {image.mode}")
    return image.convert("RGB")


def pixel_hash(image: Image.Image) -> str:
    """Hash of the decoded pixels, so re-encoding an image does not change it."""
    digest = hashlib.sha256(f"{image.width}x{image.height}:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def manifest_hash(rows: list[tuple[str, str, str]]) -> str:
    """Hash of (path, label, pixel hash) rows in file order."""
    digest = hashlib.sha256()
    for path, label, pixels in rows:
        digest.update(f"{path}\t{label}\t{pixels}\n".encode())
    return digest.hexdigest()

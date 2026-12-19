"""Finding media files, reading timestamps and grouping photo bursts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mts", ".m4v", ".mkv", ".wmv", ".3gp"}


@dataclass
class MediaItem:
    path: Path
    kind: str  # "image" or "video"
    timestamp: datetime | None = None
    burst_id: int | None = None


@dataclass
class Burst:
    id: int
    items: list[MediaItem] = field(default_factory=list)


def find_media(root: Path, skip: Path | None = None) -> list[MediaItem]:
    """Walk ``root`` and return every image and video, sorted by path."""
    found: list[MediaItem] = []
    skip = skip.resolve() if skip else None
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if skip is not None:
            dirnames[:] = [d for d in dirnames if (here / d).resolve() != skip]
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if name.startswith("."):
                continue
            ext = Path(name).suffix.lower()
            if ext in IMAGE_EXTS:
                found.append(MediaItem(here / name, "image"))
            elif ext in VIDEO_EXTS:
                found.append(MediaItem(here / name, "video"))
    found.sort(key=lambda m: str(m.path))
    return found


def read_timestamp(item: MediaItem) -> datetime | None:
    """EXIF DateTimeOriginal for photos, falling back to file mtime."""
    if item.kind == "image":
        try:
            from PIL import Image

            with Image.open(item.path) as img:
                exif = img.getexif()
                raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
                if raw:
                    return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
        except Exception:
            pass
    try:
        return datetime.fromtimestamp(item.path.stat().st_mtime)
    except OSError:
        return None


def group_bursts(images: list[MediaItem], max_gap_s: float = 10.0) -> list[Burst]:
    """Group photos from the same folder taken within ``max_gap_s`` of each other.

    Camera traps usually fire a burst of 3-10 photos per trigger. Comparing the
    frames of a burst against each other is what lets the motion detector tell
    an animal walking through from a static, empty scene.
    """
    by_dir: dict[Path, list[MediaItem]] = {}
    for item in images:
        if item.timestamp is None:
            item.timestamp = read_timestamp(item)
        by_dir.setdefault(item.path.parent, []).append(item)

    bursts: list[Burst] = []
    for _, items in sorted(by_dir.items(), key=lambda kv: str(kv[0])):
        items.sort(key=lambda m: (m.timestamp or datetime.min, str(m.path)))
        current: Burst | None = None
        last: datetime | None = None
        for item in items:
            ts = item.timestamp
            new = (
                current is None
                or ts is None
                or last is None
                or (ts - last).total_seconds() > max_gap_s
            )
            if new:
                current = Burst(id=len(bursts) + 1)
                bursts.append(current)
            item.burst_id = current.id
            current.items.append(item)
            last = ts
    return bursts

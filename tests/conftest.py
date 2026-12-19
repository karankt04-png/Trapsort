"""Synthetic camera trap footage for tests."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

W, H = 640, 360


def scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 140, size=(H // 8, W // 8), dtype=np.uint8)
    base = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def frame(bg: np.ndarray, rng, t: int, animal_x: int | None = None, gain: float = 1.0) -> np.ndarray:
    f = bg.astype(np.float32) * gain
    f += rng.normal(0, 4, f.shape)  # sensor noise
    f = np.clip(f, 0, 255).astype(np.uint8)
    # A few grass blades flickering.
    for gx in (50, 420, 600):
        cv2.line(f, (gx, H - 30), (gx + int(4 * np.sin(t)), H - 70), (90, 110, 90), 1)
    if animal_x is not None:
        cv2.ellipse(f, (animal_x, 210), (70, 40), 0, 0, 360, (25, 20, 15), -1)
        cv2.circle(f, (animal_x + 70, 185), 22, (25, 20, 15), -1)
    # Burned-in info bar with a changing timestamp, like real traps.
    cv2.rectangle(f, (0, H - 18), (W, H), (0, 0, 0), -1)
    cv2.putText(f, f"2026-12-19 06:{t:02d}:00 21C", (10, H - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return f


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()


def write_jpg(path: Path, img: np.ndarray, when: datetime) -> None:
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    exif = Image.Exif()
    exif[306] = when.strftime("%Y:%m:%d %H:%M:%S")
    pil.save(path, quality=90, exif=exif)


@pytest.fixture(scope="session")
def footage(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("card")
    rng = np.random.default_rng(1)
    bg = scene()
    (root / "DCIM" / "100MEDIA").mkdir(parents=True)
    vids = root / "DCIM" / "100MEDIA"

    # Empty trigger: wind in the grass and the sun going behind a cloud.
    write_video(vids / "EMPTY01.MP4", [frame(bg, rng, t, gain=1.0 - 0.01 * t) for t in range(30)])
    # Animal walks across the frame.
    write_video(vids / "ANIMAL01.MP4", [frame(bg, rng, t, animal_x=40 + 18 * t) for t in range(30)])

    photos = root / "DCIM" / "101MEDIA"
    photos.mkdir()
    t0 = datetime(2026, 12, 19, 6, 0, 0)
    # Empty burst of 3 at 06:00 with an exposure change.
    for i in range(3):
        write_jpg(photos / f"IMG_{i + 1:04d}.JPG", frame(bg, rng, i, gain=1.0 + 0.05 * i), t0 + timedelta(seconds=i))
    # Animal burst of 3 at 07:00.
    t1 = t0 + timedelta(hours=1)
    for i in range(3):
        write_jpg(photos / f"IMG_{i + 4:04d}.JPG", frame(bg, rng, i, animal_x=150 + 150 * i), t1 + timedelta(seconds=i))
    # A lone photo at 09:00.
    write_jpg(photos / "IMG_0007.JPG", frame(bg, rng, 0), t0 + timedelta(hours=3))
    return root

"""Fast, offline motion detector for camera trap footage.

No model download and no GPU needed. It works on what camera trappers already
know: an empty trigger is usually a static scene with some swaying grass or a
change of light, while an animal is a solid blob that is present in several
frames.

For each clip (or photo burst) we:
1. downscale and blur every frame, and normalise its brightness so light
   changes and IR exposure shifts don't count as motion;
2. build a background from the median of the frames;
3. find foreground blobs in each frame;
4. call it motion when a blob large enough shows up in at least
   ``min_frames`` frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WORK_WIDTH = 320


@dataclass
class MotionSettings:
    # Smallest blob that counts, as a fraction of the frame area.
    min_area: float = 0.004
    # Per-pixel difference (0-255) that counts as changed.
    diff_threshold: int = 28
    # Number of frames a blob must appear in.
    min_frames: int = 2
    # Frames to sample from a video.
    video_samples: int = 24


@dataclass
class MotionResult:
    score: float  # largest persistent blob, as a fraction of the frame
    frames_with_motion: int
    frames_checked: int
    motion: bool


def _prep(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape[:2]
    if w > WORK_WIDTH:
        frame = cv2.resize(frame, (WORK_WIDTH, int(h * WORK_WIDTH / w)), interpolation=cv2.INTER_AREA)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    return frame


def _crop_info_bars(frame: np.ndarray) -> np.ndarray:
    """Drop the top and bottom 6% where most traps burn in date/temp/moon bars."""
    h = frame.shape[0]
    cut = int(h * 0.06)
    return frame[cut : h - cut] if h > 4 * cut and cut > 0 else frame


def analyse_frames(frames: list[np.ndarray], settings: MotionSettings | None = None) -> MotionResult:
    s = settings or MotionSettings()
    prepped = [_crop_info_bars(_prep(f)) for f in frames if f is not None]
    if len(prepped) < 2:
        return MotionResult(0.0, 0, len(prepped), False)

    shape = prepped[0].shape
    prepped = [p if p.shape == shape else cv2.resize(p, (shape[1], shape[0])) for p in prepped]
    stack = np.stack(prepped).astype(np.int16)
    # Brightness normalisation: shift every frame to the stack's median level.
    levels = np.median(stack.reshape(len(stack), -1), axis=1)
    stack = stack - (levels - np.median(levels))[:, None, None].astype(np.int16)

    if len(stack) == 2:
        backgrounds = [stack[1], stack[0]]
    else:
        bg = np.median(stack, axis=0).astype(np.int16)
        backgrounds = [bg] * len(stack)

    area = shape[0] * shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    per_frame: list[float] = []
    for frame, bg in zip(stack, backgrounds):
        diff = np.abs(frame - bg).astype(np.uint8)
        mask = (diff > s.diff_threshold).astype(np.uint8) * 255
        # Opening removes speckle (sensor noise, rain, fluttering leaves).
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        biggest = stats[1:, cv2.CC_STAT_AREA].max() if n > 1 else 0
        per_frame.append(float(biggest) / area)

    hits = [a for a in per_frame if a >= s.min_area]
    # Score = the min_frames-th largest blob, so one flash frame can't win.
    ranked = sorted(per_frame, reverse=True)
    k = min(s.min_frames, len(ranked)) - 1
    score = ranked[k]
    return MotionResult(
        score=round(score, 5),
        frames_with_motion=len(hits),
        frames_checked=len(stack),
        motion=len(hits) >= min(s.min_frames, len(stack)),
    )


def sample_video(path: Path, samples: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    if total > 0:
        idxs = np.linspace(0, max(total - 1, 0), num=min(samples, total)).astype(int)
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(_prep(frame))
    if len(frames) < 2:
        # Some trap codecs report no frame count or can't seek: read through.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        allf = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            allf.append(_prep(frame))
        if allf:
            idxs = np.linspace(0, len(allf) - 1, num=min(samples, len(allf))).astype(int)
            frames = [allf[i] for i in idxs]
    cap.release()
    return frames


def analyse_video(path: Path, settings: MotionSettings | None = None) -> MotionResult:
    s = settings or MotionSettings()
    return analyse_frames(sample_video(path, s.video_samples), s)


def load_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def analyse_burst(paths: list[Path], settings: MotionSettings | None = None) -> MotionResult:
    return analyse_frames([load_image(p) for p in paths], settings)

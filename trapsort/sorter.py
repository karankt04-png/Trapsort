"""Run a detector over a folder and sort the results."""

from __future__ import annotations

import csv
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Iterable

from .media import MediaItem, find_media, group_bursts
from .motion import MotionSettings, analyse_burst, analyse_video

REPORT_NAME = "trapsort_report.csv"


@dataclass
class Row:
    path: Path
    kind: str
    label: str
    score: float
    detector: str
    burst: int | None = None
    timestamp: str = ""
    note: str = ""
    dest: Path | None = None


# --- motion detector -------------------------------------------------------

def _video_job(args: tuple[Path, MotionSettings]) -> tuple[Path, str, float, str]:
    path, settings = args
    try:
        r = analyse_video(path, settings)
    except Exception as exc:  # unreadable/corrupt clip
        return path, "error", 0.0, str(exc)
    if r.frames_checked < 2:
        return path, "review", 0.0, "too few readable frames"
    return path, ("motion" if r.motion else "empty"), r.score, f"{r.frames_with_motion}/{r.frames_checked} frames"


def _burst_job(args: tuple[list[Path], MotionSettings]) -> tuple[list[Path], str, float, str]:
    paths, settings = args
    if len(paths) < 2:
        return paths, "review", 0.0, "single photo: no burst to compare"
    try:
        r = analyse_burst(paths, settings)
    except Exception as exc:
        return paths, "error", 0.0, str(exc)
    return paths, ("motion" if r.motion else "empty"), r.score, f"{r.frames_with_motion}/{r.frames_checked} frames"


def run_motion(
    items: list[MediaItem],
    settings: MotionSettings,
    burst_gap: float,
    workers: int,
    progress: Callable[[int, int], None] | None = None,
) -> list[Row]:
    videos = [i for i in items if i.kind == "video"]
    images = [i for i in items if i.kind == "image"]
    bursts = group_bursts(images, burst_gap)
    by_path = {i.path: i for i in items}

    jobs_v = [(v.path, settings) for v in videos]
    jobs_b = [([i.path for i in b.items], settings) for b in bursts]
    total = len(jobs_v) + len(jobs_b)
    rows: list[Row] = []
    done = 0

    def _results() -> Iterable[tuple]:
        if workers > 1 and total > 1:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                yield from pool.map(_video_job, jobs_v)
                yield from pool.map(_burst_job, jobs_b)
        else:
            yield from map(_video_job, jobs_v)
            yield from map(_burst_job, jobs_b)

    for res in _results():
        paths, label, score, note = res
        for p in paths if isinstance(paths, list) else [paths]:
            item = by_path[p]
            rows.append(Row(p, item.kind, label, score, "motion", item.burst_id,
                            item.timestamp.isoformat(sep=" ") if item.timestamp else "", note))
        done += 1
        if progress:
            progress(done, total)
    return rows


# --- AI detector -------------------------------------------------------------

def run_ai(
    items: list[MediaItem],
    model: str,
    threshold: float,
    force_cpu: bool,
    progress: Callable[[int, int], None] | None = None,
) -> list[Row]:
    from .ai import MegaDetector

    md = MegaDetector(model=model, threshold=threshold, force_cpu=force_cpu)
    rows: list[Row] = []
    for n, item in enumerate(items, 1):
        try:
            r = md.classify_video(item.path) if item.kind == "video" else md.classify_image(item.path)
            note = ", ".join(f"{k}:{v}" for k, v in sorted(r.counts.items()))
            rows.append(Row(item.path, item.kind, r.label, r.confidence, "megadetector", note=note))
        except Exception as exc:
            rows.append(Row(item.path, item.kind, "error", 0.0, "megadetector", note=str(exc)))
        if progress:
            progress(n, len(items))
    return rows


# --- output ------------------------------------------------------------------

def _unique(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem, suffix, n = dest.stem, dest.suffix, 1
    while True:
        cand = dest.with_name(f"{stem}_{n}{suffix}")
        if not cand.exists():
            return cand
        n += 1


def place_files(rows: list[Row], src_root: Path, out_root: Path, mode: str) -> None:
    """Copy, move or link each file to ``out_root/<label>/<relative path>``."""
    if mode == "none":
        return
    for row in rows:
        rel = row.path.relative_to(src_root)
        dest = _unique(out_root / row.label / rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(row.path, dest)
        elif mode == "move":
            shutil.move(str(row.path), dest)
        elif mode == "link":
            try:
                os.link(row.path, dest)
            except OSError:  # different drive: fall back to a symlink
                os.symlink(row.path.resolve(), dest)
        else:
            raise ValueError(f"unknown mode: {mode}")
        row.dest = dest


def write_report(rows: list[Row], src_root: Path, report: Path) -> None:
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "type", "label", "score", "detector", "burst", "timestamp", "note", "sorted_to"])
        for r in sorted(rows, key=lambda r: str(r.path)):
            w.writerow([
                r.path.relative_to(src_root).as_posix(), r.kind, r.label, r.score, r.detector,
                r.burst if r.burst is not None else "", r.timestamp, r.note,
                str(r.dest) if r.dest else "",
            ])


def scan(src: Path, out: Path | None) -> list[MediaItem]:
    return find_media(src, skip=out)

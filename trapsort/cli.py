"""Command line interface: ``trapsort SOURCE [-o OUT]``."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

from . import __version__
from .motion import MotionSettings
from .sorter import REPORT_NAME, place_files, run_ai, run_motion, scan, write_report

SENSITIVITY = {
    # min blob area, pixel diff threshold, frames needed
    "low": (0.010, 35, 3),
    "normal": (0.004, 28, 2),
    "high": (0.0015, 20, 2),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trapsort",
        description="Sort camera trap photos and videos: keep the clips with animals, "
        "set aside the empty triggers.",
    )
    p.add_argument("source", type=Path, help="folder of camera trap footage (searched recursively)")
    p.add_argument("-o", "--out", type=Path, help="where to put sorted folders (default: SOURCE_sorted)")
    p.add_argument("-d", "--detector", choices=["motion", "ai"], default="motion",
                   help="motion: fast, offline, no model (default). "
                        "ai: MegaDetector, labels animal/person/vehicle (pip install 'trapsort[ai]')")
    p.add_argument("-m", "--mode", choices=["copy", "move", "link", "none"], default="copy",
                   help="copy (default, originals untouched), move, link (hard link, no extra space), "
                        "or none (report only)")
    p.add_argument("--sensitivity", choices=list(SENSITIVITY), default="normal",
                   help="motion detector: high catches small animals (rodents, birds) "
                        "but lets more wind triggers through")
    p.add_argument("--burst-gap", type=float, default=10.0,
                   help="photos in one folder within this many seconds are one trigger (default 10)")
    p.add_argument("--threshold", type=float, default=0.2,
                   help="ai detector: minimum confidence (default 0.2)")
    p.add_argument("--model", default="MDV5A", help="ai detector: MegaDetector model name or file")
    p.add_argument("--cpu", action="store_true", help="ai detector: never use the GPU")
    p.add_argument("-j", "--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1),
                   help="parallel workers for the motion detector")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--version", action="version", version=f"trapsort {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src: Path = args.source.resolve()
    if not src.is_dir():
        print(f"trapsort: not a folder: {src}", file=sys.stderr)
        return 2
    out: Path = (args.out or src.with_name(src.name + "_sorted")).resolve()
    if out == src:
        print("trapsort: output folder must differ from the source folder", file=sys.stderr)
        return 2

    items = scan(src, out)
    if not items:
        print(f"trapsort: no photos or videos found in {src}", file=sys.stderr)
        return 1

    n_img = sum(i.kind == "image" for i in items)
    n_vid = len(items) - n_img
    say = (lambda *a, **k: None) if args.quiet else (lambda *a, **k: print(*a, **k, file=sys.stderr))
    say(f"Found {n_img} photos and {n_vid} videos in {src}")

    def progress(done: int, total: int) -> None:
        if not args.quiet:
            print(f"\r  analysing {done}/{total}", end="" if done < total else "\n",
                  file=sys.stderr, flush=True)

    t0 = time.time()
    if args.detector == "motion":
        area, diff, frames = SENSITIVITY[args.sensitivity]
        settings = MotionSettings(min_area=area, diff_threshold=diff, min_frames=frames)
        rows = run_motion(items, settings, args.burst_gap, args.workers, progress)
    else:
        rows = run_ai(items, args.model, args.threshold, args.cpu, progress)

    place_files(rows, src, out, args.mode)
    report = out / REPORT_NAME
    write_report(rows, src, report)

    counts = Counter(r.label for r in rows)
    say(f"Done in {time.time() - t0:.1f}s")
    for label in ("animal", "person", "vehicle", "motion", "empty", "review", "error"):
        if counts.get(label):
            say(f"  {label:<8} {counts[label]}")
    if args.mode != "none":
        say(f"Sorted into {out}")
    say(f"Report: {report}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

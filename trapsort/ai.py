"""Optional MegaDetector backend (animal / person / vehicle).

Install with ``pip install "trapsort[ai]"``. The first run downloads the
MegaDetector model (around 280 MB). A GPU makes it much faster but is not
required.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CATEGORY_NAMES = {"1": "animal", "2": "person", "3": "vehicle"}


@dataclass
class AIResult:
    label: str  # animal / person / vehicle / empty
    confidence: float
    counts: dict[str, int]


class MegaDetector:
    def __init__(self, model: str = "MDV5A", threshold: float = 0.2, force_cpu: bool = False):
        try:
            from megadetector.detection.run_detector import load_detector
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise SystemExit(
                "The AI detector needs MegaDetector. Install it with:\n"
                '    pip install "trapsort[ai]"\n'
                "or use the default motion detector (--detector motion)."
            ) from exc
        self.threshold = threshold
        self.detector = load_detector(model, force_cpu=force_cpu)

    def _detect(self, pil_image, image_id: str) -> dict[str, float]:
        result = self.detector.generate_detections_one_image(
            pil_image, image_id, detection_threshold=self.threshold
        )
        best: dict[str, float] = {}
        for det in result.get("detections") or []:
            name = CATEGORY_NAMES.get(str(det["category"]), "other")
            best[name] = max(best.get(name, 0.0), float(det["conf"]))
        return best

    @staticmethod
    def _summarise(per_frame: list[dict[str, float]]) -> AIResult:
        counts: dict[str, int] = {}
        best: dict[str, float] = {}
        for frame in per_frame:
            for name, conf in frame.items():
                counts[name] = counts.get(name, 0) + 1
                best[name] = max(best.get(name, 0.0), conf)
        # People and vehicles first: those clips matter most for privacy and
        # anti-poaching review, even when an animal is in frame too.
        for name in ("person", "vehicle", "animal"):
            if name in best:
                return AIResult(name, round(best[name], 3), counts)
        return AIResult("empty", 0.0, counts)

    def classify_image(self, path: Path) -> AIResult:
        from megadetector.visualization.visualization_utils import load_image

        return self._summarise([self._detect(load_image(str(path)), str(path))])

    def classify_video(self, path: Path, every_s: float = 1.0, max_frames: int = 30) -> AIResult:
        import cv2
        from PIL import Image

        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(int(fps * every_s), 1)
        idxs = list(range(0, total, step))[:max_frames] if total else []
        frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        return self._summarise([self._detect(f, f"{path}#{n}") for n, f in enumerate(frames)])

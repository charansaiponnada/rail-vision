"""Test the signal reader on photos of real Indian signals and on drawn signals.

    uv run python scripts/check_signals.py

The photos are read twice: with signal heads marked by hand, and with heads found by the detector.
Prints one confusion matrix for each. An unsafe error is a reading less restrictive than the truth.
"""

from collections import Counter
from itertools import product
from pathlib import Path

import cv2
import yaml

from railvision.detector import TRAFFIC_LIGHT, Detector
from railvision.signals import Aspect, crop_box, read_aspect
from railvision.synthetic import draw_signal_head

ROOT = Path(__file__).resolve().parents[1]
ASPECTS: tuple[Aspect | None, ...] = (*Aspect, None)

# Lamp positions of an Indian four-aspect signal from the top: yellow, green, yellow, red.
LAMPS = {
    Aspect.RED: {3: "red"},
    Aspect.YELLOW: {2: "yellow"},
    Aspect.DOUBLE_YELLOW: {0: "yellow", 2: "yellow"},
    Aspect.GREEN: {1: "green"},
    None: {},
}


def name(aspect: Aspect | None) -> str:
    return "unknown" if aspect is None else aspect.name.lower()


def report(title: str, results: list[tuple[Aspect | None, Aspect | None]]) -> None:
    table = Counter(results)
    print(f"\n{title}, {len(results)} pictures. Rows are the truth, columns the reading.\n")
    print("| | " + " | ".join(name(a) for a in ASPECTS) + " |")
    print("|---" * (len(ASPECTS) + 1) + "|")
    for truth in ASPECTS:
        print(f"| {name(truth)} | " + " | ".join(str(table[truth, r]) for r in ASPECTS) + " |")
    # An unlit signal must be treated as red, so any aspect but red read from it is unsafe.
    unsafe = sum(
        n
        for (truth, read), n in table.items()
        if read is not None and read > (Aspect.RED if truth is None else truth)
    )
    print(f"\nUnsafe errors: {unsafe} of {len(results)}")


def photos(detector: Detector | None = None) -> list[tuple[Aspect | None, Aspect | None]]:
    """Read every photo. With a detector, use its most confident signal head, not the marked one."""
    config = yaml.safe_load((ROOT / "configs/signal_photos.yaml").read_text(encoding="utf-8"))
    results = []
    for item in config["photos"]:
        image = cv2.imread(str(ROOT / "data/signals" / item["file"]))
        if image is None:
            raise SystemExit(f"{item['file']} is missing. Run scripts/download.py first.")
        height, width = image.shape[:2]
        left, top, right, bottom = item["box"]
        head = image[
            round(top * height) : round(bottom * height), round(left * width) : round(right * width)
        ]
        if detector:
            heads = [d for d in detector.run(image) if d.coco_class == TRAFFIC_LIGHT]
            best = max(heads, key=lambda d: d.confidence, default=None)
            head = crop_box(image, best.box) if best else image[:0]
        truth = None if item["aspect"] == "unknown" else Aspect[item["aspect"].upper()]
        reading = read_aspect(head)
        results.append((truth, reading))
        print(f"{item['file']:16} head {head.shape[0]:4} px  {name(truth):13} read {name(reading)}")
    return results


def drawings() -> list[tuple[Aspect | None, Aspect | None]]:
    results = []
    heights, skies, glows = (12, 16, 24, 40, 80), (40, 120, 190, 240), (1.0, 0.8, 0.6)
    for truth, lamps in LAMPS.items():
        for seed, (height, sky, glow) in enumerate(product(heights, skies, glows)):
            results.append((truth, read_aspect(draw_signal_head(lamps, height, sky, glow, seed))))
    return results


if __name__ == "__main__":
    report("Real photos, heads marked by hand", photos())
    detector = Detector(ROOT / "models/yolox_s.onnx")
    report("Real photos, heads found by the detector", photos(detector))
    report("Drawn signals (synthetic)", drawings())

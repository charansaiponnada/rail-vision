"""Score the detector on OSDaR23 sequences, one camera at a time.

    uv run python scripts/evaluate.py --camera rgb_center
    uv run python scripts/evaluate.py --camera ir_center

Each sequence must be unpacked into its own folder under --root, with its *_labels.json file. Only
the validation split is scored unless another one is named, so the test split stays unseen.
"""

import argparse
import json
from pathlib import Path

import cv2
import raillabel

from railvision.detector import Detector, as_obstacles
from railvision.osdar import load_labels, split_by_sequence
from railvision.scorer import Score, combine, format_score, score
from railvision.tracker import Tracker
from railvision.types import Detection

ROOT = Path(__file__).resolve().parents[1]


def find_sequences(root: Path) -> dict[str, Path]:
    """Map sequence name to label file."""
    return {p.name.removesuffix("_labels.json"): p for p in sorted(root.rglob("*_labels.json"))}


def load_split(names: list[str], path: Path) -> dict[str, list[str]]:
    """Reuse the saved split, so that results from different days stay comparable."""
    if path.exists():
        split = json.loads(path.read_text(encoding="utf-8"))
        unassigned = set(names) - set(sum(split.values(), []))
        if unassigned:
            raise SystemExit(f"{path} does not cover {sorted(unassigned)}. Delete it to split again.")
        return split
    split = split_by_sequence(names)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def evaluate(label_file: Path, camera: str, detector: Detector) -> Score:
    labels = load_labels(label_file, camera)
    tracker = Tracker()
    detections: list[Detection] = []
    for number, frame in sorted(raillabel.load(label_file).frames.items()):
        image_path = label_file.parent / frame.sensors[camera].uri.lstrip("/")
        image = cv2.imread(str(image_path))
        if image is None:
            # Skipping would quietly count every object in this frame as missed.
            raise SystemExit(f"Cannot read {image_path}")
        detections += tracker.update(number, as_obstacles(detector.run(image), number))
    return score(labels.truths, detections, labels.duration_s, labels.ignore_regions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT / "data/osdar23")
    parser.add_argument("--camera", default="rgb_center")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test", "all"])
    parser.add_argument("--confidence", type=float, default=0.25)
    arguments = parser.parse_args()

    sequences = find_sequences(arguments.root)
    if not sequences:
        raise SystemExit(f"No OSDaR23 sequences in {arguments.root}. See docs/phase-0.md.")
    if arguments.split == "all":
        names = list(sequences)
    else:
        split = load_split(list(sequences), arguments.root / "split.json")
        names = [name for name in split[arguments.split] if name in sequences]
    if not names:
        raise SystemExit(f"The {arguments.split} split is empty. Download more sequences.")

    detector = Detector(ROOT / "models/yolox_s.onnx", arguments.confidence)
    scores = [evaluate(sequences[name], arguments.camera, detector) for name in names]
    print(f"Camera {arguments.camera}, {arguments.split} split, sequences: {', '.join(names)}\n")
    print(format_score(combine(scores)))


if __name__ == "__main__":
    main()

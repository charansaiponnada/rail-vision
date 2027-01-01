"""Score obstacle detections: miss rate by distance and false alarms per hour.

Matching uses location only. A cow reported as a person still warns the driver, so it is not a
miss. It is counted separately as a wrong group.

Two miss rates are reported:

* per frame: labelled boxes with no matching detection;
* per object: objects never detected while they were inside a distance bin. An object that crosses
  two bins is judged once in each, so a late detection at 80 m does not hide a miss at 200 m.

The intervals treat samples as independent. Consecutive frames are not, so the per-frame interval
is narrower than the true uncertainty.
"""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from railvision.types import Box, Detection, GroundTruth, iou

DISTANCE_BINS_M = ((0, 100), (100, 250), (250, 500), (500, math.inf))
UNKNOWN_BIN = "unknown"

# Distant people are only a few pixels wide, where a one-pixel error moves IoU a lot. The usual 0.5
# would count many useful detections as misses.
DEFAULT_IOU = 0.3


@dataclass(frozen=True)
class Rate:
    """A count out of a total. `value` and `interval` are None when there is no data."""

    count: int
    total: int

    @property
    def value(self) -> float | None:
        return self.count / self.total if self.total else None

    @property
    def interval(self) -> tuple[float, float] | None:
        """95% Wilson score interval."""
        if not self.total:
            return None
        z = 1.96
        n, p = self.total, self.count / self.total
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, centre - half), min(1.0, centre + half)

    def __str__(self) -> str:
        if self.value is None or self.interval is None:
            return "no data"
        low, high = self.interval
        return f"{self.value:.1%} ({self.count}/{self.total}, 95% {low:.1%} to {high:.1%})"


@dataclass(frozen=True)
class FalseAlarms:
    """False alarm events over a length of footage."""

    count: int
    hours: float

    @property
    def per_hour(self) -> float | None:
        return self.count / self.hours if self.hours > 0 else None

    @property
    def interval(self) -> tuple[float, float] | None:
        """Exact two-sided 95% Poisson interval, per hour."""
        if self.hours <= 0:
            return None
        low, high = poisson_interval(self.count)
        return low / self.hours, high / self.hours

    def __str__(self) -> str:
        if self.per_hour is None or self.interval is None:
            return "no data"
        low, high = self.interval
        return (
            f"{self.per_hour:.1f} per hour ({self.count} in {self.hours * 60:.1f} min, "
            f"95% {low:.1f} to {high:.1f})"
        )


@dataclass
class Score:
    """Result of scoring one or more sequences. Keys of the miss tables are bin names."""

    missed_frames: dict[str, Rate]
    missed_objects: dict[str, Rate]
    missed_frames_by_group: dict[str, Rate]
    false_alarms: FalseAlarms
    wrong_group: int
    first_detection_m: dict[str, float | None] = field(default_factory=dict)


def distance_bin(distance_m: float | None) -> str:
    """Return the bin name for a distance. Lower edges are inclusive: 100 m is in "100-250 m"."""
    if distance_m is None:
        return UNKNOWN_BIN
    for low, high in DISTANCE_BINS_M:
        if low <= distance_m < high:
            return bin_name(low, high)
    raise ValueError(f"Distance must be a non-negative number, got {distance_m}")


def bin_name(low: float, high: float) -> str:
    return f"over {low} m" if math.isinf(high) else f"{low}-{high} m"


ALL_BINS = [bin_name(low, high) for low, high in DISTANCE_BINS_M] + [UNKNOWN_BIN]


def score(
    truths: Sequence[GroundTruth],
    detections: Sequence[Detection],
    duration_s: float,
    ignore_regions: Mapping[int, Sequence[Box]] | None = None,
    min_iou: float = DEFAULT_IOU,
) -> Score:
    """Score the detections of one sequence.

    Frame and object ids must be unique within the inputs. A track counts as one false alarm if
    none of its detections ever matches a label. Detections without a track id each count as one.
    """
    ignore_regions = ignore_regions or {}
    matches = _match(truths, detections, min_iou)
    detected = set(matches)

    frames: dict[str, list[bool]] = defaultdict(list)
    groups: dict[str, list[bool]] = defaultdict(list)
    objects: dict[tuple[str, str], bool] = {}
    first_detection: dict[str, float | None] = {}
    for index, truth in enumerate(truths):
        hit = index in detected
        name = distance_bin(truth.distance_m)
        frames[name].append(hit)
        groups[truth.group].append(hit)
        key = (name, truth.object_id)
        objects[key] = objects.get(key, False) or hit

    for index in sorted(detected, key=lambda i: truths[i].frame):
        first_detection.setdefault(truths[index].object_id, truths[index].distance_m)

    object_bins: dict[str, list[bool]] = defaultdict(list)
    for (name, _), hit in objects.items():
        object_bins[name].append(hit)

    return Score(
        missed_frames={name: _miss_rate(frames[name]) for name in ALL_BINS},
        missed_objects={name: _miss_rate(object_bins[name]) for name in ALL_BINS},
        missed_frames_by_group={name: _miss_rate(hits) for name, hits in sorted(groups.items())},
        false_alarms=FalseAlarms(
            _count_false_alarms(detections, set(matches.values()), ignore_regions),
            duration_s / 3600,
        ),
        wrong_group=sum(truths[t].group != detections[d].group for t, d in matches.items()),
        first_detection_m=first_detection,
    )


def combine(scores: Sequence[Score]) -> Score:
    """Add up scores of separate sequences, so that longer sequences weigh more."""

    def add(tables: list[dict[str, Rate]]) -> dict[str, Rate]:
        names = list(dict.fromkeys(name for table in tables for name in table))
        return {
            name: Rate(
                sum(table[name].count for table in tables if name in table),
                sum(table[name].total for table in tables if name in table),
            )
            for name in names
        }

    first_detection: dict[str, float | None] = {}
    for item in scores:
        first_detection.update(item.first_detection_m)
    return Score(
        missed_frames=add([s.missed_frames for s in scores]),
        missed_objects=add([s.missed_objects for s in scores]),
        missed_frames_by_group=add([s.missed_frames_by_group for s in scores]),
        false_alarms=FalseAlarms(
            sum(s.false_alarms.count for s in scores), sum(s.false_alarms.hours for s in scores)
        ),
        wrong_group=sum(s.wrong_group for s in scores),
        first_detection_m=first_detection,
    )


def format_score(result: Score) -> str:
    """Return the score as Markdown, ready for a phase report."""
    lines = ["| Distance | Missed, per frame | Missed, per object |", "|---|---|---|"]
    for name in ALL_BINS:
        lines.append(f"| {name} | {result.missed_frames[name]} | {result.missed_objects[name]} |")
    lines += ["", "| Group | Missed, per frame |", "|---|---|"]
    lines += [f"| {name} | {rate} |" for name, rate in result.missed_frames_by_group.items()]
    lines += ["", f"False alarms: {result.false_alarms}", f"Wrong group: {result.wrong_group}"]
    return "\n".join(lines)


def poisson_interval(count: int) -> tuple[float, float]:
    """Exact two-sided 95% interval for the mean of a Poisson count."""

    def at_most(k: int, mean: float) -> float:
        term = total = math.exp(-mean)
        for i in range(1, k + 1):
            term *= mean / i
            total += term
        return total

    def solve(k: int, target: float) -> float:
        # at_most falls as the mean grows, so bisection finds the single crossing.
        low, high = 0.0, count + 10 * math.sqrt(count + 1) + 10
        for _ in range(100):
            middle = (low + high) / 2
            if at_most(k, middle) > target:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    return (0.0 if count == 0 else solve(count - 1, 0.975)), solve(count, 0.025)


def _match(
    truths: Sequence[GroundTruth], detections: Sequence[Detection], min_iou: float
) -> dict[int, int]:
    """Pair truths with detections one to one, most confident detection first."""
    truths_in_frame: dict[int, list[int]] = defaultdict(list)
    for index, truth in enumerate(truths):
        truths_in_frame[truth.frame].append(index)

    matches: dict[int, int] = {}
    for d in sorted(range(len(detections)), key=lambda i: -detections[i].confidence):
        detection = detections[d]
        candidates = [
            (iou(truths[t].box, detection.box), t)
            for t in truths_in_frame[detection.frame]
            if t not in matches
        ]
        best_iou, best = max(candidates, default=(0.0, -1))
        if best_iou >= min_iou:
            matches[best] = d
    return matches


def _count_false_alarms(
    detections: Sequence[Detection],
    matched: set[int],
    ignore_regions: Mapping[int, Sequence[Box]],
) -> int:
    untracked = 0
    justified: dict[int, bool] = {}
    for index, detection in enumerate(detections):
        ok = index in matched or any(
            _mostly_inside(detection.box, region)
            for region in ignore_regions.get(detection.frame, ())
        )
        if detection.track_id is None:
            untracked += not ok
        else:
            justified[detection.track_id] = justified.get(detection.track_id, False) or ok
    return untracked + sum(not ok for ok in justified.values())


def _mostly_inside(box: Box, region: Box) -> bool:
    width = min(box[2], region[2]) - max(box[0], region[0])
    height = min(box[3], region[3]) - max(box[1], region[1])
    if width <= 0 or height <= 0:
        return False
    return width * height >= 0.5 * (box[2] - box[0]) * (box[3] - box[1])


def _miss_rate(hits: Sequence[bool]) -> Rate:
    return Rate(count=sum(not hit for hit in hits), total=len(hits))

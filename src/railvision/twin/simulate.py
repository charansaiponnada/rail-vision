"""A made-up lidar driving along a made-up straight track, for testing the converter.

**Synthetic.** The scene is a flat ground plane with boxes for rails, a platform and masts, so the
true surface is known exactly. Real scans also have ballast, plants, rain, moving things, missing
returns on dark or wet surfaces, and position errors. Results here say the conversion is right, not
that a real scene will look right.
"""

import numpy as np

from railvision.twin.scan import Scan

SENSOR_HEIGHT_M = 2.0
RAIL_HEAD_M = 0.07
RAIL_HEIGHT_M = 0.17
GROUND_COLOUR = (0.45, 0.4, 0.35)


class StraightTrack:
    """Ground at z = 0 and boxes given by their lower and upper corners."""

    def __init__(self, gauge_m: float, length_m: float = 200.0):
        inner, outer = gauge_m / 2, gauge_m / 2 + RAIL_HEAD_M
        rail_colour, platform_colour = (0.6, 0.6, 0.65), (0.7, 0.7, 0.7)
        mast_colour = (0.3, 0.4, 0.3)
        boxes = [
            ((-5, inner, 0), (length_m, outer, RAIL_HEIGHT_M), rail_colour),
            ((-5, -outer, 0), (length_m, -inner, RAIL_HEIGHT_M), rail_colour),
            ((30, 2.5, 0), (90, 7, 0.9), platform_colour),
        ]
        boxes += [
            ((x, -3.3, 0), (x + 0.3, -3.0, 7), mast_colour) for x in np.arange(20, length_m, 40)
        ]
        self.low = np.array([low for low, _, _ in boxes], float)
        self.high = np.array([high for _, high, _ in boxes], float)
        self.colours = np.array([GROUND_COLOUR] + [colour for _, _, colour in boxes])
        self.rails = tuple(
            np.array([[0, y, RAIL_HEIGHT_M], [100, y, RAIL_HEIGHT_M]], float)
            for y in (outer - RAIL_HEAD_M / 2, -outer + RAIL_HEAD_M / 2)
        )

    def cast(self, origin: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the distance along each ray and what it hits: 0 for ground, then the boxes.

        Rays that hit nothing get an infinite distance.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            ground = np.where(rays[:, 2] < 0, -origin[2] / rays[:, 2], np.inf)
            to_low = (self.low[None] - origin) / rays[:, None]
            to_high = (self.high[None] - origin) / rays[:, None]
        enter = np.minimum(to_low, to_high).max(axis=2)
        leave = np.maximum(to_low, to_high).min(axis=2)
        boxes = np.where((enter <= leave) & (enter > 0), enter, np.inf)
        distances = np.column_stack([ground, boxes])
        hit = distances.argmin(axis=1)
        return distances[np.arange(len(rays)), hit], hit

    def distance_to_surface(self, points: np.ndarray) -> np.ndarray:
        """Return how far each point lies from the nearest true surface."""
        centre, half = (self.low + self.high) / 2, (self.high - self.low) / 2
        outside = np.abs(points[:, None] - centre) - half
        to_box = np.linalg.norm(np.maximum(outside, 0), axis=2) + np.minimum(outside.max(axis=2), 0)
        return np.minimum(np.abs(points[:, 2]), np.abs(to_box).min(axis=1))


def drive(
    track: StraightTrack,
    frames: int,
    step_m: float,
    noise_m: float,
    seed: int = 0,
    max_range_m: float = 100.0,
) -> list[Scan]:
    """Scan the track from a train that moves `step_m` between frames.

    The scanner has 64 lines looking 120 degrees ahead, closer together near the horizon. `noise_m`
    is the standard deviation of the range error. Positions are exact.
    """
    random = np.random.default_rng(seed)
    elevation = np.radians(np.concatenate([np.linspace(-25, -6, 20), np.linspace(-5.8, 3, 44)]))
    azimuth = np.radians(np.arange(-60, 60, 0.2))
    up, side = (grid.ravel() for grid in np.meshgrid(elevation, azimuth))
    rays = np.stack([np.cos(up) * np.cos(side), np.cos(up) * np.sin(side), np.sin(up)], axis=1)
    sensor = np.array([0.0, 0.0, SENSOR_HEIGHT_M])
    scans = []
    for frame in range(frames):
        pose = np.eye(4)
        pose[0, 3] = frame * step_m
        distance, hit = track.cast(sensor + pose[:3, 3], rays)
        returned = distance < max_range_m
        measured = distance[returned] + random.normal(0, noise_m, returned.sum())
        points = sensor + rays[returned] * measured[:, None]
        scans.append(Scan(points, track.colours[hit[returned]], pose, sensor))
    return scans

# Phase 5: alerts and demo

## What was built

- `alerts.py` holds the alert rules, apart from any image code.
- `audio.py` makes five sounds that differ in rhythm and pitch, and decides which one plays. A more
  urgent alert cuts off a less urgent one at once.
- `pipeline.py` joins all stages and runs the start-up self-check.
- `scripts/demo.py` writes the overlay video with sound, the event log and snapshots to `outputs/`.

## Rules covered by tests

One alert per object. Silent but logged at 0 km/h, then announced if still there when the train
moves. Unknown speed counts as moving. Expected signal not seen gives Red. Red is never delayed by
waiting sounds. With no track found, every obstacle counts and a fault is logged.

## Demo result

[Video](media/demo.mp4): 28 seconds of real cab footage with nothing added. Speed is an assumed
constant 190 km/h. Nobody enters the danger zone in this clip, so every obstacle alert is a mistake.

| Time | Sound | Cause | Verdict |
|---|---|---|---|
| 12.4 s | Red | Expected signal, unreadable | Correct by the fail-safe rule |
| 13.3 s | Obstacle | Patch of ground beside the track, called a vehicle | False alarm |
| 18.6 s | Obstacle | Patch of ground beside the track, called a vehicle | False alarm |
| 22.3 s | Obstacle | Ground-level signal beside the track, called a vehicle | False alarm |
| 23.0 s | Red | Expected signal, unreadable | Correct by the fail-safe rule |

At about 24 s a real person on the platform is detected, placed outside the zone, and causes no alert.

**Three false obstacle alarms in 28 s is about 390 per hour**, with a 95% interval of 80 to 1130
because the clip is so short. That is far too many for a driver. Verdicts are by eye, as the clip has
no labels.

Causes, in order of importance:

1. The detector was not trained on railway scenes. Fine-tuning is the real remedy.
2. Beyond the last visible rail the zone is kept wide on purpose, to favour recall. That caused the
   alarms at 13.3 s and 18.6 s.

An earlier version of the demo added drawn figures. The one inside the zone raised an alert at about
170 m. They were removed so that the demo shows only real footage.

An earlier run also took the converging rails for a person, twice. Objects taller than is possible,
measured against the rail gauge, are now rejected. That rule was added after seeing this clip, so the
clip is not an independent test of it.

## Not tested

- The sounds with loco pilots, or in a noisy cab.
- Real people or animals in the danger zone.
- Two-wheelers and animals in any video.
- A changing speed, in video. It is covered by unit tests only.
- Video storage for 15 days and glare reduction. Neither is built.

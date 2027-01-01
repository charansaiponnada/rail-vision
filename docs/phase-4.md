# Phase 4: signal aspects and the fail-safe

## What was built

- Signal heads are found by the same detector as obstacles, through its traffic light class.
- `signals.py` reads the aspect from the colour and position of lit lamps, or returns unknown.
- `SignalMonitor` decides what to announce. Red applies at once. Other aspects need three agreeing
  frames. An expected signal that cannot be read is RED.

## Decision: colour rules instead of a trained classifier

There is no Indian training set, so a trained classifier could not be checked. Rules for lamp colour
and position can be read, tested and made to fail safely.

## Result 1: photos of real Indian signals

Twelve daytime photos from Wikimedia Commons, heads found by the detector:

| True aspect | red | yellow | double yellow | green | unknown |
|---|---|---|---|---|---|
| red (2) | 1 | 0 | 0 | 0 | 1 |
| yellow (7) | 3 | 4 | 0 | 0 | 0 |
| double yellow (1) | 0 | 0 | 1 | 0 | 0 |
| not visible to a person either (2) | 0 | 0 | 0 | 0 | 2 |

Six of ten readable signals are right. None was read as less restrictive than the truth.

**This is a very small sample.** Nine of the photos show one station, several the same signal. They
were taken close up, with heads 71 to 561 px tall. There is no green photo at all. The housing check
was corrected while these photos were in view, so they are not an untouched test set.

## Result 2: drawn signals, synthetic

300 drawings: five sizes, four backgrounds, three brightness levels. No unsafe error. Share of lit
signals read correctly, by height of the head:

| Head height | Correct |
|---|---|
| 12 px | 0/48 |
| 16 px | 6/48 |
| 24 px | 32/48 |
| 40 px | 32/48 |
| 80 px | 48/48 |

All the rest were unknown or a more restrictive aspect. In practice a head must be about 24 px tall
or more.

## Known weaknesses

- **Yellow is sometimes read as Red.** Bright yellow lamps have an orange edge. This is left as it is
  on purpose: an overexposed red lamp can look yellow in the middle, so a correction could turn Red
  into Yellow. It needs real data, not a guess.
- **Any unreadable frame gives RED when a signal is expected.** That follows the specification, but
  a distant signal will sound Red until it is close enough to read. How often this happens on a real
  journey is not measured.
- All heads near the track are considered, and the most restrictive reading wins. A neighbouring
  track's red signal will therefore sound.

## Not tested

Real green signals, night, fog, rain, sun behind or on the lens, LED flicker, flashing aspects, and
any moving video with a readable signal.

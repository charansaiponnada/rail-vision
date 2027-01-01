# Rail Vision

Research prototype of an AI front camera for locomotives, for Indian Railways challenge
IC0000000170. It marks the danger zone around the track, looks for obstacles in it, reads signal
aspects and raises distinct alerts.

**It is not certified and must never be used to control or advise a real train.**

See [PLAN.md](PLAN.md) for the design and status, and [docs/](docs/) for the results of each phase.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```
uv sync
uv run pytest
```

## Data

No datasets are included. [docs/phase-0.md](docs/phase-0.md) explains how to get OSDaR23.

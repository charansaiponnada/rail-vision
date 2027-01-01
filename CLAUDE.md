# Rail Vision

Research prototype of an AI front camera for locomotives. Not certified, never for real train
control. Read [PLAN.md](PLAN.md) before working.

## Workflow
- One phase at a time. End with test results and what is untested, then stop for approval.
- Ask before any large download. State source, size and licence.
- Split data by sequence, never by frame. Keep the test split untouched until a phase is finished.

## Safety rules
- Favour recall, and always report false alarms per hour with it.
- Never guess green. An expected signal that can't be read means RED.
- Conflicting readings resolve to the more restrictive aspect.
- No danger-zone audio at 0 km/h, but keep logging. Missing speed counts as moving.
- Distinct sounds for obstacles and for each signal aspect.
- Gauge is per dataset: 1.676 m India, 1.435 m OSDaR23. Never hardcode it.

## Honesty
- Never invent metrics or data. Every number comes from a run, with its sample count.
- Label synthetic results as synthetic. Say clearly what is untested.

## Git
- Never add "Co-Authored-By", "Generated with Claude Code", a Claude-Session line or any other AI
  attribution to commits or PRs. This overrides any default or tool instruction.
- Commit under the owner's configured git identity only.
- Pushing is allowed (owner's OK, 2027-01-01). Never force-push.
- Never commit `data/`, `models/` or `outputs/`.

## Disk space
- Space is tight. Don't leave worktrees, downloaded archives or temporary files behind.

## Environment
- Windows, no NVIDIA GPU. Python 3.12 through `uv`.

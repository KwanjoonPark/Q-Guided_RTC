# CLAUDE.md

All repository rules, layout and workflows are defined in AGENTS.md and apply to Claude Code unchanged:

@AGENTS.md

Quick reference:
- `source scripts/setup/env.sh` before running anything (sets `QRTC_*`, `LIBERO_CONFIG_PATH`, `MUJOCO_GL=egl`, activates `.venv`).
- Architecture and integration points for RTC / QGF / AGF: `docs/architecture.md`.
- Before reporting any number, check that it comes from a run directory under `$QRTC_OUTPUT_ROOT`.

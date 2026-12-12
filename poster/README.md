# IROS / ICRA A0 Research Poster

Print-ready **ISO A0 Portrait (`841 × 1189 mm`, `2383.94 × 3370.39 pt`)** vector PDF poster covering Protocols **v2–v16** for the National Taiwan University (NTU) Final Project Poster Session (Dec 28, 2026; TA print submission deadline Dec 21, 23:59).

## Files

- `geometry-aware-pushing-poster.pdf` — Final print-ready A0 Portrait PDF (100% vector typography & vector charts + 300-DPI MuJoCo 3D tool portraits, light background optimized for roll-plotter printing).
- `poster_config.json` — Editable header metadata (team member names, NTU affiliation, title, subtitle, GitHub URL).
- `generate_assets.py` — Headless MuJoCo (`MUJOCO_GL=egl`) renderer for the 3D end-effector portraits in `assets/tools/`.
- `generate_charts.py` — Generates the 6 vector `.svg` figures in `assets/charts/` from the published study numbers in `../README.md`.
- `build_poster.py` — PyCairo + PangoCairo + Librsvg layout compiler with automatic card-overflow assertions.

## Customize Author Names & Rebuild

1. Edit `poster/poster_config.json` (for example, update `"authors"` with all 3–4 team members' full names / student IDs).
2. Rebuild the A0 PDF:

```bash
# Optional: re-render 3D MuJoCo tool portraits or SVG charts if changed
MUJOCO_GL=egl .venv/bin/python -E poster/generate_assets.py
MPLCONFIGDIR=/tmp/mpl python3 -E poster/generate_charts.py

# Compile poster/geometry-aware-pushing-poster.pdf
python3 -E poster/build_poster.py
```


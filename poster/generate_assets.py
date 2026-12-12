"""Render crisp high-resolution MuJoCo 3D tool portraits for the A0 poster.

Run with:
    MUJOCO_GL=egl .venv/bin/python -E poster/generate_assets.py
"""

from pathlib import Path

from PIL import Image

from effector_geometry.preview import render
from effector_geometry.protocol import protocol_tool

OUT = Path(__file__).resolve().parent / "assets" / "tools"

# Representative tools spanning training, held-out extrapolation, v3/v4 unseen families,
# and v12 novel heads, multi-branch topologies, and everyday objects.
SHOWCASE_TOOLS = [
    (104, "Scoop (train 104)", "Train (12 base)"),
    (206, "Off-axis (206)", "Held-out 13 cm lever"),
    (300, "Hammer (300)", "v3 Unseen family"),
    (301, "Hook (301)", "v3 Unseen family"),
    (600, "Fork (600)", "v4 Confirmation"),
    (7101, "Ring (7101)", "v12 New head"),
    (7202, "Rake (7202)", "v12 Hardest (55%)"),
    (7403, "Star (7403)", "v12 New head"),
    (7500, "Two arms (7500)", "v12 New topology"),
    (7700, "Closed loop (7700)", "v12 New topology"),
    (7801, "Wrench (7801)", "v12 Everyday"),
    (7810, "Tongs (7810)", "v12 Everyday"),
    (7811, "Mug (7811)", "v12 Everyday"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for seed, label, group in SHOWCASE_TOOLS:
        tool = protocol_tool(seed)
        raw = OUT / f"tool_{seed}.png"
        render(tool, raw, width=640, height=640)
        # Mild center crop so the tool fills the tile cleanly on the A0 poster
        with Image.open(raw) as im:
            w, h = im.size
            pad = int(0.06 * w)
            cropped = im.crop((pad, pad, w - pad, h - pad))
            cropped.save(raw)
        print(f"Rendered {raw.name}: {label} [{group}]")


if __name__ == "__main__":
    main()

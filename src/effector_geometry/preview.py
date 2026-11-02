"""Real MuJoCo renders and a static contact sheet; no fabricated trajectories."""

from __future__ import annotations

import html
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import bounds
from .mjcf import inspection_xml
from .model import Tool


def render(tool: Tool, out: Path, *, azimuth: float = 135, width=640, height=520) -> None:
    model = mujoco.MjModel.from_xml_string(inspection_xml(tool))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bb = bounds(tool)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    center = bb.mean(axis=0)
    cam.lookat[:] = [center[0], -center[1], bb[1, 2] + 0.025 - center[2]]
    cam.distance = max(0.32, float(np.linalg.norm(bb[1] - bb[0])) * 1.65)
    cam.azimuth, cam.elevation = azimuth, -18
    out.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        renderer.update_scene(data, camera=cam)
        Image.fromarray(renderer.render()).save(out)


def _font(size):
    for name in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def gallery(directory: Path, *, columns: int = 4) -> Path:
    manifest = json.loads((directory / "manifest.json").read_text())
    cards = []
    cells = []
    for item in manifest["tools"]:
        folder = directory / item["directory"]
        tool = Tool.load(folder / "design.json")
        render(tool, folder / "front.png")
        render(tool, folder / "side.png", azimuth=45)
        im = Image.open(folder / "front.png").convert("RGB").resize((400, 325))
        cell = Image.new("RGB", (400, 385), "#f5f7f9")
        cell.paste(im)
        draw = ImageDraw.Draw(cell)
        label = f"seed {tool.seed}  |  {tool.topology}"
        draw.text((14, 333), label, fill="#203044", font=_font(17))
        heads = ", ".join(
            sorted({p.role.split(":")[-1] for p in tool.parts if p.role.startswith("head:")})
        )
        draw.text((14, 358), heads[:49], fill="#536071", font=_font(13))
        cells.append(cell)
        name = html.escape(item["directory"])
        cards.append(
            f'''<article><h2>{html.escape(label)}</h2><a href="{name}/front.png"><img src="{name}/front.png" alt="MuJoCo oblique view"></a><a href="{name}/side.png"><img src="{name}/side.png" alt="MuJoCo reverse view"></a><p>{html.escape(heads)}</p><nav><a href="{name}/design.json">Design JSON</a> · <a href="{name}/tool.xml">Rigid MJCF</a> · <a href="{name}/scene.xml">Inspection scene</a> · <a href="{name}/validation.json">Checks</a></nav></article>'''
        )
    rows = (len(cells) + columns - 1) // columns
    sheet = Image.new("RGB", (400 * columns, 385 * rows + 80), "#f5f7f9")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 15), "Procedural rigid end-effectors", fill="#203044", font=_font(25))
    draw.text(
        (20, 51),
        "Actual MuJoCo geometry · metres · all parts fixed to one body",
        fill="#536071",
        font=_font(15),
    )
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % columns) * 400, 80 + (i // columns) * 385))
    sheet.save(directory / "gallery.png")
    document = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Effector geometry lab</title><style>body{font:15px system-ui;margin:30px;background:#f5f7f9;color:#203044}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:22px}article{background:white;padding:15px;border-radius:12px}h2{font-size:18px}img{width:49%;vertical-align:top}a{color:#165ca5}p{line-height:1.5}header{max-width:950px;margin-bottom:25px}code{background:#e7ecf1;padding:2px 5px}</style><header><h1>Procedural rigid end-effectors</h1><p>Actual MuJoCo renders, two viewpoints per tool. Blue = generated collision geometry; dark grey = standard flange. These are inspection assets, not trained policies or validated pushing tools. Open the native viewer to orbit freely.</p><p><code>./run.sh view --design outputs/explore/seed_000000/design.json</code></p></header><main>"""
        + "\n".join(cards)
        + "</main></html>"
    )
    path = directory / "index.html"
    path.write_text(document, encoding="utf-8")
    return path

"""Tool-wall A0 poster (the redesign), print build.

Writes, next to this file:
    toolwall-poster.pdf    the print file: one ISO A0 portrait page (841 x 1189 mm), vector type and shapes
    toolwall-poster.html   the page the PDF is printed from
    toolwall-preview.png   the PDF rendered at 50 dpi, to check the result

Run from the repository root:
    python poster/redesign/build_poster.py

Needs numpy, scipy, Pillow, contourpy and playwright, Google Chrome, the Bahnschrift font (ships
with Windows) and, for the preview, pdftoppm (poppler).

Sources: README.md for every number (the protocol is noted where a number is used),
lecture/data/novel_results.json for the success per tool (protocol v12, final policy),
lecture/data/meshes.json for the tool shapes, poster/poster_config.json for authors and repository.
"""

import base64
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SHEET = (841.0, 1189.0)  # ISO A0 portrait, mm
TOOL_SCALE = 4.5  # the tools are drawn at 1 : 4.5
MOUNT = (25.0, 18.0)  # the standard mount: radius and height in mm (shaped.ShapeBuilder)
VIEW = (135.0, -18.0)  # azimuth and elevation of effector_geometry.preview.render, degrees
DISK_MM = 30.0


# ---------------------------------------------------------------------------------------------
# Tool outlines
# ---------------------------------------------------------------------------------------------


def projected(points: np.ndarray) -> np.ndarray:
    """Mount-frame points (mm) as seen in the project's tool renders, without perspective.

    As in mjcf.inspection_xml the tool hangs from its mount (half a turn about x). Returns x to
    the right and y downwards, in mm.
    """
    azimuth, elevation = np.radians(VIEW)
    forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
    up = np.cross(right, forward)
    hanging = points * np.array([1.0, -1.0, -1.0])
    return np.column_stack((hanging @ right, -(hanging @ up)))


def simplified(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker: drop the points that lie within the tolerance of the remaining line."""
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        span, rel = points[b] - points[a], points[a + 1 : b] - points[a]
        length = np.hypot(*span)
        distance = np.abs(span[0] * rel[:, 1] - span[1] * rel[:, 0]) / length if length else np.hypot(rel[:, 0], rel[:, 1])
        far = int(distance.argmax())
        if distance[far] > tolerance:
            keep[a + 1 + far] = True
            stack += [(a, a + 1 + far), (a + 1 + far, b)]
    return points[keep]


def svg_path(loops: list[np.ndarray]) -> str:
    return "".join("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in loop[:-1]) + "Z" for loop in loops)


def tool_outlines() -> dict[str, dict]:
    """Per tool: the outline of its body and of the mount as SVG paths in mm, and their extent."""
    meshes = json.loads((REPO / "lecture/data/meshes.json").read_text())["meshes"]
    turn = np.linspace(0, 2 * np.pi, 97)[:-1]
    rim = np.column_stack((MOUNT[0] * np.cos(turn), MOUNT[0] * np.sin(turn)))
    mount = projected(np.vstack([np.column_stack((rim, np.full(len(rim), z))) for z in (-MOUNT[1], 0.0)]))
    mount = mount[ConvexHull(mount).vertices]
    grid, margin = 10.0, 8  # raster cells per mm for the union of the triangles, and its margin
    outlines = {}
    for seed, mesh in meshes.items():
        vertices = np.frombuffer(base64.b64decode(mesh["v"]), "<i2").reshape(-1, 3) / 10.0
        faces = np.frombuffer(base64.b64decode(mesh["f"]), "<u2").reshape(-1, 3)
        flat = projected(vertices)
        low = np.minimum(flat.min(axis=0), mount.min(axis=0))
        high = np.maximum(flat.max(axis=0), mount.max(axis=0))
        size = np.ceil((high - low) * grid).astype(int) + 2 * margin
        canvas = Image.new("L", tuple(int(s) for s in size), 0)
        draw = ImageDraw.Draw(canvas)
        cells = (flat - low) * grid + margin
        for face in faces:
            draw.polygon([tuple(p) for p in cells[face]], fill=255, outline=255)
        soft = gaussian_filter(np.asarray(canvas, dtype=float), 1.0)
        loops = []
        for line in contour_generator(z=soft).lines(127.5):
            x, y = line[:, 0], line[:, 1]
            if abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2 < 0.4 * grid**2:  # under 0.4 mm2: a speck
                continue
            loops.append((simplified(line, 0.6) - margin) / grid)
        outlines[seed] = {
            "body": svg_path(loops),
            "mount": svg_path([np.vstack((mount, mount[:1])) - low]),
            "size": high - low,
        }
    return outlines


# ---------------------------------------------------------------------------------------------
# QR code (byte mode, error correction level M, versions 1 to 6)
# ---------------------------------------------------------------------------------------------
# Checked for the repository's address against the LaTeX package qrcode (version 4-M): with the
# same mask (4) the two codes are identical. The mask chosen here can differ from another
# encoder's; every mask is a valid code. Scan the printed code once before a print run.

QR_BLOCKS = {1: (16, 10, 1), 2: (28, 16, 1), 3: (44, 26, 1), 4: (32, 18, 2), 5: (43, 24, 2), 6: (27, 16, 4)}
# version: data codewords per block, error correction codewords per block, blocks


def _gf_multiply(x: int, y: int) -> int:
    z = 0
    for bit in reversed(range(8)):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> bit) & 1) * x
    return z


def _error_correction(data: list[int], degree: int) -> list[int]:
    divisor, root = [0] * (degree - 1) + [1], 1
    for _ in range(degree):
        for j in range(degree):
            divisor[j] = _gf_multiply(divisor[j], root)
            if j + 1 < degree:
                divisor[j] ^= divisor[j + 1]
        root = _gf_multiply(root, 2)
    remainder = [0] * degree
    for byte in data:
        factor = byte ^ remainder.pop(0)
        remainder.append(0)
        remainder = [r ^ _gf_multiply(d, factor) for r, d in zip(remainder, divisor)]
    return remainder


QR_MASKS = [
    lambda x, y: (x + y) % 2 == 0,
    lambda x, y: y % 2 == 0,
    lambda x, y: x % 3 == 0,
    lambda x, y: (x + y) % 3 == 0,
    lambda x, y: (x // 3 + y // 2) % 2 == 0,
    lambda x, y: x * y % 2 + x * y % 3 == 0,
    lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
    lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0,
]


def _qr_penalty(modules: np.ndarray) -> int:
    size, penalty = len(modules), 0
    finder = np.array([1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0], bool)
    for grid in (modules, modules.T):
        for row in grid:
            run = 1
            for a, b in zip(row[:-1], row[1:]):
                run = run + 1 if a == b else 1
                penalty += 3 if run == 5 else 1 if run > 5 else 0
            for start in range(size - 10):
                window = row[start : start + 11]
                penalty += 40 * (np.array_equal(window, finder) + np.array_equal(window, finder[::-1]))
    same = (modules[:-1, :-1] == modules[1:, :-1]) & (modules[:-1, :-1] == modules[:-1, 1:]) & (modules[:-1, :-1] == modules[1:, 1:])
    penalty += 3 * int(same.sum())
    return penalty + 10 * int(abs(modules.mean() * 100 - 50) // 5)


def qr_matrix(text: str, mask: int | None = None) -> np.ndarray:
    """The modules of a QR code for the text (True = dark); the best mask unless one is given."""
    payload = text.encode("utf-8")
    version = next((v for v, (data, _, blocks) in QR_BLOCKS.items() if len(payload) <= data * blocks - 2), None)
    if version is None:
        raise ValueError("the text is too long for a version 6 QR code")
    per_block, correction, blocks = QR_BLOCKS[version]
    capacity = 8 * per_block * blocks
    bits = [0, 1, 0, 0] + [int(b) for b in f"{len(payload):08b}"] + [int(b) for byte in payload for b in f"{byte:08b}"]
    bits += [0] * min(4, capacity - len(bits))
    bits += [0] * (-len(bits) % 8)
    codewords = [int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, len(bits), 8)]
    codewords += [(0xEC, 0x11)[i % 2] for i in range(capacity // 8 - len(codewords))]
    data = [codewords[i * per_block : (i + 1) * per_block] for i in range(blocks)]
    checks = [_error_correction(block, correction) for block in data]
    stream = [block[i] for i in range(per_block) for block in data] + [block[i] for i in range(correction) for block in checks]
    stream_bits = [int(b) for byte in stream for b in f"{byte:08b}"]

    size = 17 + 4 * version
    modules, fixed = np.zeros((size, size), bool), np.zeros((size, size), bool)

    def place(x, y, dark):
        if 0 <= x < size and 0 <= y < size:
            modules[y, x], fixed[y, x] = dark, True

    for cx, cy in ((3, 3), (size - 4, 3), (3, size - 4)):  # finder patterns with their separators
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                place(cx + dx, cy + dy, max(abs(dx), abs(dy)) not in (2, 4))
    if version > 1:  # one alignment pattern up to version 6
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                place(size - 7 + dx, size - 7 + dy, max(abs(dx), abs(dy)) != 1)
    for i in range(8, size - 8):  # timing patterns
        place(i, 6, i % 2 == 0)
        place(6, i, i % 2 == 0)

    def place_format(mask_index):
        value = mask_index  # level M is 00
        remainder = value
        for _ in range(10):
            remainder = (remainder << 1) ^ ((remainder >> 9) * 0x537)
        word = ((value << 10) | remainder) ^ 0x5412
        bit = [bool((word >> i) & 1) for i in range(15)]
        for i in range(6):
            place(8, i, bit[i])
        place(8, 7, bit[6])
        place(8, 8, bit[7])
        place(7, 8, bit[8])
        for i in range(9, 15):
            place(14 - i, 8, bit[i])
        for i in range(8):
            place(size - 1 - i, 8, bit[i])
        for i in range(8, 15):
            place(8, size - 15 + i, bit[i])
        place(8, size - 8, True)

    place_format(0)  # reserves the format area
    index, right = 0, size - 1
    while right >= 1:  # data in two-module columns, upwards then downwards, from the right
        if right == 6:
            right = 5
        for step in range(size):
            for x in (right, right - 1):
                y = size - 1 - step if (right + 1) & 2 == 0 else step
                if not fixed[y, x] and index < len(stream_bits):
                    modules[y, x] = bool(stream_bits[index])
                    index += 1
        right -= 2
    assert index == len(stream_bits), (index, len(stream_bits))

    ys, xs = np.indices((size, size))
    best = None
    for candidate in range(8) if mask is None else [mask]:
        flip = np.vectorize(QR_MASKS[candidate])(xs, ys) & ~fixed
        saved = modules.copy()
        modules ^= flip
        place_format(candidate)
        score = _qr_penalty(modules)
        if best is None or score < best[0]:
            best = (score, modules.copy())
        modules[:] = saved
    return best[1]


def qr_svg(text: str) -> str:
    modules = qr_matrix(text)
    quiet, size = 4, len(modules)
    path = "".join(f"M{x + quiet},{y + quiet}h1v1h-1z" for y in range(size) for x in range(size) if modules[y, x])
    side = size + 2 * quiet
    return f'<svg class="qr" viewBox="0 0 {side} {side}" shape-rendering="crispEdges" role="img" aria-label="QR code: {text}"><rect width="{side}" height="{side}" fill="#fff"/><path d="{path}"/></svg>'


# ---------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------

CSS = """
@page { size: 841mm 1189mm; margin: 0; }
:root { --ink:#0c0e11; --blue:#1d43cf; --yellow:#ffd400; --grey:#8f96a0; --soft:#555b64; }
* { box-sizing:border-box; margin:0; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
html, body { background:#fff; }
body { width:841mm; height:1189mm; overflow:hidden; color:var(--ink);
  font-family:Bahnschrift, "Barlow", "DIN Alternate", sans-serif; font-size:30pt; line-height:1.28; font-stretch:92%; }
.page { padding:34mm 40mm 0; height:100%; }
b, h1, h2 { font-weight:700; }
.top { display:flex; justify-content:space-between; align-items:baseline; white-space:nowrap; font-size:27pt;
  padding-bottom:5mm; border-bottom:1.2mm solid var(--ink); }
.top .project { font-weight:700; }
h1 { font-size:140pt; line-height:.98; font-stretch:75%; letter-spacing:-.01em; margin-top:11mm; text-wrap:balance; }
h1 b { color:var(--blue); white-space:nowrap; }
.sub { font-size:44pt; line-height:1.15; margin-top:7mm; }
.setup { display:grid; grid-template-columns:7fr 5fr; gap:20mm; margin-top:12mm; align-items:start; }
.setup p + p { margin-top:5mm; }
.setup figure { display:grid; grid-template-columns:120mm 1fr; gap:7mm; align-items:end; }
.setup img { width:120mm; height:80mm; display:block; }
figcaption, .note, .legend { font-size:23pt; line-height:1.25; color:var(--soft); }
h2 { font-size:58pt; line-height:1.04; font-stretch:75%; text-wrap:balance; }
.wall { margin-top:12mm; padding-top:7mm; border-top:1.2mm solid var(--ink); }
.wall-head { display:grid; grid-template-columns:7fr 5fr; gap:20mm; align-items:end; }
.legend i { display:inline-block; width:6.5mm; height:6.5mm; vertical-align:-1mm; margin:0 1.6mm 0 1mm; }
.legend .hollow { border:.7mm solid var(--blue); }
.legend .disk { border-radius:50%; background:var(--ink); }
.grid { display:grid; grid-template-columns:repeat(16, 1fr); gap:3mm; margin-top:7mm; }
.cell { padding:4mm 1mm 2.5mm; text-align:center; }
.cell.weak { background:var(--yellow); }
.shape { display:flex; justify-content:center; align-items:flex-start; }
.tool { display:block; overflow:visible; }
.tool .mount { fill:var(--ink); }
.tool .body { fill:var(--blue); fill-rule:evenodd; }
.cell.control .tool .body { fill:#fff; stroke:var(--blue); stroke-width:5.5; stroke-linejoin:round; paint-order:fill; }
.cell.weak .tool .body { fill:var(--ink); }
.name { font-size:21pt; line-height:1.1; margin-top:1.5mm; white-space:nowrap; }
.rate { font-size:40pt; line-height:1; font-weight:700; font-stretch:75%; }
.rate span { font-size:22pt; font-weight:400; }
.evidence { display:grid; grid-template-columns:repeat(3, 1fr); margin-top:10mm; border-top:1.2mm solid var(--ink); }
.evidence article { padding:7mm 9mm 0; border-left:.5mm solid var(--ink); }
.evidence article:first-child { padding-left:0; border-left:0; }
.evidence article:last-child { padding-right:0; }
.chart { margin:7mm 0 6mm; }
.group { font-size:23pt; font-weight:700; margin:4mm 0 1mm; }
.group:first-child { margin-top:0; }
.bar-row { display:flex; align-items:center; margin-bottom:2mm; }
.bar-label { flex:none; width:75mm; font-size:22pt; line-height:1.15; }
.bar-track { flex:1; display:flex; align-items:center; gap:2.5mm; height:9mm; margin-right:30mm; }
.bar { height:100%; background:var(--grey); flex:none; }
.bar.strong { background:var(--blue); }
.bar-value { font-size:34pt; font-stretch:75%; white-space:nowrap; }
.answer { font-size:31pt; line-height:1.22; }
.note { margin-top:3mm; }
.limits { background:var(--yellow); margin:11mm -20mm 0; padding:9mm 20mm 10mm; }
.items { display:grid; grid-template-columns:repeat(3, 1fr); gap:8mm 18mm; margin-top:7mm; }
.items b { display:block; font-size:74pt; line-height:1; font-stretch:75%; }
.items p { font-size:27pt; line-height:1.22; margin-top:1.5mm; }
footer { display:flex; justify-content:space-between; align-items:center; gap:20mm; font-size:25pt; line-height:1.25; padding-top:7mm; }
footer .where { font-size:34pt; font-weight:700; font-stretch:75%; }
.qr { width:42mm; height:42mm; flex:none; fill:var(--ink); }
"""


def bars(rows: list[tuple[str, float, bool]]) -> str:
    """Horizontal bars from zero: (label, percent, highlighted)."""
    return "\n".join(
        f'<div class="bar-row"><span class="bar-label">{label}</span><span class="bar-track">'
        f'<span class="bar{" strong" if strong else ""}" style="width:{max(value, 0.4):.1f}%"></span>'
        f'<b class="bar-value">{value:.0f} %</b></span></div>'
        for label, value, strong in rows
    )


def study() -> dict:
    """What the page states about the tools, gathered and checked once."""
    config = json.loads((REPO / "poster/poster_config.json").read_text(encoding="utf-8"))
    results = json.loads((REPO / "lecture/data/novel_results.json").read_text())
    names = {str(t["seed"]): t["name"] for t in json.loads((REPO / "lecture/data/novel.json").read_text())}
    order = [str(seed) for group in results["groups"].values() for seed in group]
    control = {str(seed) for seed in results["groups"]["Control"]}
    success = {seed: results["per_tool"][seed]["v10 best"] * 100 for seed in order}
    new = [seed for seed in order if seed not in control]
    data = {
        "authors": " ".join(config["authors"].split()),
        "repository": config["repo_url"],
        "names": names,
        "control": control,
        "success": success,
        "new": new,
        "ranked": sorted(order, key=lambda seed: -success[seed]),
        "good": sum(success[seed] >= 80 for seed in order),
        "mean_new": sum(success[seed] for seed in new) / len(new),
        "outlines": tool_outlines(),
    }
    # The headline and the wall's heading state these numbers in words.
    assert len(order) == 48 and data["good"] == 41 and round(data["mean_new"]) == 87, (len(order), data["good"], data["mean_new"])
    assert sorted(names[s] for s in order if success[s] < 60) == ["rake", "rake"]
    picture = io.BytesIO()
    Image.open(REPO / "assets/panda-scene.png").convert("RGB").save(picture, "PNG")
    data["scene"] = "data:image/png;base64," + base64.b64encode(picture.getvalue()).decode()
    return data


def tool_svg(data: dict, seed: str, scale: float = TOOL_SCALE) -> str:
    shape = data["outlines"][seed]
    width, height = shape["size"]
    return (
        f'<svg class="tool" viewBox="0 0 {width:.1f} {height:.1f}" style="width:{width / scale:.2f}mm;height:{height / scale:.2f}mm">'
        f'<path class="body" d="{shape["body"]}"/><path class="mount" d="{shape["mount"]}"/></svg>'
    )


def tool_cells(data: dict, scale: float = TOOL_SCALE, names: bool = True) -> str:
    """The 48 tools from best to worst at one scale, each with its share of successful pushes."""
    tallest = max(data["outlines"][seed]["size"][1] for seed in data["ranked"]) / scale
    cells = []
    for seed in data["ranked"]:
        rate = data["success"][seed]
        kind = (" weak" if rate < 80 else "") + (" control" if seed in data["control"] else "")
        name = f'<div class="name">{data["names"][seed]}</div>' if names else ""
        cells.append(
            f'<div class="cell{kind}"><div class="shape" style="height:{tallest:.1f}mm">{tool_svg(data, seed, scale)}</div>'
            f'{name}<div class="rate">{rate:.0f}<span> %</span></div></div>'
        )
    return "\n".join(cells)


def fragments(data: dict, scale: float = TOOL_SCALE) -> dict[str, str]:
    """The poster's sections as HTML, so that a layout only has to arrange them."""
    disk = DISK_MM / scale
    # README, protocol v5 (tool count, "All 48") and v10 (final policy).
    made_it_work = bars(
        [
            ("16 training tools", 59.0, False),
            ("64 tools", 78.0, False),
            ("256 tools", 76.0, False),
            ("1,024 tools", 78.7, False),
            ("256, some longer", 82.1, False),
            ("final policy", 89.4, True),
        ]
    )
    # README, protocol v5, "All 48".
    few = bars([("memory alone", 41.7, False), ("shape alone", 41.3, False), ("both", 59.0, True)])
    many = bars([("memory alone", 61.0, False), ("shape alone", 75.8, False), ("both", 76.0, True)])
    # README, protocols v16 paths (turned_90), v15 (disk_small, five training runs), v16 objects (standard disk).
    path90 = bars([("usual practice", 0.1, False), ("varied paths", 66.5, True)])
    small = bars([("usual practice", 62.4, False), ("varied disks", 64.7, True)])
    both = bars([("usual practice", 89.4, False), ("both varied", 66.7, True)])
    return {
        "top": f'<div class="top"><span class="project">Geometry-aware pushing with unseen tools</span><span>{data["authors"]}</span></div>',
        "headline": f'<h1>Hand the robot a tool it has never seen. It still pushes the disk along its path <b>{data["mean_new"]:.0f} %</b> of the time.</h1>',
        "sub": f'<p class="sub">In simulation: {len(data["new"])} tools unlike any it trained with, 768 test pushes each. No real robot yet.</p>',
        "task": "<p><b>The task.</b> A Franka arm holds a rigid tool and pushes a 3 cm disk along a straight or curved path. A push counts when the disk stays within 2.5 cm of the path to the end. The tool changes from push to push. The policy stays the same.</p>",
        "knows": "<p><b>What the policy knows.</b> 64 points on the tool&rsquo;s surface, where the arm, the disk and the path are, and its own memory of the push so far (an LSTM). It learnt with PPO on 256 generated tools in 16,384 simulated worlds.</p>",
        "figure": f'<figure><img src="{data["scene"]}" alt="Simulated Franka arm pushing a disk along a curved path with a mounted tool">\n<figcaption>The arm, one of the tools, the disk and its path. Every tool is a rigid part on the same mount; no tool on this poster was used in training.</figcaption></figure>',
        "wall_title": f'<h2>{data["good"]} of the {len(data["ranked"])} tools in the last test work at least 80 % of the time. Two rakes fall to about half.</h2>',
        "legend": f"""<p class="legend">Sorted from best to worst; the number is the share of successful pushes. All at one scale, 1 : {scale:g}, hanging from the black mount the robot holds; <i class="disk" style="width:{disk:.2f}mm;height:{disk:.2f}mm"></i>is the disk.
<i style="background:var(--blue)"></i>80 % or more <i style="background:var(--yellow)"></i>below 80 % <i class="hollow"></i>ordinary tool, for comparison ({len(data["control"])}). The other {len(data["new"])} have heads or structures the generator of the training tools cannot make, or are everyday objects.</p>""",
        "evidence": f"""<section class="evidence">
<article>
<h2>What made it work?</h2>
<div class="chart"><div class="group">Trained with</div>{made_it_work}</div>
<p class="answer">From 16 to 64 training tools: +19 [11 to 26]. From 64 to 1,024 it stays at 76 to 79. Longer tools add 6 [1 to 11]. A critic that is told more and a tolerance that tightens add 7 [4 to 11].</p>
<p class="note">Success on 48 earlier test tools, shape and memory together. 10 training runs for the first bar, 3 for the others.</p>
</article>
<article>
<h2>Shape, memory, or both?</h2>
<div class="chart"><div class="group">16 training tools</div>{few}<div class="group">256 training tools</div>{many}</div>
<p class="answer">With few training tools, both together lead by 17 points. With 256, the shape alone catches up. Memory alone does not.</p>
<p class="note">Same 48 test tools. Checked on 16 of them: the policy with both loses 52 to 75 points when shown another tool&rsquo;s shape, and 58 to 80 when its memory is cleared at every step.</p>
</article>
<article>
<h2>Does varied practice help?</h2>
<div class="chart"><div class="group">Path 90&deg; to the side</div>{path90}<div class="group">Small disk, 2 cm</div>{small}<div class="group">Usual disk and path</div>{both}</div>
<p class="answer">Yes for paths (&ndash;3 points on the usual ones). Not for disks: +2 [&ndash;1 to +5]. Varying both at once costs 23 points after the same 1,000 training rounds.</p>
<p class="note">Final policy against the same recipe with varied practice; 3 training runs, 5 for the disk.</p>
</article>
</section>""",
        "limits": """<section class="limits">
<h2>Where it breaks, and what we did not test</h2>
<div class="items">
<div><b>62 %</b><p>with a 2 cm disk in place of the 3 cm one (89 %). The policy is not told the disk&rsquo;s size, and practising with varied disks did not help.</p></div>
<div><b>48 %, 55 %</b><p>for two of the four rakes. The hoe and the squeegee reach 73 %. Why these fail was not analysed.</p></div>
<div><b>0 %</b><p>on a path 90&deg; to the side without practice. With practice 67 %, and the three training runs disagree (&plusmn; 15).</p></div>
<div><b>Simulation only</b><p>No real robot yet. In a contact check, 12 % of 312 scripted pushes ended more than 1 cm from the reference simulator.</p></div>
<div><b>3 training runs</b><p>for most results, 5 for the disk study. Differences of a few points are not settled.</p></div>
<div><b>Reused test tools</b><p>The 48 earlier test tools guided several design choices. Only the 48 tools shown above were new to the final policy.</p></div>
</div>
</section>""",
        "about": f'<p><span class="where">{data["repository"]}</span><br>The code, the 15 protocols, each fixed before its results, every number with its interval, and an interactive lecture that walks through the study.<br>Robot Perception and Learning, National Taiwan University &nbsp;·&nbsp; Prof. Tsung-Wei Ke &nbsp;·&nbsp; 28 December 2026</p>',
        "qr": qr_svg("https://" + data["repository"]),
    }


def document(css: str, body: str) -> str:
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
        "<title>Geometry-aware pushing with unseen tools</title>\n"
        f"<style>{css}</style></head>\n<body>{body}</body></html>\n"
    )


def page() -> tuple[str, dict]:
    data = study()
    part = fragments(data)
    body = f"""<div class="page">

{part["top"]}

{part["headline"]}
{part["sub"]}

<section class="setup">
<div>
{part["task"]}
{part["knows"]}
</div>
{part["figure"]}
</section>

<section class="wall">
<div class="wall-head">
{part["wall_title"]}
{part["legend"]}
</div>
<div class="grid">
{tool_cells(data)}
</div>
</section>

{part["evidence"]}

{part["limits"]}

<footer>
{part["about"]}
{part["qr"]}
</footer>

</div>"""
    sizes = [data["outlines"][seed]["size"] / TOOL_SCALE for seed in data["ranked"]]
    return document(CSS, body), {"tallest tool mm": round(float(max(s[1] for s in sizes)), 1), "widest tool mm": round(float(max(s[0] for s in sizes)), 1)}


def main() -> None:
    html, facts = page()
    (OUT / "toolwall-poster.html").write_text(html, encoding="utf-8")

    from playwright.sync_api import sync_playwright

    chrome = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"] if os.path.exists(p)), None)
    pixels = [round(side / 25.4 * 96) for side in SHEET]
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=chrome)
        tab = browser.new_page(viewport={"width": pixels[0], "height": pixels[1]})
        tab.goto((OUT / "toolwall-poster.html").as_uri())
        tab.wait_for_timeout(500)
        report = tab.evaluate(
            """() => {
              const mm = px => Math.round(px * 25.4 / 96);
              const box = e => e.getBoundingClientRect();
              return {
                'bottom margin mm': mm(innerHeight - box(document.querySelector('footer')).bottom),
                'font': document.fonts.check('30pt Bahnschrift') ? 'Bahnschrift' : 'FALLBACK FONT',
                'clipped': [...document.querySelectorAll('.name, .bar-value, .top span, h1, h2')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.slice(0, 30)),
                'outside its box': [...document.querySelectorAll('.bar-value, .name, .tool')].filter(e => box(e).right > box(e.closest('article, .cell')).right + 1 || box(e).left < box(e.closest('article, .cell')).left - 1).map(e => e.textContent.trim().slice(0, 20) || 'tool'),
              };
            }"""
        )
        print({**facts, **report})
        assert report["bottom margin mm"] >= 20 and not report["clipped"] and not report["outside its box"], report
        assert report["font"] == "Bahnschrift", "the Bahnschrift font is missing: the layout was set with it"
        tab.pdf(path=str(OUT / "toolwall-poster.pdf"), width=f"{SHEET[0]}mm", height=f"{SHEET[1]}mm", print_background=True, prefer_css_page_size=True)
        browser.close()

    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "50", "-png", "-singlefile", str(OUT / "toolwall-poster.pdf"), str(OUT / "toolwall-preview")], check=True)
    if shutil.which("pdfinfo") and shutil.which("pdffonts"):
        info = subprocess.run(["pdfinfo", str(OUT / "toolwall-poster.pdf")], capture_output=True, text=True).stdout
        fonts = subprocess.run(["pdffonts", str(OUT / "toolwall-poster.pdf")], capture_output=True, text=True).stdout
        facts = dict(line.split(":", 1) for line in info.splitlines() if ":" in line)
        used = sorted({line.split()[0].split("+")[-1] for line in fonts.splitlines()[2:]})
        print({"pages": facts["Pages"].strip(), "page size": facts["Page size"].strip(), "fonts": used})
        assert facts["Pages"].strip() == "1", "the poster no longer fits on one page"
        assert used == ["Bahnschrift"], f"a character is missing in Bahnschrift and was set in another font: {used}"


if __name__ == "__main__":
    main()

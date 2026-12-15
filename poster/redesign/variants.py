"""Three other looks for the tool-wall poster, as previews to choose from (not print files).

Writes poster/redesign/variants/<name>.html and <name>.png for each look, and overview.png with all
of them next to the current print build. The sections and numbers are those of build_poster.py;
only the arrangement and the colours differ.

Run from the repository root:
    python poster/redesign/variants.py
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_poster as base  # noqa: E402

OUT = Path(__file__).resolve().parent / "variants"


# ---------------------------------------------------------------------------------------------
# Rack: flat slabs of colour; the tools hang from the edge of the blue slab and from rails
# ---------------------------------------------------------------------------------------------

RACK_CSS = """
.sheet { padding:12mm; height:100%; display:flex; flex-direction:column; }
.slab { background:var(--blue); color:#fff; padding:20mm 28mm 10mm; }
.slab .top { border-bottom-color:#fff; }
.lead { display:grid; grid-template-columns:auto 1fr; gap:18mm; align-items:center; margin-top:11mm; }
.big { font-size:520pt; line-height:.78; font-weight:700; font-stretch:75%; letter-spacing:-.02em; white-space:nowrap; }
.big span { font-size:260pt; }
.lead h1 { font-size:100pt; line-height:1; margin:0; }
.slab figcaption { color:#d5dcf7; }
.slab h2 { margin-top:12mm; }
.wall { margin:0; padding:0 28mm; border:0; }
.grid { column-gap:0; row-gap:5mm; margin-top:0; }
.cell { padding:0 1mm 2.5mm; border-top:1.4mm solid var(--ink); }
.cell:nth-child(-n+16) { border-top:0; }
.wall .legend { margin-top:5mm; }
.evidence { margin:9mm 28mm 0; }
.limits { margin:10mm 0 0; padding:9mm 28mm 10mm; }
footer { background:var(--ink); color:#fff; padding:8mm 28mm; flex:1; }
"""


def rack(data: dict, part: dict) -> tuple[str, str]:
    body = f"""<div class="sheet">
<header class="slab">
{part["top"]}
<div class="lead"><div class="big">{data["mean_new"]:.0f}<span> %</span></div>
<h1>of the time, the robot pushes the disk along its path with a tool it has never seen.</h1></div>
{part["sub"]}
<section class="setup"><div>{part["task"]}{part["knows"]}</div>{part["figure"]}</section>
{part["wall_title"]}
</header>
<section class="wall"><div class="grid">
{base.tool_cells(data)}
</div>{part["legend"]}</section>
{part["evidence"]}
{part["limits"]}
<footer>{part["about"]}{part["qr"]}</footer>
</div>"""
    return RACK_CSS, body


# ---------------------------------------------------------------------------------------------
# Actual size: the disk, a path and four tools printed as large as they are
# ---------------------------------------------------------------------------------------------

LIFESIZE_CSS = """
:root { --orange:#f26a1b; }
.hero { display:grid; grid-template-columns:200mm 1fr; gap:24mm; margin-top:12mm; align-items:start; }
.task { display:block; }
.task .reach { fill:none; stroke:#e4e7ec; stroke-width:50; stroke-linecap:round; stroke-linejoin:round; }
.task .route { fill:none; stroke:var(--orange); stroke-width:1.5; stroke-dasharray:5 3.5; }
.task .disk { fill:var(--orange); }
.task .goal { fill:none; stroke:var(--orange); stroke-width:1.2; }
.real figcaption { margin:3mm 0 7mm; }
.hero .left p + p { margin-top:5mm; }
.rail { display:flex; justify-content:space-between; align-items:flex-start; border-top:1.6mm solid var(--ink); }
.hung { text-align:center; padding:0 6mm 4mm; }
.hung.weak { background:var(--yellow); }
.hung.weak .tool .body { fill:var(--ink); }
.hung .tool { margin:0 auto; }
.hung .name { font-size:27pt; margin-top:3mm; }
.hung .rate { font-size:74pt; }
.hung .rate span { font-size:36pt; }
.hero .legend { margin-top:4mm; }
.grid { grid-template-columns:repeat(48, 1fr); gap:0; margin-top:6mm; }
.cell { padding:1.5mm 0; }
.cell .rate { font-size:24pt; }
.cell .rate span { display:none; }
"""


def lifesize(data: dict, part: dict) -> tuple[str, str]:
    strip = 11.5  # all 48 tools in one row at 1 : 11.5
    # A curve of the protocol (paths.PathRanges: 12 to 16 cm ahead, 3.5 to 4.5 cm to the side) and
    # the success rule (paths.PathSuccessCfg: at most 2.5 cm from the path), in mm.
    span, bend, reach, radius = 140.0, 40.0, 25.0, base.DISK_MM / 2
    curve = "M" + "L".join(f"{span * u:.1f},{-bend * np.sin(np.pi * u):.1f}" for u in np.linspace(0, 1, 61))
    box = (-reach - 2, -bend - reach - 2, span + 2 * reach + 4, bend + 2 * reach + 4)
    task = (
        f'<svg class="task" viewBox="{box[0]:.0f} {box[1]:.0f} {box[2]:.0f} {box[3]:.0f}" style="width:{box[2]:.0f}mm;height:{box[3]:.0f}mm">'
        f'<path class="reach" d="{curve}"/><path class="route" d="{curve}"/>'
        f'<circle class="goal" cx="{span:.0f}" cy="0" r="{radius}"/><circle class="disk" cx="0" cy="0" r="{radius}"/></svg>'
    )
    hung = ""
    for seed in (*data["ranked"][:2], *data["ranked"][-2:]):  # the two best and the two worst
        rate = data["success"][seed]
        hung += (
            f'<div class="hung{" weak" if rate < 80 else ""}">{base.tool_svg(data, seed, 1.0)}'
            f'<div class="name">{data["names"][seed]}</div><div class="rate">{rate:.0f}<span> %</span></div></div>'
        )
    small = base.fragments(data, strip)["legend"].replace("successful pushes.", "successful pushes in %.")
    body = f"""<div class="page">
{part["top"]}
{part["headline"]}
{part["sub"]}
<section class="hero">
<div class="left">
<figure class="real">{task}<figcaption>Actual size: the 3 cm disk, a curved path (14 cm ahead, 4 cm to the side) and the 2.5 cm on each side that the disk must stay within.</figcaption></figure>
{part["task"]}{part["knows"]}
</div>
<div>
<div class="rail">{hung}</div>
<p class="legend">Actual size: the two best and the two worst of the 48 test tools, each on the mount the robot holds. No tool on this poster was used in training.</p>
</div>
</section>
<section class="wall">
<div class="wall-head">{part["wall_title"]}{small}</div>
<div class="grid">
{base.tool_cells(data, strip, names=False)}
</div>
</section>
{part["evidence"]}
{part["limits"]}
<footer>{part["about"]}{part["qr"]}</footer>
</div>"""
    return LIFESIZE_CSS, body


# ---------------------------------------------------------------------------------------------
# Drawing: a technical drawing sheet, white on blue, with a frame and a title block
# ---------------------------------------------------------------------------------------------

DRAWING_CSS = """
:root { --ink:#fff; --blue:#fff; --grey:#7c93e8; --soft:#c9d3f8; --paper:#1235a8; --dark:#0c0e11; }
html, body { background:var(--paper); }
body { position:relative; }
body::before { content:""; position:absolute; inset:12mm; border:.8mm solid #fff; }
.page { padding-top:26mm; }
h1 { margin-top:0; }
.tool .mount { fill:#8ea2ee; }
.cell.control .tool .body { fill:var(--paper); stroke:#fff; }
.cell.weak { background:none; color:var(--yellow); }
.cell.weak .tool .body { fill:var(--yellow); }
.legend .hollow { border-color:#fff; }
.limits { color:var(--dark); }
.qr { fill:var(--dark); }
footer { display:block; padding-top:8mm; }
footer dl { display:grid; grid-template-columns:repeat(6, 1fr) 50mm; margin:0; border:.8mm solid #fff; }
footer dl > div { padding:1.6mm 4mm 2.2mm; border:.3mm solid #fff; }
footer dt { font-size:21pt; line-height:1.15; color:var(--soft); }
footer dd { margin:0; font-size:26pt; line-height:1.2; }
footer .code { grid-column:7; grid-row:1 / span 3; padding:3mm; display:flex; align-items:center; justify-content:center; }
footer .qr { width:44mm; height:44mm; }
"""


def drawing(data: dict, part: dict) -> tuple[str, str]:
    legend = part["legend"].replace("the black mount", "the mount")
    body = f"""<div class="page">
{part["headline"]}
{part["sub"]}
<section class="setup"><div>{part["task"]}{part["knows"]}</div>{part["figure"]}</section>
<section class="wall">
<div class="wall-head">{part["wall_title"]}{legend}</div>
<div class="grid">
{base.tool_cells(data)}
</div>
</section>
{part["evidence"]}
{part["limits"]}
<footer><dl>
<div style="grid-column:span 2"><dt>title</dt><dd>Geometry-aware pushing with unseen tools</dd></div>
<div style="grid-column:span 4"><dt>drawn by</dt><dd>{data["authors"]}</dd></div>
<div style="grid-column:span 3"><dt>course</dt><dd>Robot Perception and Learning, National Taiwan University</dd></div>
<div><dt>instructor</dt><dd>Prof. Tsung-Wei Ke</dd></div>
<div><dt>date</dt><dd>28 December 2026</dd></div>
<div><dt>scale of the tools</dt><dd>1 : {base.TOOL_SCALE:g}</dd></div>
<div style="grid-column:span 6"><dt>{data["repository"]}</dt><dd>The code, the 15 protocols, each fixed before its results, every number with its interval, and an interactive lecture.</dd></div>
<div class="code">{part["qr"]}</div>
</dl></footer>
</div>"""
    return DRAWING_CSS, body


# ---------------------------------------------------------------------------------------------

LOOKS = {"rack": rack, "actual-size": lifesize, "drawing": drawing}

CHECK = """() => {
  const mm = px => Math.round(px * 25.4 / 96);
  const box = e => e.getBoundingClientRect();
  const last = [...document.querySelectorAll('footer, .limits')].pop();
  return {
    'space under the last section mm': mm(innerHeight - box(last).bottom),
    'taller than the sheet': document.documentElement.scrollHeight > innerHeight + 1,
    'font': document.fonts.check('30pt Bahnschrift') ? 'Bahnschrift' : 'FALLBACK FONT',
    'clipped': [...document.querySelectorAll('.name, .bar-value, .top span, h1, h2, .big, dd')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.slice(0, 30)),
    'outside its box': [...document.querySelectorAll('.bar-value, .name, .tool, .rate')].filter(e => e.closest('article, .cell, .hung') && (box(e).right > box(e.closest('article, .cell, .hung')).right + 1 || box(e).left < box(e.closest('article, .cell, .hung')).left - 1)).map(e => e.textContent.trim().slice(0, 20) || 'tool'),
  };
}"""


def main() -> None:
    from playwright.sync_api import sync_playwright

    OUT.mkdir(exist_ok=True)
    data = base.study()
    part = base.fragments(data)
    chrome = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"] if os.path.exists(p)), None)
    pixels = [round(side / 25.4 * 96) for side in base.SHEET]
    preview = (1682, 2378)
    pictures = {}

    def rendered(pdf: Path) -> Image.Image:
        """The PDF as a picture: what would print, and quicker than a screenshot of an A0 page."""
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to-x", str(preview[0]), "-scale-to-y", str(preview[1]), str(pdf), str(OUT / "_page")], check=True, capture_output=True)
        with Image.open(OUT / "_page.png") as picture:
            picture = picture.convert("RGB")
        (OUT / "_page.png").unlink()
        return picture

    pictures["tool wall (current)"] = rendered(OUT.parent / "toolwall-poster.pdf")
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=chrome)
        tab = browser.new_page(viewport={"width": pixels[0], "height": pixels[1]})
        for name, look in LOOKS.items():
            css, body = look(data, part)
            (OUT / f"{name}.html").write_text(base.document(base.CSS + css, body), encoding="utf-8")
            tab.goto((OUT / f"{name}.html").as_uri())
            tab.wait_for_timeout(400)
            print(name, tab.evaluate(CHECK), flush=True)
            tab.pdf(path=str(OUT / "_page.pdf"), width=f"{base.SHEET[0]}mm", height=f"{base.SHEET[1]}mm", print_background=True, prefer_css_page_size=True)
            pictures[name] = rendered(OUT / "_page.pdf")
            pictures[name].save(OUT / f"{name}.png")
            (OUT / "_page.pdf").unlink()
        browser.close()

    width, gap, label = 800, 40, 70
    height = round(width * preview[1] / preview[0])
    sheet = Image.new("RGB", (len(pictures) * (width + gap) + gap, height + label + 2 * gap), "#3a3d42")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(r"C:\Windows\Fonts\bahnschrift.ttf", 40) if os.path.exists(r"C:\Windows\Fonts\bahnschrift.ttf") else ImageFont.load_default()
    for i, (name, picture) in enumerate(pictures.items()):
        x = gap + i * (width + gap)
        draw.text((x, gap - 6), name, fill="#fff", font=font)
        sheet.paste(picture.resize((width, height), Image.LANCZOS), (x, gap + label))
    sheet.save(OUT / "overview.png")


if __name__ == "__main__":
    main()

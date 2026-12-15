"""Pegboard A0 poster: the 48 test tools hung on a blue pegboard, the study's scale against the
proposal, the main evidence, and a short list of limits. Print build.

Writes, next to this file:
    pegboard-poster.pdf    the print file: one ISO A0 portrait page (841 x 1189 mm), vector
    pegboard-poster.html   the page the PDF is printed from
    pegboard-preview.png   the PDF rendered at 50 dpi

Run from the repository root:
    python poster/redesign/build_pegboard.py

Shares the tool outlines, the data checks, the bars and the QR code with build_poster.py.
Sources: README.md for every number (protocol noted where used), lecture/data/novel_results.json
for the success per tool, and the proposal slides (Final Project Tools G13.pptx) for "proposed".
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_poster as base  # noqa: E402

OUT = Path(__file__).resolve().parent
SCALE = 4.2  # tools on the board at 1 : 4.2

CSS = """
@page { size: 841mm 1189mm; margin: 0; }
:root { --ink:#0c0e11; --blue:#1d43cf; --deep:#1736b0; --hole:#13308f; --yellow:#ffd400; --orange:#f26a1b;
  --grey:#8f96a0; --soft:#555b64; --pale:#c9d3f8; }
* { box-sizing:border-box; margin:0; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
html, body { background:#fff; }
body { width:841mm; height:1189mm; overflow:hidden; color:var(--ink); display:flex; flex-direction:column;
  font-family:Bahnschrift, "Barlow", "DIN Alternate", sans-serif; font-size:30pt; line-height:1.28; font-stretch:92%; }
b, h1, h2 { font-weight:700; }
h2 { font-size:58pt; line-height:1.04; font-stretch:75%; }

/* Blue board: headline, setup, tools */
.board { position:relative; background:var(--blue); color:#fff; padding:30mm 40mm 12mm; overflow:hidden; }
.board > .holes { position:absolute; inset:0; width:100%; height:100%; }
.board > :not(.holes) { position:relative; }
.top { display:flex; justify-content:space-between; align-items:baseline; white-space:nowrap; font-size:27pt;
  padding-bottom:5mm; border-bottom:1.2mm solid #fff; }
.top .project { font-weight:700; }
h1 { font-size:140pt; line-height:.96; font-stretch:75%; letter-spacing:-.01em; margin-top:12mm; }
h1 b { color:var(--yellow); white-space:nowrap; }
.sub { font-size:44pt; line-height:1.15; margin-top:7mm; }
.setup { display:grid; grid-template-columns:1fr 196mm 112mm; gap:14mm; margin-top:12mm; align-items:end; }
.setup p { font-size:27pt; line-height:1.25; }
.setup p + p { margin-top:4mm; }
figure figcaption { font-size:21pt; line-height:1.2; color:var(--pale); margin-top:3mm; }
.task .reach { fill:none; stroke:var(--deep); stroke-width:50; stroke-linecap:round; stroke-linejoin:round; }
.task .route { fill:none; stroke:#fff; stroke-width:1.4; stroke-dasharray:5 3.5; }
.task .disk { fill:var(--orange); }
.task .goal { fill:none; stroke:var(--orange); stroke-width:1.2; }
.robot img { width:112mm; height:75mm; display:block; border:1mm solid #fff; }
.wall-head { display:flex; justify-content:space-between; align-items:end; gap:20mm; margin-top:12mm; }
.wall-head h2 { flex:none; }
.legend { font-size:22pt; line-height:1.25; color:var(--pale); max-width:330mm; }
.legend i { display:inline-block; width:6.5mm; height:6.5mm; vertical-align:-1mm; margin:0 1.6mm 0 1mm; }
.legend .hollow { border:.7mm solid #fff; }
.legend .disk { border-radius:50%; background:var(--orange); }
.grid { display:grid; grid-template-columns:repeat(16, 1fr); gap:5mm 2mm; margin-top:8mm; }
.cell { text-align:center; padding-top:2mm; }
.shape { display:flex; justify-content:center; align-items:flex-start; }
.tool { display:block; overflow:visible; }
.tool .mount { fill:var(--pale); }
.tool .body { fill:#fff; fill-rule:evenodd; }
.cell.control .tool .body { fill:var(--blue); stroke:#fff; stroke-width:5; stroke-linejoin:round; }
.cell.weak .tool .body { fill:var(--yellow); }
.name { font-size:21pt; line-height:1.1; margin-top:1.5mm; white-space:nowrap; color:var(--pale); }
.rate { font-size:40pt; line-height:1; font-weight:700; font-stretch:75%; }
.rate span { font-size:22pt; font-weight:400; }
.cell.weak .rate, .cell.weak .name { color:var(--yellow); }

/* What the study grew into */
.scope { padding:11mm 40mm 0; }
.scope-head { display:flex; justify-content:space-between; align-items:baseline; gap:20mm; }
.scope-head p { font-size:23pt; color:var(--soft); }
.figures { display:grid; grid-template-columns:repeat(6, 1fr); gap:0 9mm; margin-top:7mm; border-top:1.2mm solid var(--ink); }
.figures div { padding-top:4mm; }
.figures b { display:block; font-size:100pt; line-height:.95; font-stretch:75%; color:var(--blue); }
.figures p { font-size:24pt; line-height:1.2; margin-top:2mm; }
.figures small { display:block; font-size:20pt; line-height:1.2; color:var(--soft); margin-top:2.5mm; }

/* Evidence */
.evidence { display:grid; grid-template-columns:repeat(3, 1fr); margin:11mm 40mm 0; border-top:1.2mm solid var(--ink); }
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
.note { font-size:23pt; line-height:1.25; color:var(--soft); margin-top:3mm; }

/* Limits and footer */
.limits { margin:11mm 40mm 0; display:grid; grid-template-columns:auto 1fr; gap:10mm; align-items:start;
  border-top:1.2mm solid var(--ink); padding-top:5mm; }
.limits h2 { font-size:44pt; background:var(--yellow); padding:1mm 4mm 2mm; }
.limits ul { list-style:none; padding:0; display:grid; grid-template-columns:1fr 1fr; gap:2mm 14mm; font-size:25pt; line-height:1.22; }
.limits li { padding-left:6mm; text-indent:-6mm; }
.limits li::before { content:"\\2013\\00a0\\00a0"; }
footer { margin:auto 40mm 0; display:flex; justify-content:space-between; align-items:center; gap:20mm;
  font-size:25pt; line-height:1.25; padding:6mm 0 30mm; }
footer .where { font-size:34pt; font-weight:700; font-stretch:75%; }
.qr { width:42mm; height:42mm; flex:none; fill:var(--ink); }
"""


def holes() -> str:
    """The pegboard: a hole every 25.4 mm, as on a workshop board, drawn as vector circles."""
    return (
        '<svg class="holes" aria-hidden="true"><defs><pattern id="peg" width="25.4mm" height="25.4mm" patternUnits="userSpaceOnUse">'
        '<circle cx="12.7mm" cy="12.7mm" r="2.4mm" fill="#13308f"/></pattern></defs>'
        '<rect width="100%" height="100%" fill="url(#peg)"/></svg>'
    )


def task_drawing() -> str:
    """At actual size: a protocol curve (paths.PathRanges), the disk, and the 2.5 cm success band."""
    span, bend, reach, radius = 140.0, 40.0, 25.0, base.DISK_MM / 2
    curve = "M" + "L".join(f"{span * u:.1f},{-bend * np.sin(np.pi * u):.1f}" for u in np.linspace(0, 1, 61))
    x, y, w, h = -reach - 2, -bend - reach - 2, span + 2 * reach + 4, bend + 2 * reach + 4
    return (
        f'<svg class="task" viewBox="{x:.0f} {y:.0f} {w:.0f} {h:.0f}" style="width:{w:.0f}mm;height:{h:.0f}mm">'
        f'<path class="reach" d="{curve}"/><path class="route" d="{curve}"/>'
        f'<circle class="goal" cx="{span:.0f}" cy="0" r="{radius}"/><circle class="disk" cx="0" cy="0" r="{radius}"/></svg>'
    )


def page() -> str:
    data = base.study()
    disk = base.DISK_MM / SCALE
    tools = base.tool_cells(data, SCALE)

    # README v5 and v10, "All 48".
    made_it_work = base.bars([
        ("16 training tools", 59.0, False), ("64 tools", 78.0, False), ("256 tools", 76.0, False),
        ("1,024 tools", 78.7, False), ("256, some longer", 82.1, False), ("final policy", 89.4, True),
    ])  # fmt: skip
    # README v5, "All 48".
    few = base.bars([("memory alone", 41.7, False), ("shape alone", 41.3, False), ("both", 59.0, True)])
    many = base.bars([("memory alone", 61.0, False), ("shape alone", 75.8, False), ("both", 76.0, True)])
    # README v16 paths: one path family against varied paths.
    turned45 = base.bars([("usual practice", 55.6, False), ("varied paths", 92.3, True)])
    turned90 = base.bars([("usual practice", 0.1, False), ("varied paths", 66.5, True)])
    five = base.bars([("usual practice", 59.6, False), ("varied paths", 81.4, True)])

    body = f"""
<section class="board">{holes()}
<div class="top"><span class="project">Geometry-aware pushing with unseen tools</span><span>{data["authors"]}</span></div>
<h1>Hand the robot a tool it has never seen. It still pushes the disk along its path <b>{data["mean_new"]:.0f} %</b> of the time.</h1>
<p class="sub">One policy, {len(data["new"])} tools unlike any it trained with, 768 test pushes each, in simulation.</p>
<div class="setup">
<div>
<p><b>The task.</b> A Franka arm holds a rigid tool and pushes a 3 cm disk along a straight or curved path. A push counts when the disk stays within 2.5 cm of the path to the end. The tool changes from push to push.</p>
<p><b>What the policy knows.</b> 64 points on the tool&rsquo;s surface, the positions of arm, disk and path, and its memory of the push so far (an LSTM). Trained with PPO on 256 generated tools in 16,384 simulated worlds at once.</p>
</div>
<figure>{task_drawing()}<figcaption>Actual size: the disk, a curved path and the band it must stay within.</figcaption></figure>
<figure class="robot"><img src="{data["scene"]}" alt="Simulated Franka arm pushing a disk with a mounted tool"><figcaption>The arm, a tool, the disk, its path.</figcaption></figure>
</div>
<div class="wall-head">
<h2>{data["good"]} of these {len(data["ranked"])} test tools work<br>at least 80 % of the time.</h2>
<p class="legend">From best to worst, at 1 : {SCALE:g} on the mount the robot holds; <i class="disk" style="width:{disk:.2f}mm;height:{disk:.2f}mm"></i>is the disk. White: 80 % or more; yellow: below. <i class="hollow"></i>ordinary tools for comparison ({len(data["control"])}); the other {len(data["new"])} have heads and structures the training generator cannot make, or are everyday objects.</p>
</div>
<div class="grid">
{tools}
</div>
</section>

<section class="scope">
<div class="scope-head"><h2>From a course proposal to a 15-step study</h2><p>Under each number: what the proposal planned.</p></div>
<div class="figures">
<div><b>96</b><p>test tools never used in training, 12 of them everyday objects</p><small>Proposed: held-out tools and two new families</small></div>
<div><b>3</b><p>ways to know the tool compared: its shape, memory, both; plus a distilled student</p><small>Proposed: one shape-conditioned policy</small></div>
<div><b>1,024</b><p>generated training tools in the largest bank; also 16, 64 and 256</p><small>Proposed: random tools</small></div>
<div><b>9</b><p>object variants: size, mass, friction, square, rectangle, hexagon</p><small>Proposed: cube, cylinder, cross</small></div>
<div><b>8</b><p>kinds of path, up to 22 cm long and turned up to 90&deg;</p><small>Proposed: a target path</small></div>
<div><b>15</b><p>protocols, each fixed in the repository before its results, with intervals</p><small>Proposed: three experiments</small></div>
</div>
</section>

<section class="evidence">
<article>
<h2>What made it work?</h2>
<div class="chart"><div class="group">Trained with</div>{made_it_work}</div>
<p class="answer">From 16 to 64 tools: +19 [11 to 26]. Longer tools: +6 [1 to 11]. A better-informed critic and a tightening tolerance: +7 [4 to 11].</p>
<p class="note">Success on 48 earlier test tools. 10 training runs for the first bar, 3 for the others.</p>
</article>
<article>
<h2>Shape, memory, or both?</h2>
<div class="chart"><div class="group">16 training tools</div>{few}<div class="group">256 training tools</div>{many}</div>
<p class="answer">With few tools, both together lead by 17 points; with 256, shape alone catches up. Both are used: a wrong shape costs 52 to 75 points, a cleared memory 58 to 80.</p>
<p class="note">Same 48 test tools; the two probes on 16 of them.</p>
</article>
<article>
<h2>Can it learn new directions?</h2>
<div class="chart"><div class="group">Path turned 45&deg;</div>{turned45}<div class="group">Path turned 90&deg;</div>{turned90}<div class="group">Five new kinds of path</div>{five}</div>
<p class="answer">Practising varied paths opens directions it never managed, at a cost of 3 points on the usual paths.</p>
<p class="note">Final recipe with and without varied paths, 48 test tools, 3 training runs.</p>
</article>
</section>

<section class="limits">
<h2>Limits</h2>
<ul>
<li>Simulation only; no real robot yet.</li>
<li>A 2 cm disk instead of 3 cm: 62 %.</li>
<li>Two rakes stay near half (48 %, 55 %); why was not analysed.</li>
<li>Most results from 3 training runs; the earlier test tools also guided design choices.</li>
</ul>
</section>

<footer>
<p><span class="where">{data["repository"]}</span><br>Code, protocols, every number with its interval, and an interactive lecture through the study.<br>Robot Perception and Learning, National Taiwan University &nbsp;·&nbsp; Prof. Tsung-Wei Ke &nbsp;·&nbsp; 28 December 2026</p>
{base.qr_svg("https://" + data["repository"])}
</footer>
"""
    return base.document(CSS, body)


CHECK = """() => {
  const mm = px => Math.round(px * 25.4 / 96);
  const box = e => e.getBoundingClientRect();
  return {
    'space under the footer text mm': mm(innerHeight - box(document.querySelector('footer p')).bottom),
    'gap above the footer mm': mm(box(document.querySelector('footer')).top - box(document.querySelector('.limits')).bottom),
    'font': document.fonts.check('30pt Bahnschrift') ? 'Bahnschrift' : 'FALLBACK FONT',
    'clipped': [...document.querySelectorAll('.name, .bar-value, .top span, h1, h2, .figures b')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.slice(0, 30)),
    'outside its box': [...document.querySelectorAll('.bar-value, .name, .tool, .rate')].filter(e => box(e).right > box(e.closest('article, .cell')).right + 1 || box(e).left < box(e.closest('article, .cell')).left - 1).map(e => e.textContent.trim().slice(0, 20) || 'tool'),
    'board cut off mm': mm(document.querySelector('.board').scrollHeight - document.querySelector('.board').clientHeight),
    'overlapping tools': (() => { const t = [...document.querySelectorAll('.cell')]; let n = 0;
      t.forEach((a, i) => t.slice(i + 1).forEach(b => { const p = box(a), q = box(b); if (p.left < q.right - 1 && q.left < p.right - 1 && p.top < q.bottom - 1 && q.top < p.bottom - 1) n++; })); return n; })(),
  };
}"""


def main() -> None:
    from playwright.sync_api import sync_playwright

    html = OUT / "pegboard-poster.html"
    pdf = OUT / "pegboard-poster.pdf"
    html.write_text(page(), encoding="utf-8")
    chrome = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"] if os.path.exists(p)), None)
    pixels = [round(side / 25.4 * 96) for side in base.SHEET]
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=chrome)
        tab = browser.new_page(viewport={"width": pixels[0], "height": pixels[1]})
        tab.goto(html.as_uri())
        tab.wait_for_timeout(500)
        report = tab.evaluate(CHECK)
        print(report)
        assert report["font"] == "Bahnschrift", "the Bahnschrift font is missing: the layout was set with it"
        assert report["gap above the footer mm"] >= 0 and report["space under the footer text mm"] >= 20, report
        assert not report["clipped"] and not report["outside its box"] and not report["overlapping tools"] and report["board cut off mm"] <= 0, report
        tab.pdf(path=str(pdf), width=f"{base.SHEET[0]}mm", height=f"{base.SHEET[1]}mm", print_background=True, prefer_css_page_size=True)
        browser.close()
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "50", "-png", "-singlefile", str(pdf), str(OUT / "pegboard-preview")], check=True, capture_output=True)
    if shutil.which("pdfinfo") and shutil.which("pdffonts"):
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout
        facts = dict(line.split(":", 1) for line in info.splitlines() if ":" in line)
        used = sorted({line.split()[0].split("+")[-1] for line in fonts.splitlines()[2:]})
        print({"pages": facts["Pages"].strip(), "page size": facts["Page size"].strip(), "fonts": used})
        assert facts["Pages"].strip() == "1", "the poster no longer fits on one page"
        assert used == ["Bahnschrift"], f"a character is missing in Bahnschrift and was set in another font: {used}"


if __name__ == "__main__":
    main()

"""Revised version of the group's A0 poster (poster/geometry-aware-pushing-poster.pdf).

Follows the course's poster guide ("How to design an academic poster", NTU CSIE): ISO A0
portrait, title 72 pt, section titles 52 pt, body text 34 pt, the file named EV_group13.pdf,
a method diagram, rollout frames as qualitative results, and tables with arrows that say
which way is better, the best value in bold and the second underlined. Every claim is worded
as README.md states it. The original build (poster/build_poster.py) is not touched.

Writes, next to this file:
    EV_group13.pdf          the print file: one ISO A0 portrait page (841 x 1189 mm)
    revised-poster.html     the page the PDF is printed from
    revised-preview.png     the PDF rendered at 50 dpi
    revised/*.svg           the charts, drawn at the size they are printed
    revised/rollout_*.png   frames taken from lecture/media/1_steps.mp4

An institution logo is placed in the header if poster/assets/ntu-logo.png (or .svg) exists.

Run from the repository root:
    python poster/redesign/build_revised.py

Numbers: README.md (protocol noted at each chart), the original poster's chart data
(poster/generate_charts.py) and lecture/data/novel_results.json for single tools.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_poster as base  # noqa: E402

OUT = Path(__file__).resolve().parent
CHARTS = OUT / "revised"
PDF_NAME = "EV_group13.pdf"  # the file name the course asks for: EV_groupX.pdf
VIDEO = base.REPO / "lecture" / "media" / "1_steps.mp4"
LOGOS = [base.REPO / "poster" / "assets" / f"ntu-logo.{ext}" for ext in ("svg", "png")]

# One colour per policy, used the same way in every chart; grey for anything else.
OURS, OURS_LT, SHAPE, MEM = "#4338ca", "#a5b4fc", "#ea580c", "#0d9488"
GREY, GREY_LT, INK, SUB, GRID = "#64748b", "#cbd5e1", "#0f172a", "#475569", "#e2e8f0"
TICK, NOTE = 24, 24  # pt at print size

for name in ("segoeui", "segoeuib"):
    fm.fontManager.addfont(f"C:/Windows/Fonts/{name}.ttf")
plt.rcParams.update({
    "font.family": "Segoe UI", "svg.fonttype": "path", "axes.edgecolor": GREY_LT, "axes.linewidth": 1.4,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "axes.labelsize": TICK, "axes.labelcolor": SUB, "legend.fontsize": TICK, "legend.frameon": False,
    "lines.solid_capstyle": "round",
})  # fmt: skip
MINUS = "\u2212"


def signed(value: float) -> str:
    return f"{value:+.1f}".replace("-", MINUS)


def whole(value: float) -> str:
    """Round half up (66.5 -> 67), as the text does; Python's format rounds half to even."""
    return str(int(value + 0.5))


# ---------------------------------------------------------------------------------------------
# Charts, each drawn at its printed size in mm so that 24 pt in matplotlib is 24 pt on paper.
# ---------------------------------------------------------------------------------------------
def figure(width, height, left, bottom, right=4, top=4):
    """A figure of width x height mm with one axes inset by the given margins in mm."""
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    ax = fig.add_axes([left / width, bottom / height, 1 - (left + right) / width, 1 - (bottom + top) / height])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=6, width=1.4)
    return fig, ax


def save(fig, name):
    CHARTS.mkdir(exist_ok=True)
    fig.savefig(CHARTS / f"{name}.svg", format="svg", facecolor="white")
    plt.close(fig)
    width, height = (v * 25.4 for v in fig.get_size_inches())
    return f'<img class="chart" src="revised/{name}.svg" style="width:{width:.1f}mm;height:{height:.1f}mm" alt="">'


def chart_ablation():
    """v3: the four PointNet factors, change on the unseen families with 95 % intervals."""
    fig, ax = figure(166, 82, 74, 21, right=6)
    names = ["points resampled", "PointNet pooling", "128 vs. 64 points", "exact normals"]
    delta, low, high = [14.4, 9.7, 2.3, -11.7], [8.6, 3.8, -5.9, -18.1], [19.6, 16.0, 10.3, -5.3]
    y = np.arange(4)[::-1]
    ax.grid(axis="x", color=GRID, lw=1)
    ax.axvline(0, color=INK, lw=1.4)
    ax.barh(y, delta, 0.58, color=[OURS, OURS, GREY_LT, GREY], zorder=3)
    ax.errorbar(delta, y, xerr=[np.subtract(delta, low), np.subtract(high, delta)], fmt="none", ecolor=INK, elinewidth=1.5, capsize=5, zorder=4)
    for yy, d, lo, hi in zip(y, delta, low, high):
        ax.text(hi + 1.2 if d > 0 else lo - 1.2, yy, signed(d), va="center", ha="left" if d > 0 else "right", fontsize=NOTE, fontweight="bold", color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(-36, 36)
    ax.set_xticks([-20, 0, 20], [f"{MINUS}20", "0", "+20"])
    ax.set_xlabel("change in success (points)")
    return save(fig, "ablation")


def chart_probes():
    """v6: one input removed or wrong, change in success on the held-out tools (256-tool policies)."""
    fig, ax = figure(166, 82, 72, 21, right=26)
    names = ["head only", "support only", "wrong tool\u2019s points", "memory cleared"]
    ours, shape = [-0.5, -18.3, -75.4, -80.0], [-10.6, -37.3, -83.9, None]
    y = np.arange(4)[::-1]
    ax.grid(axis="x", color=GRID, lw=1)
    ax.axvline(0, color=INK, lw=1.4)
    ax.barh(y, ours, 0.58, color=OURS, zorder=3)
    ax.scatter([v for v in shape if v is not None], [yy for yy, v in zip(y, shape) if v is not None], s=160, facecolor="white", edgecolor=SHAPE, lw=3, zorder=5)
    for yy, v in zip(y, ours):
        ax.text(3, yy, f"{MINUS}{abs(v):.1f}" if abs(v) < 1 else f"{MINUS}{abs(v):.0f}", va="center", ha="left", fontsize=NOTE, fontweight="bold", color=OURS)
    ax.set_yticks(y, names)
    ax.set_xlim(-95, 0)
    ax.set_xticks([-80, -40, 0], [f"{MINUS}80", f"{MINUS}40", "0"])
    ax.set_xlabel("change in success (points)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return save(fig, "probes")


def chart_memory():
    """v6: success when the memory is kept for only the last few seconds."""
    fig, ax = figure(338, 84, 34, 21, right=6)
    window = [0.02, 0.1, 0.2, 0.5, 1.0, 2.0]
    ax.grid(axis="y", color=GRID, lw=1)
    ax.axvspan(0.5, 2.0, color="#eef2ff", zorder=0)
    ax.plot(window, [-80.0, -36.8, -11.4, -2.9, -1.0, -0.6], "-o", color=OURS, lw=3.4, ms=10, label="shape + memory: 0.5 s is enough")
    ax.plot(window, [-76.0, -55.3, -34.1, -11.5, -4.2, -1.5], "-s", color=MEM, lw=3.4, ms=10, label="memory only: needs 1\u20132 s")
    ax.set_xlim(-0.03, 2.05)
    ax.set_ylim(-88, 6)
    ax.set_yticks([-80, -40, 0], [f"{MINUS}80", f"{MINUS}40", "0"])
    ax.set_xlabel("memory kept (seconds)")
    ax.set_ylabel("change (points)")
    ax.legend(loc="lower right", handlelength=1.6)
    return save(fig, "memory")


def chart_scale():
    """v5: the three ways to know the tool, with 16 and with 256 training tools."""
    fig, ax = figure(140, 118, 24, 25, right=2)
    arms = [("both", [59.0, 76.0], [3.8, 4.2], OURS, 85.5, 62.0), ("shape", [41.3, 75.8], [2.5, 5.8], SHAPE, 70.5, 35.0),
            ("memory", [41.7, 61.0], [11.4, 9.1], MEM, 55.0, 48.0)]  # fmt: skip
    ax.grid(axis="y", color=GRID, lw=1)
    for i, (name, values, sd, colour, right, left) in enumerate(arms):
        x = np.array([0.0, 1.0]) + (i - 1) * 0.03
        ax.errorbar(x, values, sd, color=colour, lw=3.4, marker="o", ms=11, mec="white", mew=1.5, capsize=5, zorder=4 + (name == "both"))
        ax.text(1.1, right, f"{name}\n{values[1]:.1f}", va="center", linespacing=1.0, fontsize=NOTE, fontweight="bold", color=colour)
        ax.text(-0.1, left, f"{values[0]:.1f}", va="center", ha="right", fontsize=NOTE, fontweight="bold", color=colour)
    ax.set_xlim(-0.62, 1.75)
    ax.set_ylim(25, 95)
    ax.set_xticks([0, 1], ["16 tools", "256 tools"])
    ax.set_ylabel("success, 48 test tools (%)")
    return save(fig, "scale")


def chart_progress():
    """v4, v5 and v10: how the training recipe raised success, all 48 tools and the 14 longest."""
    fig, ax = figure(146, 118, 16, 25, right=2)
    stages = ["16", "64", "256", "256\nlong", "final"]
    all48, sd, reach = [59.0, 78.0, 76.0, 82.1, 89.4], [3.8, 7.7, 4.2, 3.8, 1.7], [30.8, 62.8, 58.6, 73.3, 81.6]
    x, w = np.arange(5), 0.4
    ax.grid(axis="y", color=GRID, lw=1)
    ax.bar(x - w / 2, all48, w, color=[OURS_LT] * 4 + [OURS], zorder=3, label="all 48 test tools")
    ax.errorbar(x - w / 2, all48, sd, fmt="none", ecolor=INK, elinewidth=1.4, capsize=3, zorder=4)
    ax.bar(x + w / 2, reach, w, color=[GREY_LT] * 4 + [GREY], zorder=3, label="14 longest-reach")
    for i in range(5):
        ax.text(i - w / 2, all48[i] + sd[i] + 1.5, f"{all48[i]:.0f}", ha="center", fontsize=NOTE - 2, fontweight="bold", color=OURS if i == 4 else INK)
    ax.set_xticks(x, stages)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.08), handlelength=1.0, labelspacing=0.15)
    return save(fig, "progress")


def chart_new_tools():
    """v12: the 40 new tools and 8 controls, final policy against the single-input policies."""
    fig, ax = figure(142, 118, 16, 25, right=2)
    groups = ["ctrl\n8", "heads\n16", "struct.\n12", "every-\nday 12", "new\n40"]
    final, shape, memory = [92.7, 83.7, 89.3, 89.3, 87.1], [87.7, 74.1, 67.4, 80.5, 74.0], [68.2, 54.7, 67.8, 63.9, 61.4]
    x = np.arange(5)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.bar(x, final, 0.62, color=[GREY_LT] + [OURS_LT] * 3 + [OURS], zorder=3)
    ax.plot(x, shape, "-D", color=SHAPE, lw=2.8, ms=10, mec="white", zorder=5)
    ax.plot(x, memory, "-s", color=MEM, lw=2.8, ms=10, mec="white", zorder=5)
    for i, v in enumerate(final):
        ax.text(i, v + 1.2, f"{v:.0f}", ha="center", fontsize=NOTE - 2, fontweight="bold", color=OURS if i == 4 else INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(40, 100)
    ax.set_yticks([40, 60, 80, 100])
    return save(fig, "new_tools")


def chart_objects():
    """v11: the final policy with objects it never trained with, change from 89.4 %."""
    fig, ax = figure(166, 124, 52, 21, right=4)
    names = ["300 g", "4 cm disk", "hexagon", "square", "50 g", "rectangle", "friction 1.5", "friction 0.4", "2 cm disk"]
    delta = [4.0, 1.7, -1.7, -3.9, -4.2, -5.4, -6.5, -10.7, -26.1]
    y = np.arange(9)[::-1]
    ax.grid(axis="x", color=GRID, lw=1)
    ax.axvline(0, color=INK, lw=1.4)
    ax.barh(y, delta, 0.62, color=[OURS if d > -10 else GREY for d in delta], zorder=3)
    for yy, d in zip(y, delta):
        ax.text(d + (0.8 if d > 0 else -0.8), yy, signed(d), va="center", ha="left" if d > 0 else "right", fontsize=NOTE - 2, fontweight="bold", color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(-42, 13)
    ax.set_xticks([-20, -10, 0], [f"{MINUS}20", f"{MINUS}10", "0"])
    ax.set_xlabel("change in success (points)")
    return save(fig, "objects")


def chart_paths():
    """v14 and v16: kinds of path, the final policy (one path family) against varied-path training."""
    fig, ax = figure(264, 124, 24, 25, right=2)
    kinds = ["usual", "long\nstraight", "long\ncurve", "S-curve\n(unseen)", "sharp\ncurve", "turned\n45\u00b0", "turned\n90\u00b0"]
    one, varied = [89.4, 84.1, 78.4, 85.0, 79.9, 55.6, 0.1], [86.0, 79.6, 80.3, 84.4, 88.1, 92.3, 66.5]
    x, w = np.arange(7), 0.4
    ax.grid(axis="y", color=GRID, lw=1)
    ax.bar(x - w / 2, one, w, color=GREY_LT, zorder=3, label="final policy (one path family)")
    ax.bar(x + w / 2, varied, w, color=OURS, zorder=3, label="trained on varied paths")
    for i in range(7):
        ax.text(i - w / 2, one[i] + 1.5, whole(one[i]), ha="center", fontsize=NOTE - 3, color=SUB)
        ax.text(i + w / 2, varied[i] + 1.5, whole(varied[i]), ha="center", fontsize=NOTE - 3, fontweight="bold", color=OURS)
    ax.set_xticks(x, kinds)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("success (%)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.08), handlelength=1.0, columnspacing=1.2)
    return save(fig, "paths")


# ---------------------------------------------------------------------------------------------
# Method diagram and rollout frames
# ---------------------------------------------------------------------------------------------
def diagram() -> str:
    """The final policy: the tool's points through PointNet, joined with the state, into the LSTM."""
    font = 8.47  # 24 pt in mm

    def box(x, y, w, h, lines, stroke, fill):
        text = "".join(
            f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + (i - (len(lines) - 1) / 2) * font * 1.15 + font * 0.35:.1f}" '
            f'text-anchor="middle" font-weight="{700 if i == 0 else 400}">{line}</text>'
            for i, line in enumerate(lines)
        )
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2.5" fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>{text}'

    def arrow(points, colour=INK):
        d = "M" + "L".join(f"{px},{py}" for px, py in points)
        return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="0.9" marker-end="url(#head)"/>'

    parts = [
        '<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
        f'<path d="M0,0L10,5L0,10z" fill="{INK}"/></marker></defs>',
        box(0, 0, 104, 24, ["tool: 64 points", "on its surface"], SHAPE, "#fff7ed"),
        box(126, 0, 88, 24, ["PointNet", "\u2192 64-D shape"], SHAPE, "#fff7ed"),
        box(0, 36, 104, 24, ["arm, disk and", "next 4 path points"], GREY, "#f8fafc"),
        box(236, 18, 102, 24, ["LSTM", "256 units (memory)"], MEM, "#f0fdfa"),
        box(236, 62, 102, 24, ["MLP actor", "\u2192 hand pose, 50 Hz"], OURS, "#eef2ff"),
        box(0, 80, 214, 24, ["simulated Franka, tool and disk", "MuJoCo Warp, 16,384 worlds in parallel"], GREY, "#f8fafc"),
        arrow([(104, 12), (125, 12)]),
        arrow([(214, 12), (225, 12), (225, 26), (235, 26)]),
        arrow([(104, 48), (225, 48), (225, 34), (235, 34)]),
        arrow([(287, 42), (287, 61)]),
        arrow([(287, 86), (287, 92), (215, 92)]),
        arrow([(52, 80), (52, 61)]),
    ]
    return (
        '<svg class="diagram" viewBox="-1 -1 340 106" style="width:338mm;height:105.4mm;display:block" '
        f'font-family="Segoe UI" font-size="{font}" fill="{INK}">' + "".join(parts) + "</svg>"
    )


def rollout_frames(tab) -> list[Path]:
    """The last frame of 1_steps.mp4: tool 402 under four training stages, cropped into its four panels."""
    CHARTS.mkdir(exist_ok=True)
    paths = [CHARTS / f"rollout_{i}.png" for i in range(4)]
    if all(p.exists() for p in paths):
        return paths
    page = CHARTS / "_frame.html"
    page.write_text(f'<body style="margin:0"><video id=v src="{VIDEO.as_uri()}" muted preload=auto></video></body>')
    tab.goto(page.as_uri())
    size = tab.evaluate("""async () => { const v = document.getElementById('v');
      await new Promise(r => { if (v.readyState >= 1) r(); else v.onloadedmetadata = r; });
      v.currentTime = v.duration * 0.97; await new Promise(r => v.onseeked = r);
      return [v.videoWidth, v.videoHeight]; }""")
    full = CHARTS / "_frame.png"
    tab.locator("#v").screenshot(path=str(full))
    image = Image.open(full).convert("RGB")
    assert image.size == tuple(size), (image.size, size)
    w, h = size[0] // 2, size[1] // 2
    header = round(h * 0.19)  # each panel's black label bar
    for i, p in enumerate(paths):
        x, y = (i % 2) * w, (i // 2) * h
        image.crop((x, y + header, x + w, y + h)).save(p)
    page.unlink()
    full.unlink()
    return paths


# ---------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------
CSS = """
@page { size: 841mm 1189mm; margin: 0; }
:root { --ink:#0f172a; --sub:#475569; --rule:#cbd5e1; --ours:#4338ca; --ours-lt:#eef2ff; --shape:#ea580c; --mem:#0d9488;
  --navy:#111a33; --amber:#b45309; }
* { box-sizing:border-box; margin:0; padding:0; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
body { width:841mm; height:1189mm; overflow:hidden; display:flex; flex-direction:column; background:#fff; color:var(--ink);
  font-family:"Segoe UI", sans-serif; font-size:34pt; line-height:1.24; }
b { font-weight:700; }

header { background:var(--navy); color:#fff; padding:9mm 22mm 8mm; display:flex; gap:12mm; align-items:center;
  border-bottom:2.2mm solid var(--ours); }
header .text { flex:1; }
.badge { font-size:24pt; font-weight:700; letter-spacing:.05em; color:#a5b4fc; }
h1 { font-size:72pt; line-height:1.06; letter-spacing:-.01em; margin-top:1.5mm; }
.finding { font-size:36pt; line-height:1.2; margin-top:3mm; }
.finding b { color:#c7d2fe; white-space:nowrap; }
.people { font-size:28pt; line-height:1.25; margin-top:3mm; color:#cbd5e1; }
.people b { color:#fff; }
.side { flex:none; display:flex; flex-direction:column; gap:5mm; align-items:stretch; width:150mm; }
.logo { background:#fff; border-radius:2mm; padding:3mm; display:flex; justify-content:center; }
.logo img { max-height:42mm; max-width:140mm; }
.code { display:flex; gap:5mm; align-items:center; background:#fff; color:var(--ink); padding:4mm; border-radius:2mm; }
.code .qr { width:44mm; height:44mm; flex:none; fill:var(--ink); }
.code p { font-size:22pt; line-height:1.25; }
.code p b { display:block; font-size:22pt; }
.code p b span { white-space:nowrap; }

.hero { display:grid; grid-template-columns:1.25fr 1fr 1fr 1.15fr; margin:12mm 22mm 0; border-bottom:.6mm solid var(--rule); }
.hero div { padding:0 6mm 5mm; border-left:.6mm solid var(--rule); }
.hero div:first-child { padding-left:0; border-left:0; }
.hero strong { display:block; font-size:80pt; line-height:1.05; font-weight:700; color:var(--ours); white-space:nowrap; }
.hero p { font-size:28pt; line-height:1.2; }

main { display:grid; grid-template-columns:338mm 1fr; gap:0 14mm; margin:12mm 22mm 0; }
.col > section + section { margin-top:9mm; }
h2 { font-size:52pt; line-height:1.05; display:flex; align-items:baseline; gap:4mm; padding-bottom:1.5mm; border-bottom:.8mm solid var(--ink); margin-bottom:3mm; }
h2 span { font-size:36pt; color:var(--ours); }
h3 { font-size:30pt; line-height:1.15; font-weight:700; margin-bottom:1mm; }
h3 small { font-weight:400; color:var(--sub); font-size:24pt; }
ul.points { list-style:none; }
ul.points li { padding-left:7mm; text-indent:-7mm; margin-top:1.5mm; }
ul.points li::before { content:"\\25AA\\00a0\\00a0"; color:var(--ours); }
.question { padding:2mm 0 2mm 6mm; border-left:1.6mm solid var(--ours); margin-bottom:2mm; }
.task { display:grid; grid-template-columns:150mm 1fr; gap:6mm; align-items:end; margin:3mm 0 0; }
.task img { width:150mm; height:84mm; object-fit:cover; display:block; }
.caption { font-size:24pt; line-height:1.2; color:var(--sub); margin-top:1.5mm; }
.drawing .reach { fill:none; stroke:#e0e7ff; stroke-width:50; stroke-linecap:round; stroke-linejoin:round; }
.drawing .route { fill:none; stroke:var(--ours); stroke-width:1.4; stroke-dasharray:5 3.5; }
.drawing .disk { fill:var(--shape); }
.drawing .goal { fill:none; stroke:var(--shape); stroke-width:1.2; }
.note { font-size:26pt; line-height:1.22; color:var(--sub); margin-top:2mm; }
.note b { color:var(--ink); }

table { border-collapse:collapse; width:100%; font-size:27pt; line-height:1.15; }
th { text-align:left; font-weight:700; border-bottom:.6mm solid var(--ink); padding:.8mm 1.5mm 1.2mm; vertical-align:bottom; }
td { padding:.9mm 1.5mm; border-bottom:.3mm solid var(--rule); vertical-align:top; }
td.n, th.n { text-align:right; white-space:nowrap; }
td.c, th.c { text-align:center; }
td u { text-decoration-thickness:.5mm; text-underline-offset:1mm; }
tr.ours td { background:var(--ours-lt); color:var(--ours); }
.dot { display:inline-block; width:5mm; height:5mm; border-radius:50%; margin-right:2mm; vertical-align:0; }

.pair { display:flex; justify-content:space-between; gap:3mm; }
.figure + .figure { margin-top:2mm; }
.chart { display:block; }
.key { font-size:24pt; line-height:1.15; color:var(--sub); }
.key i { font-style:normal; }
.key .diamond { display:inline-block; width:4.2mm; height:4.2mm; background:var(--shape); transform:rotate(45deg); margin:0 1mm 0 3mm; }
.key .square { display:inline-block; width:4.6mm; height:4.6mm; background:var(--mem); margin:0 1mm 0 3mm; }
.key .ring { display:inline-block; width:4.6mm; height:4.6mm; border:.8mm solid var(--shape); border-radius:50%; margin:0 1mm 0 3mm; }
.key .bar { display:inline-block; width:5.5mm; height:5mm; background:var(--ours); vertical-align:-.3mm; margin-right:1mm; }
.row3 { display:flex; justify-content:space-between; gap:2mm; }
.frames { display:grid; grid-template-columns:repeat(4, 1fr); gap:2mm; margin-top:2mm; }
.frames img { width:100%; display:block; }
.frames p { font-size:24pt; line-height:1.15; color:var(--sub); }
.frames p b { font-size:30pt; color:var(--amber); }
.frames .best b { color:var(--ours); }

.wide { margin:18mm 22mm 0; }
.close { display:grid; grid-template-columns:1fr 1fr 1fr; gap:0 10mm; }
.close h2 { grid-column:1 / -1; }
.close h3 { font-size:34pt; }
.limits h2 span { color:var(--amber); }
.limits ul.points li::before { color:var(--amber); }
footer { margin:auto 22mm 0; padding:3mm 0 14mm; border-top:.6mm solid var(--rule); font-size:20pt; line-height:1.25; color:var(--sub); }
footer b { color:var(--ink); }
"""


def task_drawing() -> str:
    """At actual size: a protocol curve (paths.PathRanges), the disk, and the 2.5 cm success band."""
    span, bend, reach, radius = 140.0, 40.0, 25.0, base.DISK_MM / 2
    curve = "M" + "L".join(f"{span * u:.1f},{-bend * np.sin(np.pi * u):.1f}" for u in np.linspace(0, 1, 61))
    x, y, w, h = -reach - 2, -bend - reach - 2, span + 2 * reach + 4, bend + 2 * reach + 4
    return (
        f'<svg class="drawing" viewBox="{x:.0f} {y:.0f} {w:.0f} {h:.0f}" style="width:{w:.0f}mm;height:{h:.0f}mm;display:block">'
        f'<path class="reach" d="{curve}"/><path class="route" d="{curve}"/>'
        f'<circle class="goal" cx="{span:.0f}" cy="0" r="{radius}"/><circle class="disk" cx="0" cy="0" r="{radius}"/></svg>'
    )


def logo() -> str:
    found = next((p for p in LOGOS if p.exists()), None)
    if found is None:
        print(f"No logo: put the NTU logo at {LOGOS[1]} (or .svg) to show it in the header.")
        return ""
    return f'<div class="logo"><img src="{found.as_uri()}" alt="National Taiwan University"></div>'


def page(frames: list[Path]) -> str:
    data = base.study()
    good_new = sum(data["success"][seed] >= 80 for seed in data["new"])
    assert good_new == 33 and round(data["mean_new"], 1) == 87.1, (good_new, data["mean_new"])
    assert round(data["success"]["7202"]) == 55 and round(data["success"]["7203"]) == 48
    charts = {name: fn() for name, fn in [("ablation", chart_ablation), ("probes", chart_probes), ("memory", chart_memory),
              ("scale", chart_scale), ("progress", chart_progress), ("new_tools", chart_new_tools),
              ("objects", chart_objects), ("paths", chart_paths)]}  # fmt: skip
    dot = lambda colour: f'<i class="dot" style="background:{colour}"></i>'  # noqa: E731
    yes, no = "&#10003;", "&ndash;"
    stages = [("16 tools", "0 %"), ("256 tools", "30 %"), ("longer tools", "78 %"), ("final", "86 %")]
    rollout = "\n".join(
        f'<div class="{"best" if i == 3 else ""}"><img src="revised/{p.name}" alt=""><p><b>{rate}</b> {name}</p></div>'
        for i, (p, (name, rate)) in enumerate(zip(frames, stages))
    )

    body = f"""
<header>
<div class="text">
<p class="badge">FINAL PROJECT &nbsp;&middot;&nbsp; GROUP 13 &nbsp;&middot;&nbsp; ROBOT PERCEPTION AND LEARNING</p>
<h1>Geometry-Aware Robotic Pushing Across Unseen End-Effectors</h1>
<p class="finding">Seeing the tool&rsquo;s shape and remembering the last second of contact lets one policy push with tools it never trained on: <b>89 %</b> on 48 test tools, <b>87 %</b> on 40 new designs.</p>
<p class="people"><b>{data["authors"]}</b><br>National Taiwan University &nbsp;|&nbsp; Instructor: Prof. Tsung-Wei Ke &nbsp;|&nbsp; 28 December 2026</p>
</div>
<div class="side">{logo()}
<div class="code">{base.qr_svg("https://" + data["repository"])}<p><b>{data["repository"].replace("/geometry", "/<br><span>geometry")}</span></b>Code, 15 protocols, interactive 3D lecture: live demo here.</p></div>
</div>
</header>

<section class="hero">
<div><strong>59 &rarr; 89 %</strong><p>on 48 test tools: more and longer training tools, a privileged critic, a curriculum</p></div>
<div><strong>87.1 %</strong><p>on 40 new tools the generator cannot make; {good_new} of 40 at &ge; 80 %</p></div>
<div><strong>0.5 s</strong><p>of memory is enough when the policy also sees the shape</p></div>
<div><strong>0 &rarr; 67 %</strong><p>on paths turned 90&deg;, after training on varied paths</p></div>
</section>

<main>
<div class="col">
<section>
<h2><span>01</span>Problem</h2>
<p class="question">Does a pushing policy need to <b>see the tool&rsquo;s shape</b>, <b>remember the push</b>, or both, to work with tools it has never seen?</p>
<ul class="points">
<li><b>Task.</b> A simulated Franka Panda holds a rigid tool and pushes a 3&nbsp;cm disk along a path. Success: every checkpoint reached, never 2.5&nbsp;cm off the path, at rest at the end.</li>
<li><b>Why it is hard.</b> Tools 3.5&ndash;31&nbsp;cm long, with lever arms up to 14&nbsp;cm, change where and how the disk is touched.</li>
</ul>
<div class="task">
<figure><img src="{data["scene"]}" alt="Simulated Franka arm pushing a disk with a tool"><figcaption class="caption">The arm, a tool, the disk.</figcaption></figure>
<figure>{task_drawing()}<figcaption class="caption">Actual size: disk, path and the band it must stay in.</figcaption></figure>
</div>
</section>

<section>
<h2><span>02</span>Method</h2>
{diagram()}
<p class="note">Trained with PPO; in training only, the critic also sees the tool&rsquo;s size and the path ahead, and the allowed error shrinks from 3.5 to 2.5&nbsp;cm. <b>Compared:</b> {dot("var(--shape)")}shape only, {dot("var(--mem)")}memory only, a blind policy and an RMA student that estimates the shape from history.</p>
</section>

<section>
<h2><span>03</span>What the policy relies on</h2>
<div class="pair">
<div class="figure"><h3>(a) Shape encoder <small>v3</small></h3>{charts["ablation"]}</div>
<div class="figure"><h3>(b) Input altered <small>v6, held-out</small></h3><p class="key"><i class="bar"></i>shape + memory <i class="ring"></i>shape only</p>{charts["probes"]}</div>
</div>
<div class="figure"><h3>(c) How much memory it needs <small>v6</small></h3>{charts["memory"]}</div>
<ul class="points">
<li><b>It uses both inputs.</b> Wrong points cost 75 points, clearing the memory 80; 5&nbsp;mm noise or a one-view cloud at most 2.3.</li>
<li><b>The tool&rsquo;s head matters most.</b> Exact surface normals cost 11.7 points on new families.</li>
<li><b>Memory holds no more than the state.</b> From one shared start, the memory-only policy tells tool lengths apart after 1&nbsp;s (R&sup2; 0.71), as the state alone does (0.72, v8).</li>
</ul>
</section>
</div>

<div class="col">
<section>
<h2><span>04</span>Results on unseen tools</h2>
<div class="row3">
<div class="figure"><h3>(a) Shape, memory, both <small>v5</small></h3>{charts["scale"]}</div>
<div class="figure"><h3>(b) What raised success</h3>{charts["progress"]}</div>
<div class="figure"><h3>(c) 40 new tools <small>v12</small></h3><p class="key"><i class="bar"></i>final <i class="diamond"></i>shape* <i class="square"></i>memory*</p>{charts["new_tools"]}</div>
</div>
<table style="margin-top:2mm">
<tr><th>Policy</th><th class="c">Shape</th><th class="c">Memory</th><th class="n">Tools</th><th class="n">48 test &uarr;</th><th class="n">14 long &uarr;</th><th class="n">40 new &uarr;</th></tr>
<tr><td>Blind</td><td class="c">{no}</td><td class="c">{no}</td><td class="n">16</td><td class="n">18.1 / 13.6&dagger;</td><td class="n">&ndash;</td><td class="n">&ndash;</td></tr>
<tr><td>RMA student</td><td class="c">estimated</td><td class="c">{yes}</td><td class="n">16</td><td class="n">44.7 / 32.5&dagger;</td><td class="n">&ndash;</td><td class="n">&ndash;</td></tr>
<tr><td>{dot("var(--ours)")}Both</td><td class="c">{yes}</td><td class="c">{yes}</td><td class="n">16</td><td class="n">59.0 &plusmn; 3.8</td><td class="n">30.8</td><td class="n">&ndash;</td></tr>
<tr><td>{dot("var(--mem)")}Memory only</td><td class="c">{no}</td><td class="c">{yes}</td><td class="n">256</td><td class="n">61.0 &plusmn; 9.1</td><td class="n">37.5</td><td class="n">61.4</td></tr>
<tr><td>{dot("var(--shape)")}Shape only</td><td class="c">{yes}</td><td class="c">{no}</td><td class="n">256</td><td class="n">75.8 &plusmn; 5.8</td><td class="n">56.8</td><td class="n">74.0</td></tr>
<tr><td>{dot("var(--ours)")}Both</td><td class="c">{yes}</td><td class="c">{yes}</td><td class="n">256</td><td class="n">76.0 &plusmn; 4.2</td><td class="n">58.6</td><td class="n">&ndash;</td></tr>
<tr><td>{dot("var(--ours)")}Both, longer tools</td><td class="c">{yes}</td><td class="c">{yes}</td><td class="n">256</td><td class="n">82.1 &plusmn; 3.8</td><td class="n"><u>73.3</u></td><td class="n"><u>78.0</u></td></tr>
<tr><td>{dot("var(--shape)")}Shape only, final recipe&sect;</td><td class="c">{yes}</td><td class="c">{no}</td><td class="n">256</td><td class="n"><u>84.8 &plusmn; 2.4</u></td><td class="n">&ndash;</td><td class="n">&ndash;</td></tr>
<tr class="ours"><td>{dot("var(--ours)")}<b>Final</b>: + critic, tolerance</td><td class="c">{yes}</td><td class="c">{yes}</td><td class="n">256</td><td class="n"><b>89.4 &plusmn; 1.7</b></td><td class="n"><b>81.6</b></td><td class="n"><b>87.1</b></td></tr>
</table>
<p class="caption">Success in %, mean &plusmn; sd over runs (16 tools: 10 runs; 256: 3). <b>Best</b>, <u>second</u>. &dagger;Held-out / unseen-family tools only. &sect;v15. *Trained on another tool bank. Final minus longer tools: +7.3 [+3.8, +11.2].</p>
<h3 style="margin-top:3mm">(d) One 31 cm test tool, four training stages <small>success over 256 pushes</small></h3>
<div class="frames">
{rollout}
</div>
</section>

<section>
<h2><span>05</span>New objects and paths</h2>
<div class="pair">
<div class="figure"><h3>(a) Unseen objects <small>v11</small></h3>{charts["objects"]}</div>
<div class="figure"><h3>(b) Kinds of path <small>v14, v16</small></h3>{charts["paths"]}</div>
</div>
<ul class="points">
<li><b>Bigger, heavier and hexagonal objects transfer</b>; a 2&nbsp;cm disk and low friction do not.</li>
<li><b>Varied training disks help shape only</b> by 5 points to 89.9 %, level with shape + memory (89.0 %, 5 runs); together they add nothing (v15).</li>
</ul>
</section>

<section class="limits">
<h2><span>06</span>Limits</h2><ul class="points">
<li>Simulation only; MuJoCo Warp keeps one contact for cylinder pairs.</li>
<li>Moving the arm&rsquo;s start 9&nbsp;cm costs every policy 10&ndash;26 points.</li>
<li>Memory does not help with an unannounced object; training on varied disks and paths together costs about 20 points.</li>
<li>Rakes 48&ndash;55 %; hammers and hooks: no gain from the final recipe.</li>
<li>The 48 test tools guided our choices; the 40 new are the clean test.</li>
</ul>
</section>
</div>
</main>

<section class="wide close">
<h2><span>07</span>Conclusions</h2>
<article><h3>1. Shape and memory both matter</h3><p>Needed together with 16 tools (59 vs. 41 %); with the final recipe memory still adds 4 points (89.0 vs. 84.8 %).</p></article>
<article><h3>2. The memory is short</h3><p>Half a second with the shape, 1&ndash;2&nbsp;s without. Varied training disks help about as much as memory.</p></article>
<article><h3>3. Next: the real robot</h3><p>A Franka with a depth camera for the tool&rsquo;s points and an estimate of the object&rsquo;s size.</p></article>
</section>

<footer><p><b>References.</b> [1] Qi et al., PointNet, CVPR 2017. [2] Kumar et al., RMA, RSS 2021. [3] Pinto et al., Asymmetric Actor Critic, RSS 2018. [4] Rudin et al., Learning to Walk in Minutes, CoRL 2021. &nbsp;<b>Evaluation.</b> 256 fixed test pushes per tool; 95 % bootstrap intervals; each protocol (v2&ndash;v16) fixed in the repository before its runs.</p></footer>
"""
    return base.document(CSS, body)


CHECK = """() => {
  const mm = px => Math.round(px * 25.4 / 96);
  const box = e => e.getBoundingClientRect();
  const cols = [...document.querySelectorAll('main .col')];
  return {
    'columns end mm': cols.map(c => mm(box(c).bottom)),
    'main to wide gap mm': mm(box(document.querySelector('.wide')).top - Math.max(...cols.map(c => box(c).bottom))),
    'close to footer gap mm': mm(box(document.querySelector('footer')).top - box(document.querySelector('.close')).bottom),
    'space under footer text mm': mm(innerHeight - box(document.querySelector('footer p')).bottom),
    'clipped': [...document.querySelectorAll('h1, h2, h3, .hero strong, td, th, .frames p')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.slice(0, 30)),
    'wider than column': [...document.querySelectorAll('main .col > section > *, .row3 > *, .pair > *')].filter(e => box(e).right > box(e.closest('.col')).right + 1).map(e => e.className || e.tagName),
    'page overflow mm': mm(document.body.scrollHeight - innerHeight),
  };
}"""


def main() -> None:
    from playwright.sync_api import sync_playwright

    html = OUT / "revised-poster.html"
    pdf = OUT / PDF_NAME
    chrome = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/google-chrome"] if os.path.exists(p)), None)
    pixels = [round(side / 25.4 * 96) for side in base.SHEET]
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=chrome)
        tab = browser.new_page(viewport={"width": pixels[0], "height": pixels[1]})
        tab.set_default_timeout(30000)
        frames = rollout_frames(tab)
        html.write_text(page(frames), encoding="utf-8")
        tab.goto(html.as_uri())
        tab.wait_for_timeout(800)
        report = tab.evaluate(CHECK)
        print(report)
        tab.pdf(path=str(pdf), width=f"{base.SHEET[0]}mm", height=f"{base.SHEET[1]}mm", print_background=True, prefer_css_page_size=True)
        browser.close()
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "50", "-png", "-singlefile", str(pdf), str(OUT / "revised-preview")], check=True, capture_output=True)
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout
    facts = dict(line.split(":", 1) for line in info.splitlines() if ":" in line)
    used = sorted({line.split()[0].split("+")[-1] for line in fonts.splitlines()[2:]})
    print({"pages": facts["Pages"].strip(), "page size": facts["Page size"].strip(), "fonts": used})
    assert facts["Pages"].strip() == "1", "the poster no longer fits on one page"
    assert all(f.startswith("SegoeUI") for f in used), f"a character fell back to another font: {used}"
    assert report["page overflow mm"] <= 0 and report["close to footer gap mm"] >= 0 and report["space under footer text mm"] >= 8, report
    assert report["main to wide gap mm"] >= 0 and not report["clipped"] and not report["wider than column"], report


if __name__ == "__main__":
    main()

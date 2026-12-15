"""Revised version of the group's A0 poster (poster/geometry-aware-pushing-poster.pdf).

Same content and structure as the original, edited: a title line that states the finding, shorter
text without code names, charts redrawn at their printed size, one colour per policy,
the limits shortened to one box, the proposal compared with the study, and safer wording on how
the protocols were fixed. The original build (poster/build_poster.py) is not touched.

Writes, next to this file:
    revised-poster.pdf      the print file: one ISO A0 portrait page (841 x 1189 mm)
    revised-poster.html     the page the PDF is printed from
    revised-preview.png     the PDF rendered at 50 dpi
    revised/*.svg           the charts, drawn at the size they are printed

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_poster as base  # noqa: E402

OUT = Path(__file__).resolve().parent
CHARTS = OUT / "revised"
TOOLS = base.REPO / "poster" / "assets" / "tools"

# One colour per policy, used the same way in every chart; grey for anything else.
OURS, OURS_LT, SHAPE, MEM = "#4338ca", "#a5b4fc", "#ea580c", "#0d9488"
GREY, GREY_LT, INK, SUB, GRID = "#64748b", "#cbd5e1", "#0f172a", "#475569", "#e2e8f0"
TICK, NOTE = 19, 19  # pt at print size

for name in ("segoeui", "segoeuib"):
    fm.fontManager.addfont(f"C:/Windows/Fonts/{name}.ttf")
plt.rcParams.update({
    "font.family": "Segoe UI", "svg.fonttype": "path", "axes.edgecolor": GREY_LT, "axes.linewidth": 1.2,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "axes.labelsize": TICK, "axes.labelcolor": SUB, "legend.fontsize": 18, "legend.frameon": False,
    "lines.solid_capstyle": "round",
})  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Charts, each drawn at its printed size in mm so that 19 pt in matplotlib is 19 pt on paper.
# ---------------------------------------------------------------------------------------------
def figure(width, height, left, bottom, right=4, top=4):
    """A figure of width x height mm with one axes inset by the given margins in mm."""
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    ax = fig.add_axes([left / width, bottom / height, 1 - (left + right) / width, 1 - (bottom + top) / height])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=5, width=1.2)
    return fig, ax


def save(fig, name):
    CHARTS.mkdir(exist_ok=True)
    fig.savefig(CHARTS / f"{name}.svg", format="svg", facecolor="white")
    plt.close(fig)
    width, height = (v * 25.4 for v in fig.get_size_inches())
    return f'<img class="chart" src="revised/{name}.svg" style="width:{width:.1f}mm;height:{height:.1f}mm" alt="">'


def chart_ablation():
    """v3: the four PointNet factors, change on the unseen families with 95 % intervals."""
    fig, ax = figure(150, 74, 60, 17)
    names = ["points resampled", "PointNet pooling", "128 vs. 64 points", "exact normals"]
    delta, low, high = [14.4, 9.7, 2.3, -11.7], [8.6, 3.8, -5.9, -18.1], [19.6, 16.0, 10.3, -5.3]
    y = np.arange(4)[::-1]
    ax.grid(axis="x", color=GRID, lw=1)
    ax.axvline(0, color=INK, lw=1.3)
    ax.barh(y, delta, 0.55, color=[OURS, OURS, GREY_LT, GREY], zorder=3)
    ax.errorbar(delta, y, xerr=[np.subtract(delta, low), np.subtract(high, delta)], fmt="none", ecolor=INK, elinewidth=1.4, capsize=4, zorder=4)
    for yy, d, lo, hi in zip(y, delta, low, high):
        ax.text(hi + 1.2 if d > 0 else lo - 1.2, yy, f"{d:+.1f}".replace("-", "\u2212"), va="center", ha="left" if d > 0 else "right", fontsize=NOTE, fontweight="bold", color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(-32, 32)
    ax.set_xticks([-20, 0, 20], ["\u221220", "0", "+20"])
    ax.set_xlabel("change in success (points)")
    return save(fig, "ablation")


def chart_probes():
    """v4 and v6: one input removed or wrong, change in success on the held-out tools."""
    fig, ax = figure(150, 74, 62, 17, right=16)
    names = ["noise or one view", "points on head only", "points on shaft only", "wrong point cloud", "memory cleared"]
    ours, shape = [-1.6, -0.5, -18.3, -75.4, -80.0], [-2.3, -10.6, -37.3, -83.9, None]
    y = np.arange(5)[::-1]
    ax.grid(axis="x", color=GRID, lw=1)
    ax.axvline(0, color=INK, lw=1.3)
    ax.barh(y, ours, 0.55, color=OURS, zorder=3, label="shape + memory")
    ax.scatter([v for v in shape if v is not None], [yy for yy, v in zip(y, shape) if v is not None], s=110, facecolor="white", edgecolor=SHAPE, lw=2.4, zorder=5, label="shape only")
    for yy, v in zip(y, ours):
        ax.text(3, yy, f"\u2212{abs(v):.0f}", va="center", ha="left", fontsize=NOTE, fontweight="bold", color=OURS)
    ax.set_yticks(y, names)
    ax.set_xlim(-95, 0)
    ax.set_xticks([-80, -40, 0], ["\u221280", "\u221240", "0"])
    ax.set_xlabel("change in success (points)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return save(fig, "probes")


def chart_memory():
    """v6 and v7: success when the memory is kept for only the last few seconds."""
    fig, ax = figure(312, 72, 30, 17, right=6)
    window = [0.02, 0.1, 0.2, 0.5, 1.0, 2.0]
    ax.grid(axis="y", color=GRID, lw=1)
    ax.axvspan(0.5, 2.0, color="#eef2ff", zorder=0)
    ax.plot(window, [-80.0, -36.8, -11.4, -2.9, -1.0, -0.6], "-o", color=OURS, lw=3, ms=8, label="shape + memory: 0.5 s is enough")
    ax.plot(window, [-76.0, -55.3, -34.1, -11.5, -4.2, -1.5], "-s", color=MEM, lw=3, ms=8, label="memory only: needs 1\u20132 s")
    ax.set_xlim(-0.03, 2.05)
    ax.set_ylim(-88, 6)
    ax.set_yticks([-80, -40, 0], ["\u221280", "\u221240", "0"])
    ax.set_xlabel("memory kept (seconds)")
    ax.set_ylabel("change (points)")
    ax.legend(loc="lower right", handlelength=1.6)
    return save(fig, "memory")


def chart_scale():
    """v4 and v5: the three ways to know the tool, with 16 and with 256 training tools."""
    fig, ax = figure(132, 112, 22, 21, right=2)
    arms = [("both", [59.0, 76.0], [3.8, 4.2], OURS, 83.0, 61.5), ("shape", [41.3, 75.8], [2.5, 5.8], SHAPE, 70.5, 36.0),
            ("memory", [41.7, 61.0], [11.4, 9.1], MEM, 56.5, 47.0)]  # fmt: skip
    ax.grid(axis="y", color=GRID, lw=1)
    for i, (name, values, sd, colour, right, left) in enumerate(arms):
        x = np.array([0.0, 1.0]) + (i - 1) * 0.03
        ax.errorbar(x, values, sd, color=colour, lw=3.2, marker="o", ms=10, mec="white", mew=1.5, capsize=4, zorder=4 + (name == "both"))
        ax.text(1.1, right, f"{name}\n{values[1]:.1f}", va="center", linespacing=1.0, fontsize=NOTE, fontweight="bold", color=colour)
        ax.text(-0.09, left, f"{values[0]:.1f}", va="center", ha="right", fontsize=NOTE, fontweight="bold", color=colour)
    ax.set_xlim(-0.5, 1.62)
    ax.set_ylim(25, 92)
    ax.set_xticks([0, 1], ["16 tools\n10 runs", "256 tools\n3 runs"])
    ax.set_ylabel("success on 48 test tools (%)")
    return save(fig, "scale")


def chart_progress():
    """v4, v5 and v10: how the training recipe raised success, all 48 tools and the 14 longest."""
    fig, ax = figure(166, 112, 14, 21, right=2)
    stages = ["16", "64", "256", "256\nlonger", "final\nrecipe"]
    all48, sd, reach = [59.0, 78.0, 76.0, 82.1, 89.4], [3.8, 7.7, 4.2, 3.8, 1.7], [30.8, 62.8, 58.6, 73.3, 81.6]
    x, w = np.arange(5), 0.38
    ax.grid(axis="y", color=GRID, lw=1)
    ax.bar(x - w / 2, all48, w, color=[OURS_LT] * 4 + [OURS], zorder=3, label="all 48 test tools")
    ax.errorbar(x - w / 2, all48, sd, fmt="none", ecolor=INK, elinewidth=1.3, capsize=3, zorder=4)
    ax.bar(x + w / 2, reach, w, color=[GREY_LT] * 4 + [GREY], zorder=3, label="14 longest-reach tools")
    for i in range(5):
        ax.text(i - w / 2, all48[i] + sd[i] + 1.5, f"{all48[i]:.0f}", ha="center", fontsize=NOTE, fontweight="bold", color=OURS if i == 4 else INK)
        ax.text(i + w / 2, reach[i] + 1.5, f"{reach[i]:.0f}", ha="center", fontsize=NOTE, color=SUB)
    ax.set_xticks(x, stages)
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.06), handlelength=1.0, labelspacing=0.2)
    return save(fig, "progress")


def chart_new_tools():
    """v12: the 40 new tools and 8 controls, final policy against the single-input policies."""
    fig, ax = figure(150, 112, 14, 21, right=2)
    groups = ["control\n8", "heads\n16", "struct.\n12", "everyday\n12", "all new\n40"]
    final, shape, memory = [92.7, 83.7, 89.3, 89.3, 87.1], [87.7, 74.1, 67.4, 80.5, 74.0], [68.2, 54.7, 67.8, 63.9, 61.4]
    x = np.arange(5)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.bar(x, final, 0.6, color=[GREY_LT] + [OURS_LT] * 3 + [OURS], zorder=3, label="final policy")
    ax.plot(x, shape, "-D", color=SHAPE, lw=2.6, ms=9, mec="white", zorder=5, label="shape only*")
    ax.plot(x, memory, "-s", color=MEM, lw=2.6, ms=9, mec="white", zorder=5, label="memory only*")
    for i, v in enumerate(final):
        ax.text(i, v + 1.2, f"{v:.0f}" if i < 4 else f"{v:.1f}", ha="center", fontsize=NOTE, fontweight="bold", color=OURS if i == 4 else INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(40, 100)
    ax.set_yticks([40, 60, 80, 100])
    return save(fig, "new_tools")


def chart_objects():
    """v11: the final policy with objects it never trained with, change from 89.4 %."""
    fig, ax = figure(150, 106, 46, 17, right=14)
    names = ["300 g", "4 cm disk", "hexagon", "square", "50 g", "rectangle 2:1", "friction 1.5", "friction 0.4", "2 cm disk"]
    delta = [4.0, 1.7, -1.7, -3.9, -4.2, -5.4, -6.5, -10.7, -26.1]
    y = np.arange(9)[::-1]
    ax.grid(axis="x", color=GRID, lw=1)
    ax.axvline(0, color=INK, lw=1.3)
    ax.barh(y, delta, 0.6, color=[OURS if d > -10 else GREY for d in delta], zorder=3)
    for yy, d in zip(y, delta):
        ax.text(d + (0.8 if d > 0 else -0.8), yy, f"{d:+.1f}".replace("-", "\u2212"), va="center", ha="left" if d > 0 else "right", fontsize=NOTE, fontweight="bold", color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(-41, 11)
    ax.set_xticks([-20, -10, 0], ["\u221220", "\u221210", "0"])
    ax.set_xlabel("change in success (points)")
    return save(fig, "objects")


def chart_paths():
    """v14 and v16: kinds of path, the final policy (one path family) against varied-path training."""
    fig, ax = figure(300, 106, 22, 21, right=2)
    kinds = ["protocol\npaths", "long\nstraight", "long\ncurve", "S-curve\n(unseen)", "sharp\ncurve", "turned\n45\u00b0", "turned\n90\u00b0"]
    one, varied = [89.4, 84.1, 78.4, 85.0, 79.9, 55.6, 0.1], [86.0, 79.6, 80.3, 84.4, 88.1, 92.3, 66.5]
    x, w = np.arange(7), 0.38
    ax.grid(axis="y", color=GRID, lw=1)
    ax.bar(x - w / 2, one, w, color=GREY_LT, zorder=3, label="trained on one path family (final policy)")
    ax.bar(x + w / 2, varied, w, color=OURS, zorder=3, label="trained on varied paths")
    for i in range(7):
        ax.text(i - w / 2, one[i] + 1.5, f"{one[i]:.0f}", ha="center", fontsize=NOTE, color=SUB)
        ax.text(i + w / 2, varied[i] + 1.5, f"{varied[i]:.0f}", ha="center", fontsize=NOTE, fontweight="bold", color=OURS)
    ax.set_xticks(x, kinds)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("success (%)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.06), handlelength=1.0)
    return save(fig, "paths")


# ---------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------
CSS = """
@page { size: 841mm 1189mm; margin: 0; }
:root { --ink:#0f172a; --sub:#475569; --rule:#cbd5e1; --ours:#4338ca; --ours-lt:#eef2ff; --shape:#ea580c; --mem:#0d9488;
  --navy:#111a33; --amber:#b45309; }
* { box-sizing:border-box; margin:0; padding:0; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
body { width:841mm; height:1189mm; overflow:hidden; display:flex; flex-direction:column; background:#fff; color:var(--ink);
  font-family:"Segoe UI", sans-serif; font-size:27pt; line-height:1.3; }
b { font-weight:700; }

header { background:var(--navy); color:#fff; padding:11mm 25mm 9mm; display:flex; gap:16mm; align-items:center;
  border-bottom:2.2mm solid var(--ours); }
header .text { flex:1; }
.badge { font-size:20pt; font-weight:700; letter-spacing:.06em; color:#a5b4fc; }
h1 { font-size:78pt; line-height:1.05; letter-spacing:-.01em; margin-top:2mm; }
.finding { font-size:33pt; line-height:1.22; margin-top:3mm; max-width:640mm; }
.finding b { color:#c7d2fe; white-space:nowrap; }
.people { font-size:22pt; margin-top:4mm; color:#cbd5e1; }
.people b { color:#fff; }
.code { flex:none; display:flex; gap:6mm; align-items:center; background:#fff; color:var(--ink); padding:5mm; border-radius:2mm; }
.code .qr { width:40mm; height:40mm; fill:var(--ink); }
.code p { font-size:19pt; line-height:1.3; width:84mm; }
.code p b { display:block; font-size:20pt; }
.code p b span { white-space:nowrap; }

.hero { display:grid; grid-template-columns:repeat(4, 1fr); margin:8mm 25mm 0; border-bottom:.6mm solid var(--rule); }
.hero div { padding:0 7mm 6mm; border-left:.6mm solid var(--rule); }
.hero div:first-child { padding-left:0; border-left:0; }
.hero strong { display:block; font-size:70pt; line-height:1.05; font-weight:700; color:var(--ours); white-space:nowrap; }
.hero p { font-size:24pt; line-height:1.25; }

main { display:grid; grid-template-columns:312mm 1fr; gap:0 16mm; margin:6mm 25mm 0; }
.col > section + section { margin-top:10mm; }
h2 { font-size:36pt; line-height:1.1; display:flex; align-items:baseline; gap:4mm; padding-bottom:2mm; border-bottom:.8mm solid var(--ink); margin-bottom:4mm; }
h2 span { font-size:26pt; color:var(--ours); }
h3 { font-size:24pt; line-height:1.2; font-weight:700; margin-bottom:1mm; }
h3 small { font-weight:400; color:var(--sub); font-size:19pt; }
ul.points { list-style:none; }
ul.points li { padding-left:7mm; text-indent:-7mm; margin-top:2mm; }
ul.points li::before { content:"\\25AA\\00a0\\00a0"; color:var(--ours); }
.question { font-size:28pt; line-height:1.25; padding:3mm 0 3mm 6mm; border-left:1.6mm solid var(--ours); margin-bottom:3mm; }
.task { display:grid; grid-template-columns:118mm 1fr; gap:6mm; align-items:end; margin:4mm 0 2mm; }
.task img { width:118mm; height:79mm; object-fit:cover; display:block; }
.caption { font-size:20pt; line-height:1.25; color:var(--sub); margin-top:1.5mm; }
.drawing .reach { fill:none; stroke:#dcfce7; stroke-width:50; stroke-linecap:round; stroke-linejoin:round; }
.drawing .reach { stroke:#e0e7ff; }
.drawing .route { fill:none; stroke:var(--ours); stroke-width:1.4; stroke-dasharray:5 3.5; }
.drawing .disk { fill:var(--shape); }
.drawing .goal { fill:none; stroke:var(--shape); stroke-width:1.2; }
.note { font-size:22pt; line-height:1.28; color:var(--sub); margin-top:3mm; }

table { border-collapse:collapse; width:100%; font-size:22pt; line-height:1.2; }
th { text-align:left; font-weight:700; border-bottom:.6mm solid var(--ink); padding:1mm 2mm 1.5mm; vertical-align:bottom; }
td { padding:1.2mm 2mm; border-bottom:.3mm solid var(--rule); vertical-align:top; }
td.n, th.n { text-align:right; white-space:nowrap; }
tr.ours td { background:var(--ours-lt); font-weight:700; color:var(--ours); }
.dot { display:inline-block; width:4.5mm; height:4.5mm; border-radius:50%; margin-right:2mm; vertical-align:0; }
.sets { display:grid; grid-template-columns:repeat(4, 1fr); gap:3mm; margin-top:4mm; }
.sets div { border-top:1.2mm solid var(--rule); padding-top:1.5mm; font-size:21pt; line-height:1.25; }
.sets b { display:block; font-size:23pt; }
.sets .test { border-color:var(--ours); }

.pair { display:flex; justify-content:space-between; gap:4mm; }
.figure + .figure { margin-top:3mm; }
.figure h3 { margin-top:1mm; }
.chart { display:block; }
.key { font-size:18pt; line-height:1.2; color:var(--sub); }
.key i { font-style:normal; margin:0 1mm 0 2mm; }
.key i:first-child { margin-left:0; }
.key .diamond { display:inline-block; width:3.6mm; height:3.6mm; background:var(--shape); transform:rotate(45deg); margin-left:3mm; }
.key .square { display:inline-block; width:4mm; height:4mm; background:var(--mem); margin-left:3mm; }
.key .ring { display:inline-block; width:4mm; height:4mm; border:.7mm solid var(--shape); border-radius:50%; margin-left:3mm; }
.key .bar { display:inline-block; width:5mm; height:4.5mm; background:var(--ours); vertical-align:-.3mm; }
.row3 { display:flex; justify-content:space-between; gap:4mm; }
.strip { display:grid; grid-template-columns:repeat(12, 1fr); gap:1.5mm; margin-top:4mm; text-align:center; }
.strip img { width:100%; display:block; }
.strip p { font-size:17.5pt; line-height:1.15; }
.strip p b { display:block; font-size:19pt; }
.strip .weak b { color:var(--amber); }

.wide { margin:10mm 25mm 0; }
.scope { display:grid; grid-template-columns:repeat(3, 1fr); gap:5mm 8mm; }
.scope div { border-top:1.2mm solid var(--ours); padding-top:2mm; }
.scope strong { display:block; font-size:60pt; line-height:1; color:var(--ours); }
.scope p { font-size:23pt; line-height:1.22; margin-top:1mm; }
.scope small { display:block; font-size:21pt; line-height:1.22; color:var(--sub); margin-top:2mm; }
.close { display:grid; grid-template-columns:1fr 1fr 1fr; gap:0 12mm; }
.close h2 { grid-column:1 / -1; }
.close article p { font-size:27pt; line-height:1.28; }
.close h3 { font-size:29pt; }
.limits h2 span { color:var(--amber); }
.limits ul.points li::before { color:var(--amber); }
.limits ul.points { font-size:25pt; }
footer { margin:auto 25mm 0; padding:4mm 0 22mm; border-top:.6mm solid var(--rule); font-size:17pt; line-height:1.3; color:var(--sub); }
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


def strip(data: dict) -> str:
    """Twelve of the tools as rendered in MuJoCo: what each is, and the final policy's success where measured per tool."""
    rate = data["success"]
    cells = [("104", "scoop", "training"), ("206", "lever", "held-out"), ("300", "hammer", "new family"),
             ("301", "hook", "new family"), ("600", "fork", "new family")]  # fmt: skip
    for seed in ("7101", "7403", "7500", "7700", "7801", "7811", "7202"):
        cells.append((seed, data["names"][seed].replace("_", " "), f"{rate[seed]:.0f} %"))
    html = []
    for seed, name, what in cells:
        weak = seed in data["success"] and rate[seed] < 80
        html.append(f'<div class="{"weak" if weak else ""}"><img src="{(TOOLS / f"tool_{seed}.png").as_uri()}" alt="{name}"><p><b>{what}</b>{name} {seed}</p></div>')
    return "\n".join(html)


def page() -> str:
    data = base.study()
    assert {"7101", "7202", "7403", "7500", "7700", "7801", "7811"} <= set(data["success"])
    assert round(data["success"]["7202"]) == 55 and round(data["success"]["7203"]) == 48
    good_new = sum(data["success"][seed] >= 80 for seed in data["new"])
    assert good_new == 33 and round(data["mean_new"], 1) == 87.1, (good_new, data["mean_new"])
    charts = {name: fn() for name, fn in [("ablation", chart_ablation), ("probes", chart_probes), ("memory", chart_memory),
              ("scale", chart_scale), ("progress", chart_progress), ("new_tools", chart_new_tools),
              ("objects", chart_objects), ("paths", chart_paths)]}  # fmt: skip
    dot = lambda colour: f'<i class="dot" style="background:{colour}"></i>'  # noqa: E731

    body = f"""
<header>
<div class="text">
<p class="badge">FINAL PROJECT &nbsp;&middot;&nbsp; GROUP 13 &nbsp;&middot;&nbsp; ROBOT PERCEPTION AND LEARNING</p>
<h1>Geometry-Aware Robotic Pushing Across Unseen End-Effectors</h1>
<p class="finding">Knowing the tool&rsquo;s shape and remembering the last second of contact lets one policy push with tools it never trained on: <b>89 %</b> success on 48 test tools, <b>87 %</b> on 40 new designs.</p>
<p class="people"><b>{data["authors"]}</b><br>National Taiwan University &nbsp;|&nbsp; Instructor: Prof. Tsung-Wei Ke &nbsp;|&nbsp; Poster session: 28 December 2026</p>
</div>
<div class="code">{base.qr_svg("https://" + data["repository"])}<p><b>{data["repository"].replace("/geometry", "/<br><span>geometry")}</span></b>Code, all 15 protocols, every number with its interval, and an interactive lecture.</p></div>
</header>

<section class="hero">
<div><strong>59.0 &rarr; 89.4 %</strong><p>success on 48 test tools never used in training, from the first policy to the final one</p></div>
<div><strong>87.1 %</strong><p>on 40 new tools the generator cannot make, 12 of them everyday objects; {good_new} of 40 at 80 % or more</p></div>
<div><strong>0.1 &rarr; 66.5 %</strong><p>on paths turned 90&deg; after practising varied paths (turned 45&deg;: 55.6 &rarr; 92.3 %)</p></div>
<div><strong>15 protocols</strong><p>of experiments, where the proposal planned three: 96 test tools, 9 object variants, 8 kinds of path</p></div>
</section>

<main>
<div class="col">
<section>
<h2><span>01</span>Problem and task</h2>
<p class="question">Does a pushing policy need to <b>see the tool&rsquo;s shape</b>, <b>remember how the push is going</b>, or both, to work with tools it has never seen?</p>
<ul class="points">
<li><b>Task.</b> A simulated 7-DoF Franka Panda (MuJoCo Warp, mjlab) holds a rigid tool and pushes a 3 cm, 100 g disk along a straight or curved path. A push succeeds if the disk stays within 2.5 cm of the path to its end.</li>
<li><b>Why tools make it hard.</b> A tool changes the lever arm (3.5&ndash;31 cm), the number of contact points and the shape of the contact, so the same arm motion moves the disk differently.</li>
<li><b>Inputs and actions.</b> Arm state, disk position and velocity, the next 4 path points; no force sensor. The policy sets the hand pose at 50 Hz.</li>
</ul>
<div class="task">
<figure><img src="{data["scene"]}" alt="Simulated Franka arm pushing a disk with a tool"><figcaption class="caption">The simulated arm, a tool, the disk.</figcaption></figure>
<figure>{task_drawing()}<figcaption class="caption">Actual size: the disk, a curved path and the band it must stay within.</figcaption></figure>
</div>
<p class="note">Starting half of the training pushes 3 mm from contact stopped training runs from stalling (0 of 10) and raised curved-path success from 85.0 to 95.7 %.</p>
</section>

<section>
<h2><span>02</span>Method</h2>
<table>
<tr><th>Policy</th><th>Sees, besides arm, disk and path</th><th>Trained by</th></tr>
<tr><td>Blind</td><td>nothing</td><td>PPO</td></tr>
<tr><td>RMA student</td><td>history of states</td><td>copying a shape-aware teacher</td></tr>
<tr><td>{dot("var(--mem)")}Memory only</td><td>history (LSTM, 256 units)</td><td>PPO, end to end</td></tr>
<tr><td>{dot("var(--shape)")}Shape only</td><td>64 surface points (PointNet)</td><td>PPO</td></tr>
<tr class="ours"><td>{dot("var(--ours)")}Shape + memory</td><td>64 points and history</td><td>PPO, privileged critic, tightening tolerance</td></tr>
</table>
<div class="sets">
<div><b>Training</b>16, 64, 256 or 1,024 generated tools, 12 families</div>
<div class="test"><b>16 test tools</b>8 held-out, 8 hammers and hooks</div>
<div class="test"><b>32 test tools</b>16 held-out, 8 hammers and hooks, 8 forks</div>
<div class="test"><b>40 new + 8 controls</b>new heads, new structures, everyday objects</div>
</div>
<p class="note">Each protocol&rsquo;s tools, measures and analysis were fixed in the repository before its runs.</p>
</section>

<section>
<h2><span>03</span>What the policy relies on</h2>
<div class="pair">
<div class="figure"><h3>(a) Shape encoder design <small>v3</small></h3>{charts["ablation"]}</div>
<div class="figure"><h3>(b) One input removed or wrong <small>v4, v6</small></h3><p class="key"><i class="bar"></i>shape + memory <i class="ring"></i>shape only</p>{charts["probes"]}</div>
</div>
<div class="figure"><h3>(c) How much memory it needs <small>memory cleared periodically, v6 and v7</small></h3>{charts["memory"]}</div>
<ul class="points">
<li><b>Resampling the points and pooling help; exact surface normals hurt</b>: they let the network recognise training tools instead of reading their shape.</li>
<li><b>It uses both inputs.</b> A wrong point cloud costs 75 points and clearing the memory 80, while 5 mm noise, a 5 mm / 5&deg; mount error or a one-sided cloud cost at most 2.3.</li>
<li><b>The memory is short and about contact.</b> About 1 s of contact reveals the tool&rsquo;s length (R&sup2; = 0.71); the memory never predicts it better than the current state does.</li>
</ul>
</section>
</div>

<div class="col">
<section>
<h2><span>04</span>Results on tools it never trained with</h2>
<div class="row3">
<div class="figure"><h3>(a) Shape, memory or both <small>v4, v5</small></h3>{charts["scale"]}</div>
<div class="figure"><h3>(b) What raised success <small>by training tools</small></h3>{charts["progress"]}</div>
<div class="figure"><h3>(c) 40 new tools, tested once <small>v12</small></h3><p class="key"><i class="bar"></i>final policy <i class="diamond"></i>shape only* <i class="square"></i>memory only*</p>{charts["new_tools"]}</div>
</div>
<p class="caption">*Shape only and memory only were trained on the first 256-tool bank, the final policy on the bank with longer tools; their gap is not a clean test of memory.</p>
<table style="margin-top:4mm">
<tr><th>Policy (training tools, runs)</th><th class="n">16 training</th><th class="n">48 test</th><th class="n">14 long reach</th><th class="n">40 new</th></tr>
<tr><td>Blind (16 tools, 10 runs)</td><td class="n">51.1 &plusmn; 15.6</td><td class="n">18.1 / 13.6&dagger;</td><td class="n">4.7</td><td class="n">&ndash;</td></tr>
<tr><td>RMA student (16, 10)</td><td class="n">67.1 &plusmn; 6.8</td><td class="n">44.7 / 32.5&dagger;</td><td class="n">&ndash;</td><td class="n">&ndash;</td></tr>
<tr><td>{dot("var(--ours)")}Shape + memory (16, 10)</td><td class="n">88.1 &plusmn; 2.6</td><td class="n">59.0 &plusmn; 3.8</td><td class="n">30.8</td><td class="n">&ndash;</td></tr>
<tr><td>{dot("var(--mem)")}Memory only (256, 3)</td><td class="n">64.1</td><td class="n">61.0 &plusmn; 9.1</td><td class="n">37.5</td><td class="n">61.4</td></tr>
<tr><td>{dot("var(--shape)")}Shape only (256, 3)</td><td class="n">89.1</td><td class="n">75.8 &plusmn; 5.8</td><td class="n">56.8</td><td class="n">74.0</td></tr>
<tr><td>{dot("var(--ours)")}Shape + memory, longer tools (256, 3)</td><td class="n">81.9</td><td class="n">82.1 &plusmn; 3.8</td><td class="n">73.3</td><td class="n">78.0</td></tr>
<tr class="ours"><td>{dot("var(--ours)")}Final: + critic and tolerance (256, 3)</td><td class="n">92.3</td><td class="n">89.4 &plusmn; 1.7</td><td class="n">81.6</td><td class="n">87.1</td></tr>
</table>
<p class="caption">Success in %, mean &plusmn; sd over training runs, 256 pushes per tool. &dagger;On the 8 held-out and the 8 hammers and hooks only.</p>
<div class="strip">
{strip(data)}
</div>
</section>

<section>
<h2><span>05</span>New objects and new paths</h2>
<div class="pair">
<div class="figure"><h3>(a) Unseen objects <small>final policy, v11</small></h3>{charts["objects"]}</div>
<div class="figure"><h3>(b) Kinds of path <small>48 test tools, v14 and v16</small></h3>{charts["paths"]}</div>
</div>
<ul class="points">
<li><b>Larger, heavier and hexagonal objects transfer</b> (90.8, 93.4, 87.7 %) without retraining; a 2 cm disk and low friction do not.</li>
<li><b>Memory and object variety do the same job.</b> Training on disks of varied size, mass and friction lifts shape only by 5 points to 89.9 %, level with shape + memory (89.0 %); together they add nothing (v15, 5 runs).</li>
<li><b>Practising varied paths opens new directions</b> (90&deg;: 0.1 &rarr; 66.5 %) at a cost of 3.4 points on the usual paths. S-curves it never practised stay at 85 %.</li>
</ul>
</section>

<section>
<h2><span>06</span>From a course proposal to a 15-step study</h2>
<div class="scope">
<div><strong>96</strong><p>test tools never used in training, 12 of them everyday objects</p><small>Proposed: held-out tools and two new families</small></div>
<div><strong>3</strong><p>ways to know the tool compared (shape, memory, both), plus a distilled student</p><small>Proposed: one shape-conditioned policy</small></div>
<div><strong>1,024</strong><p>generated training tools in the largest bank; also 16, 64 and 256</p><small>Proposed: random tools</small></div>
<div><strong>9</strong><p>object variants: size, mass, friction, square, rectangle, hexagon</p><small>Proposed: cube, cylinder, cross</small></div>
<div><strong>8</strong><p>kinds of path, up to 22 cm long and turned up to 90&deg;</p><small>Proposed: a target path</small></div>
<div><strong>15</strong><p>protocols (v2&ndash;v16), each fixed before its runs</p><small>Proposed: three experiments</small></div>
</div>
</section>

<section class="limits">
<h2><span>07</span>Limits</h2><ul class="points">
<li>Simulation only. MuJoCo Warp keeps one contact per pair: 12 % of 312 scripted pushes end over 1 cm from native MuJoCo.</li>
<li>A 2 cm disk: 63.3 %. Two rakes: 55 % and 48 %; why was not analysed.</li>
<li>Mostly 3 training runs. The 48 test tools were reused across protocols; the 40 new tools are the clean check.</li>
</ul>
</section>
</div>
</main>



<section class="wide close">
<h2><span>08</span>Conclusions</h2>
<article><h3>1. Shape and memory both matter; scale shifts the balance</h3><p>With few training tools, the policy needs both. With 64 or more, shape alone nearly matches them on ordinary tools, and the final recipe reaches 89.4 %.</p></article>
<article><h3>2. The memory reads the contact</h3><p>Half a second to two seconds is enough. It works out the tool&rsquo;s length within about 1 s of contact and does the same job as training on varied objects.</p></article>
<article><h3>3. Next: the real robot</h3><p>A Franka with a depth camera for the tool&rsquo;s points, an estimate of the object&rsquo;s size, and longer training for the combined variations.</p></article>

</section>

<footer><p><b>References.</b> [1] Qi et al., PointNet, CVPR 2017. [2] Kumar et al., RMA: Rapid Motor Adaptation, RSS 2021. [3] Pinto et al., Asymmetric Actor Critic for Robot Learning, RSS 2018. [4] Rudin et al., Learning to Walk in Minutes Using Massively Parallel Deep RL, CoRL 2021. [5] Ze et al., 3D Diffusion Policy, RSS 2024. &nbsp;<b>Evaluation.</b> 16,384 simulated worlds; 256 fixed test pushes per tool; 95 % bootstrap intervals; protocol versions in protocol.py.</p></footer>
"""
    return base.document(CSS, body)


CHECK = """() => {
  const mm = px => Math.round(px * 25.4 / 96);
  const box = e => e.getBoundingClientRect();
  const last = [...document.querySelectorAll('main .col')].map(c => mm(box(c).bottom));
  return {
    'columns end mm': last,
    'main to wide gap mm': mm(box(document.querySelector('.wide')).top - Math.max(...[...document.querySelectorAll('main .col')].map(c => box(c).bottom))),
    'close to footer gap mm': mm(box(document.querySelector('footer')).top - box(document.querySelector('.close')).bottom),
    'space under footer text mm': mm(innerHeight - box(document.querySelector('footer p')).bottom),
    'clipped': [...document.querySelectorAll('h1, h2, h3, .hero strong, .scope strong, td, th, .strip p')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.slice(0, 30)),
    'wider than column': [...document.querySelectorAll('main .col > section > *, .row3 > *, .pair > *')].filter(e => box(e).right > box(e.closest('.col')).right + 1).map(e => e.className || e.tagName),
    'page overflow mm': mm(document.body.scrollHeight - innerHeight),
  };
}"""


def main() -> None:
    from playwright.sync_api import sync_playwright

    html = OUT / "revised-poster.html"
    pdf = OUT / "revised-poster.pdf"
    html.write_text(page(), encoding="utf-8")
    chrome = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/google-chrome"] if os.path.exists(p)), None)
    pixels = [round(side / 25.4 * 96) for side in base.SHEET]
    with sync_playwright() as play:
        browser = play.chromium.launch(executable_path=chrome)
        tab = browser.new_page(viewport={"width": pixels[0], "height": pixels[1]})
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
    assert report["page overflow mm"] <= 0 and report["close to footer gap mm"] >= 0 and report["space under footer text mm"] >= 20, report
    assert report["main to wide gap mm"] >= 0 and not report["clipped"] and not report["wider than column"], report


if __name__ == "__main__":
    main()

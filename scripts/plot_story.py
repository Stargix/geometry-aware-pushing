"""Figures that tell the project's story: problem, steps, successes and limits.

Writes into ``--out`` (default docs/figures/story):

- ``1_progress.png``: success on the same 48 test tools after each improvement;
- ``2_memory_vs_shape.png``: how the ranking of the three policies changes from 16
  to 256 training tools;
- ``3_what_it_uses.png``: success when the shape or the memory is taken away;
- ``4_failures.png``: how the remaining episodes fail, before and after protocol v10;
- ``5_other_objects.png``: protocol v11, other objects than the training disk;
- ``0_new_tools_gallery.png`` (``--gallery``): MuJoCo renders of protocol v12's 48 tools;
- ``6_new_tools.png``: protocol v12, if ``--novel`` gives analyze_novel_tools.py's JSON.

Figures 1-5 use the published numbers of the README's "Study results" sections (the
section is named at each table below), so they need no evaluation files. Error bars
are the standard deviation over training seeds.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# One colour per policy in every figure.
COLOURS = {
    "both": "#257de0",  # memory + shape (memory_pointnet)
    "shape": "#f47230",  # pointnet64_xyz
    "memory": "#00b894",
    "best": "#6a4ce2",  # memory + shape, stretched bank, critic + curriculum
}

# Protocol v5 (first three) and v10: all 48 test tools, mean and sd over seeds.
PROGRESS = (
    ("16 training\ntools", 59.0, 3.8, 10),
    ("256 training\ntools", 76.0, 4.2, 3),
    ("256 tools incl.\nlonger ones", 82.1, 3.8, 3),
    ("+ better critic,\ntolerance curriculum", 89.4, 1.7, 3),
)
# Protocol v5: all 48 test tools, (mean, sd) with 16 and with 256 training tools.
RANKING = {
    "memory + shape": ("both", (59.0, 3.8), (76.0, 4.2)),
    "shape only": ("shape", (41.3, 2.5), (75.8, 5.8)),
    "memory only": ("memory", (41.7, 11.4), (61.0, 9.1)),
}
# Protocol v4: memory_pointnet trained on 16 tools, held-out tools 200-207.
USES = (
    ("Normal", 72.3),
    ("Shape seen from one side only", 70.7),
    ("Shape with 5 mm noise", 71.6),
    ("Memory cleared every step", 15.2),
    ("Wrong tool's shape shown", 9.5),
)
# Protocol v10, "Where the episodes fail": shares of all episodes, 48 test tools.
FAILURES = {
    "Near-miss (max. 3 cm off)": (6.5, 3.9),
    "Other, up to 3.5 cm off": (4.4, 2.4),
    "More than 3.5 cm off": (2.9, 1.9),
    "Stopped short": (2.8, 1.8),
    "No stable finish": (1.3, 0.6),
}
# Protocol v11: change in success (points) against the training disk.
OBJECT_ARMS = ("Memory + shape", "Shape only", "Memory only", "Best policy (v10)")
OBJECTS = (
    ("Smaller disk (2 cm)", (-21.0, -20.5, -20.8, -26.1)),
    ("Larger disk (4 cm)", (-0.1, 1.4, 2.3, 1.7)),
    ("Lighter (50 g)", (-3.7, -3.1, -3.1, -4.2)),
    ("Heavier (300 g)", (4.3, 2.0, 3.3, 4.0)),
    ("Slippery (friction 0.4)", (-12.2, -12.2, -12.9, -10.7)),
    ("Grippy (friction 1.5)", (-3.8, -1.5, -5.8, -6.5)),
    ("Square", (-4.4, -2.1, -3.5, -3.9)),
    ("Rectangle 2:1", (-8.4, -3.9, -8.7, -5.4)),
    ("Hexagon", (-1.4, -0.6, -2.3, -1.7)),
)


def canvas(width, height, title, subtitle):
    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    top = 1 - 0.12 / height
    fig.text(0.02, top, title, ha="left", va="top", fontsize=14, weight="bold", color=INK)
    fig.text(0.02, top - 0.32 / height, subtitle, ha="left", va="top", fontsize=9.5, color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
    ax.set_axisbelow(True)
    return fig, ax


def finish(fig, path, height, top=0.70):
    fig.tight_layout(rect=(0, 0, 1, 1 - top / height))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}")


def success_axis(ax):
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25), [f"{v} %" for v in range(0, 101, 25)])
    ax.grid(axis="y", color=GRID, linewidth=0.8)


def progress(out):
    fig, ax = canvas(8, 4.6, "Each step made the policy better on tools it had never seen",
                     "Success on the same 48 unseen tools, policy with memory and shape input")  # fmt: skip
    x = np.arange(len(PROGRESS))
    means = [p[1] for p in PROGRESS]
    ax.bar(x, means, 0.5, color=[COLOURS["both"]] * 3 + [COLOURS["best"]])
    ax.errorbar(
        x, means, [p[2] for p in PROGRESS], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3
    )
    for i, (_, mean, sd, _) in enumerate(PROGRESS):
        ax.text(
            i, mean + sd + 2, f"{mean:.0f} %", ha="center", fontsize=12, weight="bold", color=INK
        )
    ax.set_xticks(x, [f"{p[0]}\n({p[3]} seeds)" for p in PROGRESS], color=INK)
    success_axis(ax)
    finish(fig, out / "1_progress.png", 4.6)


def ranking(out):
    fig, ax = canvas(8, 4.6, "With more training tools, the shape alone is enough",
                     "Success on the same 48 unseen tools; error bars: sd over seeds "
                     "(10 seeds with 16 tools, 3 with 256)")  # fmt: skip
    for i, (label, (key, few, many)) in enumerate(RANKING.items()):
        x = np.array([0.0, 1.0]) + (i - 1) * 0.025
        ax.errorbar(x, [few[0], many[0]], [few[1], many[1]], color=COLOURS[key], linewidth=2,
                    marker="o", markersize=8, markeredgecolor="white", capsize=3, elinewidth=1,
                    label=label)  # fmt: skip
    # The two upper lines end at the same value, so their labels are set apart.
    for label, y in (
        ("memory + shape: 76 %", 80),
        ("shape only: 76 %", 72),
        ("memory only: 61 %", 60),
    ):
        ax.text(1.06, y, label, va="center", fontsize=10, color=INK)
    ax.text(-0.06, 59, "59 %", va="center", ha="right", fontsize=10, color=INK)
    ax.text(-0.06, 41.5, "41-42 %", va="center", ha="right", fontsize=10, color=INK)
    ax.set_xlim(-0.2, 1.42)
    ax.set_xticks([0, 1], ["16 training tools", "256 training tools"], color=INK)
    success_axis(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK)
    finish(fig, out / "2_memory_vs_shape.png", 4.6)


def uses(out):
    fig, ax = canvas(8, 3.6, "The policy needs both the shape and its memory",
                     "Success on 8 unseen tools when one input is disturbed "
                     "(policy trained on 16 tools, 10 seeds)")  # fmt: skip
    y = np.arange(len(USES))[::-1]
    ax.barh(y, [v for _, v in USES], 0.55, color=COLOURS["both"])
    for yy, (_, value) in zip(y, USES):
        ax.text(value + 1.2, yy, f"{value:.0f} %", va="center", fontsize=10.5, color=INK)
    ax.set_yticks(y, [name for name, _ in USES], color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    finish(fig, out / "3_what_it_uses.png", 3.6)


def failures(out):
    fig, ax = canvas(8, 4.0, "Better training reduced every kind of failure",
                     "Share of all episodes on the 48 unseen tools")  # fmt: skip
    y = np.arange(len(FAILURES))[::-1]
    for offset, column, colour, name in (
        (0.19, 0, COLOURS["both"], "Before (82 % success)"),
        (-0.19, 1, COLOURS["best"], "With critic and curriculum (89 % success)"),
    ):
        values = [v[column] for v in FAILURES.values()]
        ax.barh(y + offset, values, 0.34, color=colour, label=name)
        for yy, value in zip(y + offset, values):
            ax.text(value + 0.08, yy, f"{value:.1f} %", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, list(FAILURES), color=INK)
    ax.set_xlim(0, 7.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK)
    finish(fig, out / "4_failures.png", 4.0)


def heatmap(ax, values, rows, columns, limit, text):
    cmap = LinearSegmentedColormap.from_list("change", ["#c9302f", "#f3f3f3", "#257de0"])
    values = np.asarray(values, dtype=float)
    ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        light = abs(value) > 0.6 * limit
        ax.text(j, i, text(value), ha="center", va="center", fontsize=10,
                color="white" if light else INK)  # fmt: skip
    ax.set_xticks(range(len(columns)), columns, color=INK)
    ax.set_yticks(range(len(rows)), rows, color=INK)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.set_axisbelow(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def objects(out):
    fig, ax = canvas(8, 5.0, "Small and slippery objects are the weak spot",
                     "Change in success (points) when pushing another object than the training "
                     "disk; the policy is not told")  # fmt: skip
    heatmap(ax, [v for _, v in OBJECTS], [n for n, _ in OBJECTS], OBJECT_ARMS, 26,
            lambda v: f"{v:+.0f}".replace("-", "−") if round(v) else "0")  # fmt: skip
    finish(fig, out / "5_other_objects.png", 5.0)


def new_tools(out, report):
    """Success per tool group and arm (analyze_novel_tools.py)."""
    arms = {"v10 best": ("best", "Best policy (v10)"), "stretched": ("both", "Memory + shape (before v10)"),
            "pointnet64_xyz": ("shape", "Shape only"), "memory": ("memory", "Memory only")}  # fmt: skip
    groups = list(report["groups"])
    present = [a for a in arms if a in report["success"]]
    fig, ax = canvas(9, 4.8, "How far the policies get on very different tools",
                     "Success per group of new tools, none used in training; error bars: sd over 3 seeds")  # fmt: skip
    width = 0.8 / len(present)
    for i, arm in enumerate(present):
        key, label = arms[arm]
        entries = [report["success"][arm][g] for g in groups]
        x = np.arange(len(groups)) + (i - (len(present) - 1) / 2) * width
        means = [100 * e["mean"] for e in entries]
        ax.bar(x, means, width * 0.9, color=COLOURS[key], label=label)
        sds = [100 * e["std"] for e in entries]
        ax.errorbar(x, means, sds, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        for xx, mean, sd in zip(x, means, sds):
            ax.text(xx, mean + sd + 1.5, f"{mean:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(groups)),
                  [f"{g}\n({len(report['groups'][g])} tools)" for g in groups], color=INK)  # fmt: skip
    success_axis(ax)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False, fontsize=9,
              labelcolor=INK)  # fmt: skip
    finish(fig, out / "6_new_tools.png", 4.8)


def gallery(out, columns=8):
    """Every protocol v12 tool as simulated, grouped (needs a working MuJoCo renderer)."""
    import tempfile

    from PIL import Image

    from effector_geometry.preview import render
    from effector_geometry.protocol import NOVEL_GROUPS, protocol_tool

    rows = [(g, tools[i : i + columns]) for g, tools in NOVEL_GROUPS.items()
            for i in range(0, len(tools), columns)]  # fmt: skip
    fig, axes = plt.subplots(len(rows), columns, figsize=(1.6 * columns, 1.75 * len(rows)), dpi=150)
    shown = set()
    with tempfile.TemporaryDirectory() as folder:
        for line, (group, tools) in zip(axes, rows):
            for ax in line:
                ax.axis("off")
            for ax, seed in zip(line, tools):
                tool = protocol_tool(seed)
                file = Path(folder) / f"{seed}.png"
                render(tool, file, width=480, height=480)
                with Image.open(file) as image:
                    ax.imshow(np.asarray(image))
                name = tool.topology.split(":")[-1].replace("_", " ")
                ax.set_title(f"{name} ({seed})", fontsize=8, color=INK, pad=2)
            if group not in shown:
                shown.add(group)
                line[0].text(0, 1.2, group, transform=line[0].transAxes, fontsize=12, weight="bold",
                             color=INK)  # fmt: skip
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.955, wspace=0.04, hspace=0.32)
    fig.savefig(out / "0_new_tools_gallery.png", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out / '0_new_tools_gallery.png'}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("docs/figures/story"))
    parser.add_argument("--novel", type=Path, help="JSON of analyze_novel_tools.py")
    parser.add_argument("--gallery", action="store_true", help="Also render the new tools")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for figure in (progress, ranking, uses, failures, objects):
        figure(args.out)
    if args.gallery:
        gallery(args.out)
    if args.novel:
        new_tools(args.out, json.loads(args.novel.read_text()))


if __name__ == "__main__":
    main()

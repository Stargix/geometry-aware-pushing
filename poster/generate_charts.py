"""Generate high-contrast, at-a-glance vector SVG charts for the A0 IROS/ICRA poster.

Design philosophy (Tufte / Storytelling-with-Data for 2-3 m poster viewing):
- Muted cool gray (#cbd5e1 / #94a3b8) for baselines, controls, and non-focal context.
- Consistent modality colors ONLY when contrasting the 3 core paradigms:
    * Memory-Only (History): Teal (#0d9488)
    * Shape-Only (PointNet): Vivid Orange (#ea580c)
    * Ours (Memory + Shape / v10 Best): Deep Royal Indigo (#4338ca)
- Semantic outcome colors for ablations, causal probes, and failure rescues:
    * Positive / Robust / Rescued: Emerald Green (#16a34a)
    * Negative / Broken / Collapse: Crimson Red (#dc2626)
    * Partial / Warning: Amber (#d97706)
- Zero 16-to-20-bar rainbow clusters; large bold data labels directly on focal marks.

Run with:
    MPLCONFIGDIR=/tmp/mpl python3 -E poster/generate_charts.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets" / "charts"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Fira Sans", "DejaVu Sans"],
        "svg.fonttype": "path",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    }
)

INK = "#0f172a"
SUB = "#475569"
MUTED = "#94a3b8"
GRAY_BAR = "#cbd5e1"
GRAY_DARK = "#64748b"
GRID = "#e2e8f0"

C_MEM = "#0d9488"  # Teal: Memory-Only
C_SHAPE = "#ea580c"  # Vivid Orange: Shape-Only (PointNet64-XYZ)
C_OURS = "#4338ca"  # Royal Indigo: Ours (Memory + Shape / v10 Best)
C_OURS_LT = "#818cf8"  # Soft Indigo: intermediate Memory+Shape stage

C_GAIN = "#16a34a"  # Emerald: positive delta / robust / rescued
C_WARN = "#d97706"  # Amber: moderate drop / warning
C_FAIL = "#dc2626"  # Crimson: failure / hurts / collapses


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=10.0)


def save_svg(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {path.name}")


# =============================================================================
# CHART 1: Task Pass-vs-Fail Corridor + Focal Policy Architecture Table
# =============================================================================
def chart1_task_and_arch():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 3.45), gridspec_kw={"width_ratios": [1.0, 1.38]}
    )

    ax1.set_xlim(-2.3, 17.3)
    ax1.set_ylim(-3.7, 8.1)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(
        "Success Rule: ≤ 2.5 cm Corridor & 4 Checkpoints",
        fontsize=11.3,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )

    s = np.linspace(0, 14.0, 200)
    y_ref = 4.0 * np.sin(np.pi * s / 14.0)
    dx, dy = np.gradient(s), np.gradient(y_ref)
    norm = np.hypot(dx, dy)
    nx, ny = -dy / norm, dx / norm

    upper_x, upper_y = s + 2.1 * nx, y_ref + 2.1 * ny
    lower_x, lower_y = s - 2.1 * nx, y_ref - 2.1 * ny
    ax1.fill(
        np.concatenate([upper_x, lower_x[::-1]]),
        np.concatenate([upper_y, lower_y[::-1]]),
        color="#dcfce7",
        alpha=0.72,
        zorder=1,
    )
    ax1.plot(upper_x, upper_y, "--", color="#22c55e", lw=1.1, zorder=2)
    ax1.plot(lower_x, lower_y, "--", color="#22c55e", lw=1.1, zorder=2)
    ax1.plot(s, y_ref, ":", color="#15803d", lw=1.5, zorder=3)

    y_pass = y_ref + 0.55 * np.sin(2.3 * np.pi * s / 14.0)
    ax1.plot(s, y_pass, "-", color=C_GAIN, lw=2.8, zorder=4)
    s_fail = np.linspace(0, 10.5, 120)
    y_fail = 4.0 * np.sin(np.pi * s_fail / 14.0) + 0.042 * (s_fail**2)
    ax1.plot(s_fail, y_fail, "-", color=C_FAIL, lw=2.2, zorder=4)
    ax1.scatter([s_fail[-1]], [y_fail[-1]], marker="x", s=70, color=C_FAIL, lw=2.2, zorder=6)
    ax1.text(
        s_fail[-1] + 0.4,
        y_fail[-1] + 0.2,
        "Fail (>2.5 cm)",
        fontsize=8.2,
        fontweight="bold",
        color=C_FAIL,
        va="center",
    )
    ax1.text(8.7, 0.35, "Valid push (Pass)", fontsize=8.3, fontweight="bold", color=C_GAIN)

    for frac, lbl, ox, oy in [
        (0.25, "25%", -0.3, 1.4),
        (0.50, "50%", 0.0, -1.65),
        (0.75, "75%", 0.3, 1.35),
        (1.00, "100% + 0.3s stop", 0.3, -1.75),
    ]:
        idx = int(frac * (len(s) - 1))
        cx, cy = s[idx], y_ref[idx]
        ax1.scatter(
            [cx],
            [cy],
            s=75 if frac < 1.0 else 120,
            color=C_GAIN if frac == 1.0 else C_OURS,
            edgecolor="white",
            lw=1.5,
            zorder=5,
        )
        ax1.text(
            cx + ox,
            cy + oy,
            lbl,
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=INK,
        )

    disk = mpatches.Circle(
        (0.0, 0.0), 1.08, facecolor="#f97316", edgecolor="#9a3412", lw=1.5, zorder=6
    )
    ax1.add_patch(disk)
    ax1.text(
        0.0,
        0.0,
        "Disk",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="white",
        zorder=7,
    )
    tool_head = mpatches.FancyBboxPatch(
        (-1.7, -1.15),
        0.58,
        1.45,
        boxstyle="round,pad=0.08",
        facecolor=C_OURS,
        edgecolor="#1e1b4b",
        lw=1.2,
        zorder=6,
    )
    ax1.add_patch(tool_head)
    ax1.text(
        -1.4,
        -1.8,
        "Unseen\ntool",
        ha="center",
        va="top",
        fontsize=7.9,
        fontweight="bold",
        color=C_OURS,
    )

    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(0, 6.5)
    ax2.axis("off")
    ax2.set_title(
        "Policy Spectrum (Same Budget: 16,384 Worlds × 1,000 PPO Iters)",
        fontsize=11.3,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )

    rows = [
        (
            5.22,
            "Blind (MLP)",
            r"State $s_t$ only",
            "Feed-forward MLP",
            GRAY_DARK,
            "#f8fafc",
            "18.1%",
            False,
        ),
        (
            4.02,
            "RMA Student",
            r"History $s_{\leq t}$",
            r"2-Phase $\hat{z}_t \rightarrow z^*$ (MSE)",
            GRAY_DARK,
            "#f8fafc",
            "44.7%",
            False,
        ),
        (
            2.82,
            "Memory-Only",
            r"History $s_{\leq t}$",
            "256-unit LSTM (end-to-end)",
            C_MEM,
            "#f0fdfa",
            "41.7% → 61.0%",
            False,
        ),
        (
            1.62,
            "Shape-Only",
            r"64 XYZ + $s_t$",
            "PointNet64 → MLP",
            C_SHAPE,
            "#fff7ed",
            "41.3% → 75.8%",
            False,
        ),
        (
            0.32,
            "Memory + Shape",
            r"64 XYZ + $s_{\leq t}$",
            "PointNet64 + LSTM (+v10)",
            C_OURS,
            "#eef2ff",
            "59.0% → 89.4%",
            True,
        ),
    ]
    ax2.text(
        10.1,
        6.18,
        "Unseen Test\n(16t → 256t+)",
        ha="right",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=SUB,
    )
    for y, name, inp, arch, col, row_bg, score, is_ours in rows:
        bh = 0.90 if is_ours else 0.80
        if is_ours:
            hl = mpatches.FancyBboxPatch(
                (0.0, y - 0.08),
                10.15,
                bh + 0.16,
                boxstyle="round,pad=0.06",
                facecolor="#eef2ff",
                edgecolor=C_OURS,
                lw=1.8,
            )
            ax2.add_patch(hl)
        pill = mpatches.FancyBboxPatch(
            (0.08, y), 2.25, bh, boxstyle="round,pad=0.07", facecolor=col, edgecolor="none"
        )
        ax2.add_patch(pill)
        ax2.text(
            1.20,
            y + bh / 2,
            name,
            ha="center",
            va="center",
            fontsize=8.9 if is_ours else 8.5,
            fontweight="bold",
            color="white",
        )

        b1 = mpatches.FancyBboxPatch(
            (2.58, y),
            1.98,
            bh,
            boxstyle="round,pad=0.07",
            facecolor="white",
            edgecolor="#cbd5e1",
            lw=1.0,
        )
        ax2.add_patch(b1)
        ax2.text(3.57, y + bh / 2, inp, ha="center", va="center", fontsize=8.3, color=INK)

        b2 = mpatches.FancyBboxPatch(
            (4.82, y),
            3.22,
            bh,
            boxstyle="round,pad=0.07",
            facecolor=row_bg,
            edgecolor=col,
            lw=1.5 if is_ours else 1.1,
        )
        ax2.add_patch(b2)
        ax2.text(
            6.43,
            y + bh / 2,
            arch,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=INK,
        )

        ax2.annotate(
            "",
            xy=(2.55, y + bh / 2),
            xytext=(2.36, y + bh / 2),
            arrowprops=dict(arrowstyle="->", color=SUB, lw=1.0),
        )
        ax2.annotate(
            "",
            xy=(4.79, y + bh / 2),
            xytext=(4.59, y + bh / 2),
            arrowprops=dict(arrowstyle="->", color=SUB, lw=1.0),
        )
        ax2.text(
            10.05,
            y + bh / 2,
            score,
            ha="right",
            va="center",
            fontsize=9.5 if is_ours else 8.6,
            fontweight="bold",
            color=col,
        )

    fig.tight_layout(w_pad=1.4)
    save_svg(fig, "chart1_task_and_arch.svg")


# =============================================================================
# CHART 2: 16-Tool Focal Policy Comparison + Semantic Green/Red Ablation
# =============================================================================
def chart2_ablation_and_v3():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 4.10), gridspec_kw={"width_ratios": [1.22, 1.00]}
    )

    policies = [
        "Blind (MLP)",
        "Raw 64-pt MLP",
        "RMA-XYZ (Student)",
        "Memory-Only (LSTM)",
        "Shape-Only (PointNet)",
        "Ours: Memory + Shape",
    ]
    unseen_fam = [13.6, 18.0, 32.5, 39.9, 42.1, 56.4]
    held_out = [18.1, 44.4, 44.7, 54.3, 51.8, 72.3]
    bar_cols = [GRAY_BAR, GRAY_BAR, "#cbd5e1", C_MEM, C_SHAPE, C_OURS]
    txt_cols = [GRAY_DARK, GRAY_DARK, GRAY_DARK, C_MEM, C_SHAPE, C_OURS]
    y = np.arange(len(policies))

    clean_ax(ax1, grid_axis="x")
    ax1.axhspan(4.52, 5.48, color="#eef2ff", zorder=0)
    bars = ax1.barh(y, unseen_fam, 0.56, color=bar_cols, edgecolor="none", zorder=3)
    bars[-1].set_edgecolor("#1e1b4b")
    bars[-1].set_linewidth(1.5)

    ax1.scatter(
        held_out,
        y,
        s=62,
        facecolor="white",
        edgecolor=INK,
        lw=1.8,
        zorder=5,
        label="Dot = Held-out seen kinds (200–207)",
    )
    ax1.barh([], [], color=C_OURS, label="Bar = Unseen hammers/hooks (300–307)")

    for i, (uf, ho) in enumerate(zip(unseen_fam, held_out)):
        sz = 9.8 if i == 5 else 8.6
        if ho - uf < 11.0:
            ax1.text(
                ho + 1.8,
                i,
                f"{uf:.1f}% ({ho:.0f}%)",
                va="center",
                fontsize=sz,
                fontweight="bold",
                color=txt_cols[i],
            )
        else:
            ax1.text(
                uf + 1.0,
                i,
                f"{uf:.1f}%",
                va="center",
                fontsize=sz,
                fontweight="bold",
                color=txt_cols[i],
            )
            ax1.text(
                ho + 1.8,
                i,
                f"({ho:.0f}%)",
                va="center",
                fontsize=8.3,
                fontweight="bold" if i == 5 else "normal",
                color=INK if i == 5 else SUB,
            )

    ax1.annotate(
        "+14–21 pts over\neither parent!",
        xy=(72.3, 4.86),
        xytext=(65.0, 2.10),
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.9),
        fontsize=8.8,
        fontweight="bold",
        color=C_OURS,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#eef2ff", edgecolor=C_OURS, lw=1.1),
    )

    ax1.set_yticks(y, policies, fontsize=9.3)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.get_yticklabels()[-1].set_color(C_OURS)
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Push Success Rate (%, 10 seeds)", fontsize=9.2, color=SUB)
    ax1.set_title(
        "16-Tool Regime: Combining Shape + Memory Wins",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=8,
    )
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    factors = [
        "128 vs 64 points\n(no effect)",
        "Exact normals\n(fingerprints tools!)",
        "PointNet encoder\n(vs raw MLP)",
        "Resample cloud/ep.\n(stops ID overfitting)",
    ]
    deltas = [2.3, -11.7, 9.7, 14.4]
    ci_lo = [-5.9, -18.1, 3.8, 8.6]
    ci_hi = [10.3, -5.3, 16.0, 19.6]
    yf = np.arange(len(factors))
    cols = [GRAY_BAR, C_FAIL, C_GAIN, C_GAIN]
    tcols = [GRAY_DARK, C_FAIL, C_GAIN, C_GAIN]

    clean_ax(ax2, grid_axis="x")
    ax2.axvspan(-29, 0, color="#fef2f2", alpha=0.65, zorder=0)
    ax2.axvspan(0, 31, color="#f0fdf4", alpha=0.65, zorder=0)
    ax2.axvline(0, color=INK, lw=1.2, zorder=2)
    ax2.text(-27.0, 3.56, "HURTS (−)", fontsize=8.4, fontweight="bold", color=C_FAIL, va="center")
    ax2.text(
        29.0,
        3.56,
        "HELPS (+)",
        fontsize=8.4,
        fontweight="bold",
        color=C_GAIN,
        ha="right",
        va="center",
    )

    ax2.barh(yf, deltas, 0.50, color=cols, zorder=3)
    err_lo = [d - lo for d, lo in zip(deltas, ci_lo)]
    err_hi = [hi - d for d, hi in zip(deltas, ci_hi)]
    ax2.errorbar(
        deltas,
        yf,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor=INK,
        elinewidth=1.4,
        capsize=3.5,
        zorder=4,
    )
    for i, d in enumerate(deltas):
        xpos = ci_hi[i] + 1.1 if d >= 0 else ci_lo[i] - 1.1
        ha = "left" if d >= 0 else "right"
        ax2.text(
            xpos,
            i,
            f"{d:+.1f} pts",
            va="center",
            ha=ha,
            fontsize=9.2,
            fontweight="bold",
            color=tcols[i],
        )
    ax2.set_yticks(yf, factors, fontsize=8.9)
    ax2.set_xlim(-29, 31)
    ax2.set_ylim(-0.55, 3.85)
    ax2.set_xlabel("Δ Unseen-Family Success (pts, 95% CI)", fontsize=9.2, color=SUB)
    ax2.set_title(
        "4-Factor Ablation: What Actually Matters?",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=8,
    )

    fig.tight_layout(w_pad=1.4)
    save_svg(fig, "chart2_ablation_and_v3.svg")


# =============================================================================
# CHART 3: Scaling Progression (Gray -> Plateau -> Winner) + Slopegraph Crossover
# =============================================================================
def chart3_scaling_and_ranking():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 4.00), gridspec_kw={"width_ratios": [1.26, 1.02]}
    )

    banks = [
        "16 tools\n(starved)",
        "64 tools\n(all 12 heads)",
        "256 tools\n(natural)",
        "1,024 tools\n(natural)",
        "Stretched 256\n(+long reach)",
    ]
    all48 = [59.0, 78.0, 76.0, 78.7, 82.1]
    all48_sd = [3.8, 7.7, 4.2, 8.0, 3.8]
    oor14 = [30.8, 62.8, 58.6, 72.0, 73.3]
    x = np.arange(len(banks))
    w = 0.36

    c_all = [GRAY_BAR, C_OURS_LT, C_OURS_LT, C_OURS_LT, C_OURS]
    c_oor = ["#fca5a5", "#cbd5e1", "#cbd5e1", "#cbd5e1", C_GAIN]

    clean_ax(ax1, grid_axis="y")
    ax1.axhspan(75.5, 79.5, color="#eef2ff", alpha=0.85, zorder=0)
    ax1.text(
        2.45,
        95.5,
        "Natural bank plateaus ~76–79% at ≥64 tools",
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=C_OURS,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#eef2ff", edgecolor=C_OURS_LT, lw=0.9),
    )

    bars1 = ax1.bar(x - w / 2, all48, w, color=c_all, zorder=3, label="All 48 unseen test tools")
    bars1[-1].set_edgecolor("#1e1b4b")
    bars1[-1].set_linewidth(1.4)
    ax1.errorbar(
        x - w / 2, all48, all48_sd, fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.5, zorder=4
    )

    ax1.bar(
        x + w / 2, oor14, w, color=c_oor, zorder=3, label="14 long/high-lever tools (31% → 73%)"
    )

    for i, (a, sd, o) in enumerate(zip(all48, all48_sd, oor14)):
        fcol_a = C_OURS if i == 4 else (GRAY_DARK if i == 0 else INK)
        fcol_o = C_GAIN if i == 4 else (C_FAIL if i == 0 else GRAY_DARK)
        sz = 9.5 if i in (0, 4) else 8.4
        ax1.text(
            i - w / 2,
            a + sd + 1.8,
            f"{a:.0f}%",
            ha="center",
            fontsize=sz,
            fontweight="bold",
            color=fcol_a,
        )
        ax1.text(
            i + w / 2,
            o + 1.8,
            f"{o:.0f}%",
            ha="center",
            fontsize=sz,
            fontweight="bold",
            color=fcol_o,
        )

    ax1.set_xticks(x, banks, fontsize=8.5)
    ax1.get_xticklabels()[-1].set_fontweight("bold")
    ax1.get_xticklabels()[-1].set_color(C_OURS)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Test Success (%)", fontsize=9.2, color=SUB)
    ax1.set_title(
        "Scaling Tools & Reach: Long Failures Were Missing Data",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=8,
    )
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8)

    clean_ax(ax2, grid_axis="y")
    arms = [
        ("Ours: Memory + Shape", [59.0, 76.0], [3.8, 4.2], C_OURS, 80.5, 2.8),
        ("Shape-Only (PointNet)", [41.3, 75.8], [2.5, 5.8], C_SHAPE, 72.0, 3.5),
        ("Memory-Only (LSTM)", [41.7, 61.0], [11.4, 9.1], C_MEM, 59.5, 2.4),
    ]
    for idx, (lbl, vals, sds, col, y_lbl, lw) in enumerate(arms):
        xp = np.array([0.0, 1.0]) + (idx - 1) * 0.022
        ax2.errorbar(
            xp,
            vals,
            sds,
            color=col,
            lw=lw,
            marker="o",
            markersize=8.5,
            markeredgecolor="white",
            markeredgewidth=1.4,
            capsize=3,
            label=lbl,
            zorder=4 + idx,
        )
        ax2.text(
            1.07, y_lbl, f"{vals[1]:.1f}%", va="center", fontsize=9.6, fontweight="bold", color=col
        )
    ax2.text(
        -0.07, 59.0, "59.0%", ha="right", va="center", fontsize=9.2, fontweight="bold", color=C_OURS
    )
    ax2.text(
        -0.07,
        41.5,
        "41.3–41.7%",
        ha="right",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=GRAY_DARK,
    )
    ax2.annotate(
        "Shape-Only jumps +34.5 pts\n& catches Memory+Shape!",
        xy=(0.96, 75.5),
        xytext=(-0.02, 90.0),
        arrowprops=dict(arrowstyle="->", color=C_SHAPE, lw=1.9),
        fontsize=8.8,
        fontweight="bold",
        color=C_SHAPE,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fff7ed", edgecolor=C_SHAPE, lw=1.1),
    )
    ax2.set_xlim(-0.42, 1.38)
    ax2.set_ylim(22, 106)
    ax2.set_xticks(
        [0, 1], ["16 Training Tools\n(10 seeds)", "256 Training Tools\n(3 seeds)"], fontsize=9.1
    )
    ax2.set_title(
        "Ranking Flip: Shape Catches Up at Scale",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=8,
    )
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    fig.tight_layout(w_pad=1.35)
    save_svg(fig, "chart3_scaling_and_ranking.svg")


# =============================================================================
# CHART 4: Semantic Traffic-Light Causal Probes + Horizon + Shared-Start R^2
# =============================================================================
def chart4_memory_forensics():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(10.6, 4.10), gridspec_kw={"width_ratios": [1.24, 0.93, 1.00]}
    )

    probes = [
        "1-cam / 5mm noise",
        "Head points only",
        "Support only (no head)",
        "Wrong tool cloud",
        "Memory cleared",
    ]
    d_ours = [-1.6, -0.5, -18.3, -75.4, -80.0]
    d_shape = [-2.3, -10.6, -37.3, -83.9, None]
    sev_cols = [C_GAIN, C_GAIN, C_WARN, C_FAIL, C_FAIL]
    y = np.arange(len(probes))[::-1]

    clean_ax(ax1, grid_axis="x")
    ax1.axhspan(2.52, 4.48, color="#f0fdf4", alpha=0.68, zorder=0)
    ax1.axhspan(1.52, 2.48, color="#fffbeb", alpha=0.78, zorder=0)
    ax1.axhspan(-0.48, 1.48, color="#fef2f2", alpha=0.68, zorder=0)
    ax1.axvline(0, color=INK, lw=1.0)

    ax1.barh(y, d_ours, 0.54, color=sev_cols, zorder=3, label="Bar = Memory + Shape")
    sx = [v for v in d_shape if v is not None]
    sy = [yy for yy, v in zip(y, d_shape) if v is not None]
    ax1.scatter(
        sx,
        sy,
        s=58,
        facecolor="white",
        edgecolor=C_SHAPE,
        lw=2.1,
        zorder=5,
        label="Dot = Shape-Only",
    )

    for i, yy in enumerate(y):
        val = d_ours[i]
        v_str = f"{val:.1f}" if abs(val) < 3 else f"{val:.0f}"
        xpos = min(val - 2.2, -4.0)
        if d_shape[i] is not None and d_shape[i] < val - 6:
            xpos = d_shape[i] - 2.4
            lbl = f"{v_str} ({d_shape[i]:.0f})"
        else:
            lbl = v_str
        ax1.text(
            xpos,
            yy,
            f"{lbl} pts",
            va="center",
            ha="right",
            fontsize=8.5,
            fontweight="bold",
            color=sev_cols[i],
        )

    ax1.set_yticks(y, probes, fontsize=8.8)
    ax1.set_xlim(-118, 6)
    ax1.set_xlabel("Δ Held-Out Success (pts)", fontsize=8.9, color=SUB)
    ax1.set_title(
        "(a) What Breaks It? (Green=Safe, Red=Fatal)",
        fontsize=10.3,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=7,
    )
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, frameon=False, fontsize=8.0
    )

    t_win = [0.02, 0.1, 0.2, 0.5, 1.0, 2.0]
    loss_both = [-80.0, -36.8, -11.4, -2.9, -1.0, -0.6]
    loss_mem = [-76.0, -55.3, -34.1, -11.5, -4.2, -1.5]
    clean_ax(ax2, grid_axis="y")
    ax2.axvspan(-0.05, 0.48, color="#fef2f2", alpha=0.55, zorder=0)
    ax2.axvspan(0.48, 2.1, color="#dcfce7", alpha=0.58, zorder=0)
    ax2.axhline(0, color=INK, lw=0.9, ls="--")
    ax2.plot(
        t_win, loss_both, "-o", color=C_OURS, lw=2.6, markersize=6, label="Mem + Shape (~0.5 s)"
    )
    ax2.plot(
        t_win, loss_mem, "-s", color=C_MEM, lw=2.4, markersize=5.8, label="Memory-Only (1–2 s)"
    )
    ax2.scatter([0.5], [-2.9], s=115, facecolor="none", edgecolor=C_OURS, lw=2.0, zorder=6)
    ax2.text(
        1.28,
        -33,
        "0.5–2 s history\nis all it needs!",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#15803d",
    )
    ax2.set_xlim(-0.05, 2.1)
    ax2.set_ylim(-86, 6)
    ax2.set_xlabel("History Kept Before Reset (s)", fontsize=8.9, color=SUB)
    ax2.set_ylabel("Δ Success (pts)", fontsize=8.9, color=SUB)
    ax2.set_title(
        "(b) Memory Horizon Needed", fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=7
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=7.9)

    times = [0.0, 0.6, 1.0, 2.0, 4.0]
    r2_v6_hid = [0.67, 0.92, 0.92, 0.87, 0.85]
    r2_v8_hid = [-0.02, 0.29, 0.71, 0.76, 0.81]
    r2_v8_obs = [-0.02, 0.51, 0.72, 0.75, 0.83]
    clean_ax(ax3, grid_axis="y")
    ax3.plot(
        times,
        r2_v6_hid,
        "--^",
        color=MUTED,
        lw=1.6,
        markersize=5,
        label="Normal start (t=0 leak: 0.67)",
    )
    ax3.plot(
        times, r2_v8_hid, "-o", color=C_MEM, lw=2.7, markersize=6, label=r"Shared start: LSTM $h_t$"
    )
    ax3.plot(
        times,
        r2_v8_obs,
        ":d",
        color=INK,
        lw=2.0,
        markersize=5.5,
        label=r"Shared start: obs $s_t$ alone",
    )
    ax3.scatter([0.0], [-0.02], s=85, color=C_FAIL, zorder=6)
    ax3.scatter([1.0], [0.71], s=95, color=C_GAIN, zorder=6)
    ax3.annotate(
        "~1 s physical contact\nreveals length (R²=0.71)",
        xy=(1.05, 0.71),
        xytext=(1.28, 0.18),
        arrowprops=dict(arrowstyle="->", color=C_GAIN, lw=1.6),
        fontsize=8.1,
        fontweight="bold",
        color="#15803d",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0fdf4", edgecolor=C_GAIN, lw=0.9),
    )
    ax3.set_ylim(-0.12, 1.05)
    ax3.set_xlabel("Episode Time (s)", fontsize=8.9, color=SUB)
    ax3.set_ylabel("Cross-Val Tool Length R²", fontsize=8.9, color=SUB)
    ax3.set_title(
        "(c) Shared-Start Decoding (v8)",
        fontsize=10.3,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=7,
    )
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=7.6)

    fig.tight_layout(w_pad=1.1)
    save_svg(fig, "chart4_memory_forensics.svg")


# =============================================================================
# CHART 5: Full Project Climb (59% -> 89.4%) + Focal Novel-Tool Transfer
# =============================================================================
def chart5_v10_and_novel_tools():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 3.85), gridspec_kw={"width_ratios": [0.98, 1.24]}
    )

    stages = [
        "16 tools\n(v4 base)",
        "256 tools\n(v5 scale)",
        "Stretched\n256 (v5)",
        "+ Critic &\nCurric. (v10)",
    ]
    vals = [59.0, 76.0, 82.1, 89.4]
    sds = [3.8, 4.2, 3.8, 1.7]
    cols = [GRAY_BAR, "#93c5fd", C_OURS_LT, C_OURS]
    tcols = [GRAY_DARK, "#1d4ed8", C_OURS, C_OURS]
    x1 = np.arange(len(stages))

    clean_ax(ax1, grid_axis="y")
    bars = ax1.bar(x1, vals, 0.54, color=cols, zorder=3)
    bars[-1].set_edgecolor("#1e1b4b")
    bars[-1].set_linewidth(1.5)
    ax1.errorbar(x1, vals, sds, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=4)
    for i, (v, sd) in enumerate(zip(vals, sds)):
        ax1.text(
            i,
            v + sd + 1.8,
            f"{v:.1f}%",
            ha="center",
            fontsize=10.0 if i == 3 else 8.9,
            fontweight="bold",
            color=tcols[i],
        )

    # Place arrow cleanly ABOVE 89.4% label so zero text overlap!
    ax1.annotate(
        "+30.4 pts total!",
        xy=(3.0, 100.5),
        xytext=(0.15, 99.5),
        arrowprops=dict(arrowstyle="->", color=C_GAIN, lw=2.0, connectionstyle="arc3,rad=-0.10"),
        fontsize=9.5,
        fontweight="bold",
        color=C_GAIN,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#dcfce7", edgecolor=C_GAIN, lw=1.1),
    )
    ax1.set_xticks(x1, stages, fontsize=8.4)
    ax1.get_xticklabels()[-1].set_fontweight("bold")
    ax1.get_xticklabels()[-1].set_color(C_OURS)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("48-Tool Unseen Success (%)", fontsize=9.2, color=SUB)
    ax1.set_title(
        "Full Climb on 48 Unseen Tools: 59% → 89.4%",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=7,
    )

    groups = [
        "Control\n(8 tools)",
        "New Heads\n4 families (16)",
        "New Topologies\n2-arm/side/loop",
        "Everyday Tools\n12 objects",
        "ALL 40\nNOVEL TOOLS",
    ]
    b_best = [92.7, 83.7, 89.3, 89.3, 87.1]
    b_str = [86.3, 76.6, 78.1, 79.7, 78.0]
    b_shp = [87.7, 74.1, 67.4, 80.5, 74.0]
    b_mem = [68.2, 54.7, 67.8, 63.9, 61.4]
    x2 = np.arange(len(groups))

    clean_ax(ax2, grid_axis="y")
    ax2.axvspan(3.52, 4.48, color="#eef2ff", zorder=0)
    g_cols = [GRAY_BAR, C_OURS_LT, C_OURS_LT, C_OURS_LT, C_OURS]
    gbars = ax2.bar(
        x2, b_best, 0.52, color=g_cols, zorder=3, label="Bar = Ours (v10 Best: 87.1% novel)"
    )
    gbars[-1].set_edgecolor("#1e1b4b")
    gbars[-1].set_linewidth(1.5)

    ax2.plot(
        x2,
        b_str,
        "--o",
        color="#64748b",
        lw=1.5,
        markersize=5.5,
        zorder=4,
        label="Stretched v5 before v10 (78.0%)",
    )
    ax2.plot(
        x2,
        b_shp,
        "-D",
        color=C_SHAPE,
        lw=2.1,
        markersize=6.4,
        markeredgecolor="white",
        zorder=5,
        label="Shape-Only (74.0%; 45% on 2-arms)",
    )
    ax2.plot(
        x2,
        b_mem,
        "-s",
        color=C_MEM,
        lw=2.1,
        markersize=6.2,
        markeredgecolor="white",
        zorder=5,
        label="Memory-Only (61.4%)",
    )

    for i, val in enumerate(b_best):
        col = C_OURS if i >= 1 else GRAY_DARK
        ax2.text(
            i,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            fontsize=9.8 if i == 4 else 8.9,
            fontweight="bold",
            color=col,
        )

    ax2.set_xticks(x2, groups, fontsize=8.2)
    ax2.get_xticklabels()[-1].set_fontweight("bold")
    ax2.get_xticklabels()[-1].set_color(C_OURS)
    ax2.set_ylim(35, 107)
    ax2.set_title(
        "Zero-Shot on 40 Out-of-Generator Tools (v12)",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=7,
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.9)

    fig.tight_layout(w_pad=1.3)
    save_svg(fig, "chart5_v10_and_novel_tools.svg")


# =============================================================================
# CHART 6: Paired Gain Dumbbell (v15 Disks) + Semantic Red-to-Green Rescue (v16 Paths)
# =============================================================================
def chart6_objects_and_paths():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 4.15), gridspec_kw={"width_ratios": [1.02, 1.18]}
    )

    conds = [
        "Hardest: 2cm\nSmall Disk",
        "6 Size/Physics\nProbes",
        "3 Unseen Shapes\nsq / rect / hex",
        "Standard\n3cm Disk",
    ]
    one_nomem = [61.4, 78.7, 80.4, 84.8]
    var_nomem = [68.1, 83.5, 84.3, 89.9]
    one_mem = [62.4, 81.7, 85.2, 89.0]
    var_mem = [64.7, 81.1, 82.6, 87.9]
    y1 = np.arange(len(conds))

    clean_ax(ax1, grid_axis="x")
    for i in range(len(conds)):
        yn = y1[i] + 0.16
        ax1.plot([one_nomem[i], var_nomem[i]], [yn, yn], "-", color=C_SHAPE, lw=3.2, zorder=3)
        ax1.scatter(
            [one_nomem[i]], [yn], s=60, facecolor="white", edgecolor=C_SHAPE, lw=2.1, zorder=4
        )
        ax1.scatter([var_nomem[i]], [yn], s=80, color=C_SHAPE, zorder=5)
        gain = var_nomem[i] - one_nomem[i]
        ax1.text(
            var_nomem[i] + 1.1,
            yn,
            f"+{gain:.1f} pts ({var_nomem[i]:.0f}%)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=C_SHAPE,
        )

        ym = y1[i] - 0.16
        ax1.plot([one_mem[i], var_mem[i]], [ym, ym], "--", color=C_OURS, lw=2.0, zorder=3)
        ax1.scatter([one_mem[i]], [ym], s=65, facecolor="white", edgecolor=C_OURS, lw=2.0, zorder=4)
        ax1.scatter([var_mem[i]], [ym], s=55, color=C_OURS_LT, zorder=4)
        dm = var_mem[i] - one_mem[i]
        ax1.text(
            max(one_mem[i], var_mem[i]) + 1.1,
            ym,
            f"{one_mem[i]:.0f}% ({dm:+.1f} NS)",
            va="center",
            fontsize=8.2,
            color=C_OURS,
        )

    ax1.plot(
        [],
        [],
        "-o",
        color=C_SHAPE,
        lw=2.8,
        label="No Memory: 1 Disk (open) → Varied (solid)  [+4 to +7 pts!]",
    )
    ax1.plot(
        [],
        [],
        "--o",
        color=C_OURS,
        lw=2.0,
        label="With Memory: 1 Disk (open) → Varied (solid)  [already high!]",
    )

    ax1.set_yticks(y1, conds, fontsize=8.6)
    ax1.set_xlim(54, 111)
    ax1.set_xlabel("Success Rate (%, 48 tools)", fontsize=9.0, color=SUB)
    ax1.set_title(
        "Varied Disks Lift Only Memoryless Policy (v15)",
        fontsize=10.7,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=7,
    )
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=1, frameon=False, fontsize=7.7
    )

    kinds = [
        "Protocol\nFwd",
        "Long\n18–22cm",
        "Unseen\nS-Curve",
        "Sharp\nBend",
        "Turned\n45°",
        "Turned\n90°",
    ]
    fwd_only = [89.4, 78.4, 85.0, 79.9, 55.6, 0.1]
    var_path = [86.0, 80.3, 84.4, 88.1, 92.3, 66.5]
    x2 = np.arange(len(kinds))
    w2 = 0.37

    clean_ax(ax2, grid_axis="y")
    ax2.axvspan(3.52, 5.48, color="#f0fdf4", alpha=0.62, zorder=0)
    c_before = [GRAY_BAR, GRAY_BAR, GRAY_BAR, GRAY_BAR, "#fca5a5", C_FAIL]
    c_after = [GRAY_DARK, GRAY_DARK, C_OURS_LT, C_GAIN, C_GAIN, C_GAIN]

    ax2.bar(
        x2 - w2 / 2,
        fwd_only,
        w2,
        color=c_before,
        zorder=3,
        label="Forward-trained (v10; red = sideways failure)",
    )
    ax2.bar(
        x2 + w2 / 2,
        var_path,
        w2,
        color=c_after,
        zorder=3,
        label="Varied-path trained (v16; green = rescued!)",
    )

    for i, (f0, vp) in enumerate(zip(fwd_only, var_path)):
        fc0 = C_FAIL if i >= 4 else GRAY_DARK
        fc1 = C_GAIN if i >= 3 else INK
        ax2.text(
            i - w2 / 2,
            f0 + 1.8,
            f"{f0:.0f}%",
            ha="center",
            fontsize=8.5 if i >= 4 else 7.8,
            fontweight="bold",
            color=fc0,
        )
        ax2.text(
            i + w2 / 2,
            vp + 1.8,
            f"{vp:.0f}%",
            ha="center",
            fontsize=9.0 if i >= 4 else 8.0,
            fontweight="bold",
            color=fc1,
        )

    ax2.text(
        4 + w2 / 2, 102.0, "+36.7 pts", ha="center", fontsize=8.6, fontweight="bold", color=C_GAIN
    )
    ax2.annotate(
        "+66.5 pts!",
        xy=(5 + w2 / 2, 72.0),
        xytext=(5.05, 92.5),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_GAIN, lw=1.9),
        fontsize=9.2,
        fontweight="bold",
        color=C_GAIN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#dcfce7", edgecolor=C_GAIN, lw=1.1),
    )
    ax2.set_xticks(x2, kinds, fontsize=8.3)
    ax2.set_ylim(0, 113)
    ax2.set_title(
        "Lateral Failure (0.1%) Rescued by Varied Paths (v16)",
        fontsize=10.7,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=7,
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=7.8)

    fig.tight_layout(w_pad=1.3)
    save_svg(fig, "chart6_objects_and_paths.svg")


def main():
    chart1_task_and_arch()
    chart2_ablation_and_v3()
    chart3_scaling_and_ranking()
    chart4_memory_forensics()
    chart5_v10_and_novel_tools()
    chart6_objects_and_paths()


if __name__ == "__main__":
    main()

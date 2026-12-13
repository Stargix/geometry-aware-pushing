"""Generate vector SVG figures for the asymmetric ICRA/IROS A0 poster layout.

Left column figures (width ~8.9 in, Methodology & Mechanistic Analysis):
- chart1_task_corridor.svg: 2.5 cm cross-track success rule & contact-start baseline.
- chart2_method_and_splits.svg: 5-policy architecture spectrum & 34-category split pipeline.
- chart3_ablation_and_memory.svg: 2x2 grid (4-factor PointNet ablation, spatial/modality
  probes, recurrent horizon curve, shared-posture length R^2 decoding).

Right column figures (width ~12.6 in, Dominant Experimental Results & Limitations):
- chart4_main_results.svg: 3-panel flagship results (16->256 tool policy crossover,
  cumulative 59.0%->89.4% progression on 48 unseen tools, zero-shot 87.1% on 40 novel tools).
- chart5_generalization_results.svg: 3-panel object & path results (9 zero-shot object
  probes, 5-seed 2x2 object randomization vs. recurrence, omnidirectional/S-curve paths).
- chart6_failures_and_limitations.svg: 3-panel failure & limitation diagnostics (episode
  failure-mode decomposition, worst-case geometric/object/compute bottlenecks, native
  MuJoCo vs. MuJoCo Warp contact-fidelity audit across 312 pushes).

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

C_MEM = "#0d9488"  # Teal: LSTM (Interaction History Only)
C_SHAPE = "#ea580c"  # Orange: PointNet (Explicit Shape Only)
C_OURS = "#4338ca"  # Indigo: PointNet + LSTM (Joint Shape + History)
C_OURS_LT = "#818cf8"  # Soft Indigo: intermediate stage

C_GAIN = "#16a34a"  # Emerald: statistically significant gain / robust
C_WARN = "#d97706"  # Amber: moderate degradation / warning
C_FAIL = "#dc2626"  # Crimson: severe degradation / bottleneck


def clean_ax(ax, grid_axis="y", labelsize=9.6):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=labelsize)


def save_svg(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white", pad_inches=0.06)
    plt.close(fig)
    print(f"Wrote {path.name}")


# =============================================================================
# LEFT CHART 1: Task Corridor & Single-Tool Contact-Start Exploration Baseline
# =============================================================================
def chart1_task_corridor():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.9, 2.88), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    ax1.set_xlim(-2.3, 17.3)
    ax1.set_ylim(-3.8, 8.1)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(
        "(a) ≤ 2.5 cm Cross-Track Corridor",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=5,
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
    ax1.plot(s, y_ref, ":", color="#15803d", lw=1.4, zorder=3)

    y_pass = y_ref + 0.55 * np.sin(2.3 * np.pi * s / 14.0)
    ax1.plot(s, y_pass, "-", color=C_GAIN, lw=2.6, zorder=4)
    s_fail = np.linspace(0, 10.5, 120)
    y_fail = 4.0 * np.sin(np.pi * s_fail / 14.0) + 0.042 * (s_fail**2)
    ax1.plot(s_fail, y_fail, "-", color=C_FAIL, lw=2.1, zorder=4)
    ax1.scatter([s_fail[-1]], [y_fail[-1]], marker="x", s=65, color=C_FAIL, lw=2.0, zorder=6)
    ax1.text(
        s_fail[-1] + 0.35,
        y_fail[-1] + 0.2,
        "Excursion > 2.5 cm",
        fontsize=7.7,
        fontweight="bold",
        color=C_FAIL,
        va="center",
    )
    ax1.text(
        7.0,
        0.10,
        "Compliant\ntrajectory",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_GAIN,
    )

    for frac, lbl, ox, oy in [
        (0.25, "25%", -0.3, 1.4),
        (0.50, "50%", 0.0, -1.65),
        (0.75, "75%", 0.3, 1.35),
        (1.00, "100% (0.3 s hold)", 0.0, -1.75),
    ]:
        idx = int(frac * (len(s) - 1))
        cx, cy = s[idx], y_ref[idx]
        ax1.scatter(
            [cx],
            [cy],
            s=65 if frac < 1.0 else 105,
            color=C_GAIN if frac == 1.0 else C_OURS,
            edgecolor="white",
            lw=1.4,
            zorder=5,
        )
        ax1.text(
            cx + ox,
            cy + oy,
            lbl,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=INK,
        )

    disk = mpatches.Circle(
        (0.0, 0.0), 1.08, facecolor="#f97316", edgecolor="#9a3412", lw=1.4, zorder=6
    )
    ax1.add_patch(disk)
    ax1.text(
        0.0,
        0.0,
        "Disk",
        ha="center",
        va="center",
        fontsize=7.2,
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
        "Mounted\ntool",
        ha="center",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        color=C_OURS,
    )

    # Right: Single-tool exploration baseline (contact starts remove 1/10 stalled seeds)
    recipes = [
        "limit4\n(1/10 stalled)",
        "limit\n(1/10 stalled)",
        "limit3\n(1/10 stalled)",
        "limit + 50%\nContact Starts",
    ]
    curve_mean = [80.7, 85.0, 85.6, 95.7]
    curve_sd = [29.3, 30.7, 30.4, 2.6]
    y = np.arange(len(recipes))
    cols = [GRAY_BAR, GRAY_BAR, GRAY_BAR, C_GAIN]

    clean_ax(ax2, grid_axis="x", labelsize=8.6)
    ax2.barh(y, curve_mean, 0.54, color=cols, zorder=3)
    ax2.errorbar(
        curve_mean,
        y,
        xerr=curve_sd,
        fmt="none",
        ecolor=INK,
        elinewidth=1.2,
        capsize=3,
        zorder=4,
    )
    for i, (m, sd) in enumerate(zip(curve_mean, curve_sd)):
        lbl = f"{m:.1f} ± {sd:.1f}% (0/10 stalled)" if i == 3 else f"{m:.0f}% (±{sd:.0f})"
        col = "white" if i == 3 else INK
        ax2.text(
            6.0,
            i,
            lbl,
            va="center",
            fontsize=8.2 if i == 3 else 7.9,
            fontweight="bold",
            color=col,
            zorder=5,
        )
    ax2.set_yticks(y, recipes, fontsize=8.3)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.get_yticklabels()[-1].set_color(C_GAIN)
    ax2.set_xlim(0, 106)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Curved-Path Success (%, 10 seeds)", fontsize=8.4, color=SUB)
    ax2.set_title(
        "(b) Contact-Initialized Exploration",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=5,
    )

    fig.tight_layout(w_pad=1.2)
    save_svg(fig, "chart1_task_corridor.svg")


# =============================================================================
# LEFT CHART 2: Policy Architectures & 34-Category Training/Evaluation Pipeline
# =============================================================================
def chart2_method_and_splits():
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.9, 4.25), gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    ax1.set_xlim(0, 10.2)
    ax1.set_ylim(0, 6.35)
    ax1.axis("off")
    ax1.set_title(
        "(a) Policy Architecture Spectrum (16,384 GPU Worlds × 1,000 PPO Iterations)",
        fontsize=10.6,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=4,
    )

    rows = [
        (
            5.12,
            "Blind MLP",
            r"State $s_t$ only",
            "Feed-forward Actor-Critic MLP",
            GRAY_DARK,
            "#f8fafc",
            False,
        ),
        (
            3.90,
            "RMA Student",
            r"History $s_{\leq t}$",
            r"2-Phase Supervised $\hat{z}_t \rightarrow z^*$ (MSE)",
            GRAY_DARK,
            "#f8fafc",
            False,
        ),
        (
            2.68,
            "LSTM Only",
            r"History $s_{\leq t}$",
            "End-to-End 256-Unit Recurrent RL",
            C_MEM,
            "#f0fdfa",
            False,
        ),
        (
            1.46,
            "PointNet Only",
            r"64 XYZ + $s_t$",
            "Resampled Cloud → PointNet64 → MLP",
            C_SHAPE,
            "#fff7ed",
            False,
        ),
        (
            0.18,
            "PointNet + LSTM",
            r"64 XYZ + $s_{\leq t}$",
            "PointNet64 + LSTM + Asym. Critic & Curric.",
            C_OURS,
            "#eef2ff",
            True,
        ),
    ]
    for y, name, inp, arch, col, row_bg, is_ours in rows:
        bh = 0.88 if is_ours else 0.78
        if is_ours:
            hl = mpatches.FancyBboxPatch(
                (0.0, y - 0.06),
                10.15,
                bh + 0.12,
                boxstyle="round,pad=0.05",
                facecolor="#eef2ff",
                edgecolor=C_OURS,
                lw=1.7,
            )
            ax1.add_patch(hl)
        pill = mpatches.FancyBboxPatch(
            (0.08, y), 2.25, bh, boxstyle="round,pad=0.07", facecolor=col, edgecolor="none"
        )
        ax1.add_patch(pill)
        ax1.text(
            1.20,
            y + bh / 2,
            name,
            ha="center",
            va="center",
            fontsize=8.8 if is_ours else 8.4,
            fontweight="bold",
            color="white",
        )

        b1 = mpatches.FancyBboxPatch(
            (2.62, y),
            2.05,
            bh,
            boxstyle="round,pad=0.07",
            facecolor="white",
            edgecolor="#cbd5e1",
            lw=1.0,
        )
        ax1.add_patch(b1)
        ax1.text(3.64, y + bh / 2, inp, ha="center", va="center", fontsize=8.3, color=INK)

        b2 = mpatches.FancyBboxPatch(
            (4.96, y),
            5.10,
            bh,
            boxstyle="round,pad=0.07",
            facecolor=row_bg,
            edgecolor=col,
            lw=1.5 if is_ours else 1.1,
        )
        ax1.add_patch(b2)
        ax1.text(
            7.51,
            y + bh / 2,
            arch,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=INK,
        )

        ax1.annotate(
            "",
            xy=(2.58, y + bh / 2),
            xytext=(2.36, y + bh / 2),
            arrowprops=dict(arrowstyle="->", color=SUB, lw=1.0),
        )
        ax1.annotate(
            "",
            xy=(4.92, y + bh / 2),
            xytext=(4.70, y + bh / 2),
            arrowprops=dict(arrowstyle="->", color=SUB, lw=1.0),
        )

    # Bottom: 34-Category Split & Training Pipeline Schematic
    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(0, 3.2)
    ax2.axis("off")
    ax2.set_title(
        "(b) Pre-Registered 34-Category Tool Taxonomy (Strict Train / Validation / Test Isolation)",
        fontsize=10.6,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=4,
    )

    boxes = [
        (
            0.05,
            "#0284c7",
            "#f0f9ff",
            "Training Bank (12 Families)",
            "K = 16 → 64 → 256 → 1,024\n+ Stretched 256 (reach >25.3 cm)\nbox, sphere, scoop, cross, prism…",
        ),
        (
            2.62,
            "#64748b",
            "#f8fafc",
            "Validation Split (16 Tools)",
            "200–207 (8 seen families)\n300–307 (8 hammer / hook)\nUsed for v3 encoder ablation",
        ),
        (
            5.15,
            C_OURS,
            "#eef2ff",
            "Confirmation Test (32 Tools)",
            "400–415 (16 seen families)\n500–507 (8 hammer / hook)\n600–607 (8 unseen fork)",
        ),
        (
            7.68,
            C_MEM,
            "#f0fdfa",
            "Out-of-Generator (40 + 8)",
            "16 novel heads (ring/rake/star…)\n12 branched (2-arm/side/loop)\n12 everyday tools + 8 controls",
        ),
    ]
    for bx, col, bg, head, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (bx, 0.15), 2.42, 2.65, boxstyle="round,pad=0.08", facecolor=bg, edgecolor=col, lw=1.4
        )
        ax2.add_patch(rect)
        ax2.text(bx + 0.12, 2.52, head, fontsize=8.2, fontweight="bold", color=col, va="top")
        ax2.text(bx + 0.12, 1.92, body, fontsize=7.6, color=INK, va="top", linespacing=1.28)

    fig.tight_layout(h_pad=0.8)
    save_svg(fig, "chart2_method_and_splits.svg")


# =============================================================================
# LEFT CHART 3: 2x2 Ablation & Mechanistic Memory Diagnostics
# =============================================================================
def chart3_ablation_and_memory():
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.20))
    (ax1, ax2), (ax3, ax4) = axes

    # (a) 4-Factor PointNet Ablation
    factors = [
        "128 vs. 64 pts",
        "Exact normals",
        "PointNet pool",
        "Cloud resample",
    ]
    deltas = [2.3, -11.7, 9.7, 14.4]
    ci_lo = [-5.9, -18.1, 3.8, 8.6]
    ci_hi = [10.3, -5.3, 16.0, 19.6]
    yf = np.arange(len(factors))
    cols = [GRAY_BAR, C_FAIL, C_GAIN, C_GAIN]
    tcols = [GRAY_DARK, C_FAIL, C_GAIN, C_GAIN]

    clean_ax(ax1, grid_axis="x", labelsize=8.5)
    ax1.axvspan(-29, 0, color="#fef2f2", alpha=0.65, zorder=0)
    ax1.axvspan(0, 31, color="#f0fdf4", alpha=0.65, zorder=0)
    ax1.axvline(0, color=INK, lw=1.1, zorder=2)
    ax1.barh(yf, deltas, 0.52, color=cols, zorder=3)
    err_lo = [d - lo for d, lo in zip(deltas, ci_lo)]
    err_hi = [hi - d for d, hi in zip(deltas, ci_hi)]
    ax1.errorbar(
        deltas,
        yf,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor=INK,
        elinewidth=1.3,
        capsize=3,
        zorder=4,
    )
    for i, d in enumerate(deltas):
        xpos = ci_hi[i] + 1.0 if d >= 0 else ci_lo[i] - 1.0
        ha = "left" if d >= 0 else "right"
        ax1.text(
            xpos,
            i,
            f"{d:+.1f} pp",
            va="center",
            ha=ha,
            fontsize=8.3,
            fontweight="bold",
            color=tcols[i],
        )
    ax1.set_yticks(yf, factors, fontsize=8.5)
    ax1.set_xlim(-29, 31)
    ax1.set_xlabel("Δ Unseen-Family Success (pp)", fontsize=8.3, color=SUB)
    ax1.set_title(
        "(a) 4-Factor PointNet Ablation", fontsize=9.8, fontweight="bold", color=INK, loc="left"
    )

    # (b) Input & Spatial Attribution Probes
    probes = [
        "Noise / 1-view",
        "Head only",
        "Shaft only",
        "Wrong cloud",
        "LSTM reset",
    ]
    d_ours = [-1.6, -0.5, -18.3, -75.4, -80.0]
    d_shape = [-2.3, -10.6, -37.3, -83.9, None]
    sev_cols = [C_GAIN, C_GAIN, C_WARN, C_FAIL, C_FAIL]
    yp = np.arange(len(probes))[::-1]

    clean_ax(ax2, grid_axis="x", labelsize=8.5)
    ax2.axvline(0, color=INK, lw=1.0)
    ax2.barh(yp, d_ours, 0.54, color=sev_cols, zorder=3, label="PointNet+LSTM")
    sx = [v for v in d_shape if v is not None]
    sy = [yy for yy, v in zip(yp, d_shape) if v is not None]
    ax2.scatter(
        sx, sy, s=46, facecolor="white", edgecolor=C_SHAPE, lw=1.9, zorder=5, label="PointNet"
    )
    for i, yy in enumerate(yp):
        val = d_ours[i]
        v_str = f"{val:.1f}" if abs(val) < 3 else f"{val:.0f}"
        xpos = min(val - 2.2, -4.0)
        if d_shape[i] is not None and d_shape[i] < val - 6:
            xpos = d_shape[i] - 2.4
            lbl = f"{v_str} ({d_shape[i]:.0f})"
        else:
            lbl = v_str
        ax2.text(
            xpos,
            yy,
            f"{lbl}",
            va="center",
            ha="right",
            fontsize=8.0,
            fontweight="bold",
            color=sev_cols[i],
        )
    ax2.set_yticks(yp, probes, fontsize=8.4)
    ax2.set_xlim(-115, 6)
    ax2.set_xlabel("Δ Held-Out Success (pp)", fontsize=8.3, color=SUB)
    ax2.set_title(
        "(b) Modality & Spatial Probes", fontsize=9.8, fontweight="bold", color=INK, loc="left"
    )
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.2)

    # (c) Recurrent Memory Horizon
    t_win = [0.02, 0.1, 0.2, 0.5, 1.0, 2.0]
    loss_both = [-80.0, -36.8, -11.4, -2.9, -1.0, -0.6]
    loss_mem = [-76.0, -55.3, -34.1, -11.5, -4.2, -1.5]
    clean_ax(ax3, grid_axis="y", labelsize=8.5)
    ax3.axvspan(0.48, 2.1, color="#dcfce7", alpha=0.55, zorder=0)
    ax3.axhline(0, color=INK, lw=0.8, ls="--")
    ax3.plot(
        t_win, loss_both, "-o", color=C_OURS, lw=2.3, markersize=5.2, label="PointNet+LSTM (~0.5 s)"
    )
    ax3.plot(t_win, loss_mem, "-s", color=C_MEM, lw=2.2, markersize=5.0, label="LSTM Only (1–2 s)")
    ax3.set_xlim(-0.05, 2.1)
    ax3.set_ylim(-86, 6)
    ax3.set_xlabel("Retained Window (s)", fontsize=8.3, color=SUB)
    ax3.set_ylabel("Δ Success (pp)", fontsize=8.3, color=SUB)
    ax3.set_title(
        "(c) Recurrent Horizon Ablation", fontsize=9.8, fontweight="bold", color=INK, loc="left"
    )
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)

    # (d) Shared-Posture Length Identifiability
    times = [0.0, 0.6, 1.0, 2.0, 4.0]
    r2_v6_hid = [0.67, 0.92, 0.92, 0.87, 0.85]
    r2_v8_hid = [-0.02, 0.29, 0.71, 0.76, 0.81]
    r2_v8_obs = [-0.02, 0.51, 0.72, 0.75, 0.83]
    clean_ax(ax4, grid_axis="y", labelsize=8.5)
    ax4.plot(
        times,
        r2_v6_hid,
        "--^",
        color=MUTED,
        lw=1.4,
        markersize=4.5,
        label="Normal reset (t=0: 0.67)",
    )
    ax4.plot(
        times, r2_v8_hid, "-o", color=C_MEM, lw=2.4, markersize=5.2, label=r"Shared: LSTM $h_t$"
    )
    ax4.plot(
        times, r2_v8_obs, ":d", color=INK, lw=1.8, markersize=4.8, label=r"Shared: state $s_t$"
    )
    ax4.scatter([0.0], [-0.02], s=65, color=C_FAIL, zorder=6)
    ax4.scatter([1.0], [0.71], s=75, color=C_GAIN, zorder=6)
    ax4.set_ylim(-0.12, 1.05)
    ax4.set_xlabel("Episode Time (s)", fontsize=8.3, color=SUB)
    ax4.set_ylabel("Length R² (200 tools)", fontsize=8.3, color=SUB)
    ax4.set_title(
        "(d) Shared-Posture Length R²", fontsize=9.8, fontweight="bold", color=INK, loc="left"
    )
    ax4.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.1)

    fig.tight_layout(w_pad=1.1, h_pad=1.1)
    save_svg(fig, "chart3_ablation_and_memory.svg")


# =============================================================================
# RIGHT CHART 4: Flagship 3-Panel Experimental Results (Unseen & Novel Tools)
# =============================================================================
def chart4_main_results():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.6, 4.05), gridspec_kw={"width_ratios": [0.95, 1.05, 1.25]}
    )

    # (a) Policy Ranking & Scale Crossover (16 vs 256 tools, all 48 test tools)
    clean_ax(ax1, grid_axis="y", labelsize=9.2)
    arms = [
        ("PointNet + LSTM", [59.0, 76.0], [3.8, 4.2], C_OURS, 80.5, 2.8),
        ("PointNet Only", [41.3, 75.8], [2.5, 5.8], C_SHAPE, 72.0, 3.4),
        ("LSTM Only", [41.7, 61.0], [11.4, 9.1], C_MEM, 59.5, 2.4),
    ]
    for idx, (lbl, vals, sds, col, y_lbl, lw) in enumerate(arms):
        xp = np.array([0.0, 1.0]) + (idx - 1) * 0.022
        ax1.errorbar(
            xp,
            vals,
            sds,
            color=col,
            lw=lw,
            marker="o",
            markersize=8.2,
            markeredgecolor="white",
            markeredgewidth=1.3,
            capsize=3,
            label=lbl,
            zorder=4 + idx,
        )
        ax1.text(
            1.07, y_lbl, f"{vals[1]:.1f}%", va="center", fontsize=9.2, fontweight="bold", color=col
        )
    # Also mark 16-tool Blind (15.9% est / 18.1% ho) & RMA-XYZ (38.6% ho+uf) reference dots at x=0
    ax1.scatter([0.0, 0.0], [38.6, 15.8], s=48, color=GRAY_DARK, zorder=3)
    ax1.text(0.06, 35.0, "RMA-XYZ (38.6%)", va="center", fontsize=7.6, color=GRAY_DARK)
    ax1.text(0.06, 16.2, "Blind MLP (15.8%)", va="center", fontsize=7.6, color=GRAY_DARK)
    ax1.text(
        -0.07, 59.0, "59.0%", ha="right", va="center", fontsize=8.9, fontweight="bold", color=C_OURS
    )
    ax1.text(
        -0.07,
        41.5,
        "41.3–41.7%",
        ha="right",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=GRAY_DARK,
    )
    ax1.annotate(
        "PointNet +34.5 pp\ncatches joint model",
        xy=(0.96, 75.5),
        xytext=(-0.05, 90.5),
        arrowprops=dict(arrowstyle="->", color=C_SHAPE, lw=1.7),
        fontsize=8.2,
        fontweight="bold",
        color=C_SHAPE,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7ed", edgecolor=C_SHAPE, lw=1.0),
    )
    ax1.set_xlim(-0.44, 1.38)
    ax1.set_ylim(10, 106)
    ax1.set_xticks(
        [0, 1], ["16 Train Tools\n(10 seeds)", "256 Train Tools\n(3 seeds)"], fontsize=8.8
    )
    ax1.set_ylabel("48-Tool Test Success (%)", fontsize=9.2, color=SUB)
    ax1.set_title(
        "(a) Modality Ranking & Scale Crossover",
        fontsize=10.4,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5)

    # (b) Cumulative Progression to 89.4% (+ Out-of-range reach rescue)
    stages = [
        "16 tools\n(v4)",
        "64 tools\n(v5)",
        "256 tools\n(natural)",
        "256 tools\n(stretched)",
        "+ Asym. AC\n& Curric. (v10)",
    ]
    all48 = [59.0, 78.0, 76.0, 82.1, 89.4]
    sds = [3.8, 7.7, 4.2, 3.8, 1.7]
    oor14 = [30.8, 62.8, 58.6, 73.3, 81.6]
    x2 = np.arange(len(stages))
    w = 0.37

    clean_ax(ax2, grid_axis="y", labelsize=9.2)
    c_all = [GRAY_BAR, C_OURS_LT, C_OURS_LT, "#6366f1", C_OURS]
    c_oor = ["#fca5a5", "#cbd5e1", "#cbd5e1", "#86efac", C_GAIN]
    bars = ax2.bar(x2 - w / 2, all48, w, color=c_all, zorder=3, label="All 48 unseen tools")
    bars[-1].set_edgecolor("#1e1b4b")
    bars[-1].set_linewidth(1.5)
    ax2.errorbar(
        x2 - w / 2, all48, sds, fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.5, zorder=4
    )
    ax2.bar(x2 + w / 2, oor14, w, color=c_oor, zorder=3, label="14 extended-reach tools")

    for i, (a, sd, o) in enumerate(zip(all48, sds, oor14)):
        fa = C_OURS if i == 4 else (GRAY_DARK if i == 0 else INK)
        fo = C_GAIN if i == 4 else (C_FAIL if i == 0 else GRAY_DARK)
        ax2.text(
            i - w / 2,
            a + sd + 1.8,
            f"{a:.1f}%" if i == 4 else f"{a:.0f}%",
            ha="center",
            fontsize=9.1 if i == 4 else 8.0,
            fontweight="bold",
            color=fa,
        )
        if i in (0, 3, 4):
            ax2.text(
                i + w / 2,
                o + 1.8,
                f"{o:.0f}%",
                ha="center",
                fontsize=8.3,
                fontweight="bold",
                color=fo,
            )

    ax2.annotate(
        "+30.4 pp total (89.4%)",
        xy=(4 - w / 2, 97.5),
        xytext=(0.15, 99.5),
        arrowprops=dict(arrowstyle="->", color=C_GAIN, lw=1.9, connectionstyle="arc3,rad=-0.09"),
        fontsize=8.6,
        fontweight="bold",
        color=C_GAIN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#dcfce7", edgecolor=C_GAIN, lw=1.0),
    )
    ax2.set_xticks(x2, stages, fontsize=8.0)
    ax2.get_xticklabels()[-1].set_fontweight("bold")
    ax2.get_xticklabels()[-1].set_color(C_OURS)
    ax2.set_ylim(0, 114)
    ax2.set_title(
        "(b) Progression Across 48 Unseen Tools",
        fontsize=10.4,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5)

    # (c) Zero-Shot Transfer to 40 Out-of-Generator & Everyday Tools (v12)
    groups = [
        "Control\n(n = 8)",
        "Novel Heads\n(n = 16)",
        "Branched\n(n = 12)",
        "Everyday\n(n = 12)",
        "All Out-of-Gen.\n(n = 40)",
    ]
    b_best = [92.7, 83.7, 89.3, 89.3, 87.1]
    b_str = [86.3, 76.6, 78.1, 79.7, 78.0]
    b_shp = [87.7, 74.1, 67.4, 80.5, 74.0]
    b_mem = [68.2, 54.7, 67.8, 63.9, 61.4]
    x3 = np.arange(len(groups))

    clean_ax(ax3, grid_axis="y", labelsize=9.2)
    ax3.axvspan(3.52, 4.48, color="#eef2ff", zorder=0)
    g_cols = [GRAY_BAR, C_OURS_LT, C_OURS_LT, C_OURS_LT, C_OURS]
    gbars = ax3.bar(x3, b_best, 0.52, color=g_cols, zorder=3, label="PointNet + LSTM + v10 (87.1%)")
    gbars[-1].set_edgecolor("#1e1b4b")
    gbars[-1].set_linewidth(1.5)

    ax3.plot(
        x3,
        b_str,
        "--o",
        color="#64748b",
        lw=1.5,
        markersize=5.2,
        zorder=4,
        label="Stretched 256 pre-v10 (78.0%)",
    )
    ax3.plot(
        x3,
        b_shp,
        "-D",
        color=C_SHAPE,
        lw=2.0,
        markersize=6.0,
        markeredgecolor="white",
        zorder=5,
        label="PointNet Only (74.0%; 44.7% 2-arm)",
    )
    ax3.plot(
        x3,
        b_mem,
        "-s",
        color=C_MEM,
        lw=2.0,
        markersize=5.8,
        markeredgecolor="white",
        zorder=5,
        label="LSTM Only (61.4%)",
    )

    for i, val in enumerate(b_best):
        col = C_OURS if i >= 1 else GRAY_DARK
        ax3.text(
            i,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            fontsize=9.4 if i == 4 else 8.6,
            fontweight="bold",
            color=col,
        )

    ax3.set_xticks(x3, groups, fontsize=8.1)
    ax3.get_xticklabels()[-1].set_fontweight("bold")
    ax3.get_xticklabels()[-1].set_color(C_OURS)
    ax3.set_ylim(35, 108)
    ax3.set_title(
        "(c) Zero-Shot Out-of-Generator Transfer (v12)",
        fontsize=10.4,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)

    fig.tight_layout(w_pad=1.2)
    save_svg(fig, "chart4_main_results.svg")


# =============================================================================
# RIGHT CHART 5: Unobserved Objects, 2x2 Randomization & Complex Trajectories
# =============================================================================
def chart5_generalization_results():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.6, 3.85), gridspec_kw={"width_ratios": [0.98, 1.08, 1.18]}
    )

    # (a) Zero-Shot Unobserved Object Probes on v10 Best (Δ pp from 89.4% nominal)
    obj_names = [
        "300 g mass",
        "4 cm disk",
        "Hexagon",
        "Square",
        "50 g mass",
        "Rect. 2:1",
        "μ = 1.5",
        "μ = 0.4",
        "2 cm disk",
    ]
    obj_delta = [4.0, 1.7, -1.7, -3.9, -4.2, -5.4, -6.5, -10.7, -26.1]
    yo = np.arange(len(obj_names))[::-1]
    ocols = [C_GAIN if v >= -2.0 else (C_WARN if v > -9.0 else C_FAIL) for v in obj_delta]

    clean_ax(ax1, grid_axis="x", labelsize=8.6)
    ax1.axvline(0, color=INK, lw=1.0)
    ax1.barh(yo, obj_delta, 0.58, color=ocols, zorder=3)
    for yy, val, col in zip(yo, obj_delta, ocols):
        xpos = val + 0.8 if val >= 0 else val - 0.8
        ha = "left" if val >= 0 else "right"
        ax1.text(
            xpos,
            yy,
            f"{val:+.1f} pp",
            va="center",
            ha=ha,
            fontsize=8.0,
            fontweight="bold",
            color=col,
        )
    ax1.set_yticks(yo, obj_names, fontsize=8.3)
    ax1.set_xlim(-35, 11)
    ax1.set_xlabel("Δ Success vs. Nominal Disk (pp)", fontsize=8.6, color=SUB)
    ax1.set_title(
        "(a) Zero-Shot Object Probes (v11)",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )

    # (b) 5-Seed 2x2 Object Randomization vs. Recurrence (v15)
    conds = [
        "2 cm Disk\n(Min Radius)",
        "Size & Physics\n(6 Probes)",
        "Unseen Shapes\n(Box / Hex)",
        "Nominal\n3 cm Disk",
    ]
    one_nomem = [61.4, 78.7, 80.4, 84.8]
    var_nomem = [68.1, 83.5, 84.3, 89.9]
    one_mem = [62.4, 81.7, 85.2, 89.0]
    var_mem = [64.7, 81.1, 82.6, 87.9]
    y1 = np.arange(len(conds))

    clean_ax(ax2, grid_axis="x", labelsize=8.6)
    for i in range(len(conds)):
        yn = y1[i] + 0.16
        ax2.plot([one_nomem[i], var_nomem[i]], [yn, yn], "-", color=C_SHAPE, lw=3.0, zorder=3)
        ax2.scatter(
            [one_nomem[i]], [yn], s=52, facecolor="white", edgecolor=C_SHAPE, lw=2.0, zorder=4
        )
        ax2.scatter([var_nomem[i]], [yn], s=72, color=C_SHAPE, zorder=5)
        gain = var_nomem[i] - one_nomem[i]
        ax2.text(
            var_nomem[i] + 1.0,
            yn,
            f"+{gain:.1f} pp ({var_nomem[i]:.0f}%)",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=C_SHAPE,
        )

        ym = y1[i] - 0.16
        ax2.plot([one_mem[i], var_mem[i]], [ym, ym], "--", color=C_OURS, lw=1.9, zorder=3)
        ax2.scatter([one_mem[i]], [ym], s=58, facecolor="white", edgecolor=C_OURS, lw=1.9, zorder=4)
        ax2.scatter([var_mem[i]], [ym], s=48, color=C_OURS_LT, zorder=4)
        dm = var_mem[i] - one_mem[i]
        ax2.text(
            max(one_mem[i], var_mem[i]) + 1.0,
            ym,
            f"{one_mem[i]:.0f}% ({dm:+.1f})",
            va="center",
            fontsize=7.8,
            color=C_OURS,
        )

    ax2.plot([], [], "-o", color=C_SHAPE, lw=2.6, label="PointNet: 1 Disk (open) → Varied (solid)")
    ax2.plot([], [], "--o", color=C_OURS, lw=1.9, label="PointNet+LSTM: 1 Disk → Varied")
    ax2.set_yticks(y1, conds, fontsize=8.3)
    ax2.set_xlim(52, 111)
    ax2.set_ylim(-0.48, 4.18)
    ax2.set_xlabel("Success Rate (%, 48 tools)", fontsize=8.6, color=SUB)
    ax2.set_title(
        "(b) Object DR vs. Recurrence (v15)",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.0)

    # (c) Omnidirectional & Multi-Bend Trajectories (v14 & v16)
    kinds = [
        "Nominal\nForward",
        "Extended\n18–22 cm",
        "Unseen\nS-Curve",
        "High-Curv.\nBend",
        "Lateral\n45°",
        "Orthogonal\n90°",
    ]
    fwd_only = [89.4, 78.4, 85.0, 79.9, 55.6, 0.1]
    var_path = [86.0, 80.3, 84.4, 88.1, 92.3, 66.5]
    x3 = np.arange(len(kinds))
    w3 = 0.37

    clean_ax(ax3, grid_axis="y", labelsize=8.6)
    ax3.axvspan(3.52, 5.48, color="#f0fdf4", alpha=0.62, zorder=0)
    c_before = [GRAY_BAR, GRAY_BAR, GRAY_BAR, GRAY_BAR, "#fca5a5", C_FAIL]
    c_after = [GRAY_DARK, GRAY_DARK, C_OURS_LT, C_GAIN, C_GAIN, C_GAIN]
    ax3.bar(
        x3 - w3 / 2, fwd_only, w3, color=c_before, zorder=3, label="Forward-only training (v10)"
    )
    ax3.bar(
        x3 + w3 / 2, var_path, w3, color=c_after, zorder=3, label="Multi-directional training (v16)"
    )

    for i, (f0, vp) in enumerate(zip(fwd_only, var_path)):
        fc0 = C_FAIL if i >= 4 else GRAY_DARK
        fc1 = C_GAIN if i >= 3 else INK
        ax3.text(
            i - w3 / 2,
            f0 + 1.8,
            f"{f0:.0f}%",
            ha="center",
            fontsize=8.0 if i >= 4 else 7.4,
            fontweight="bold",
            color=fc0,
        )
        ax3.text(
            i + w3 / 2,
            vp + 1.8,
            f"{vp:.0f}%",
            ha="center",
            fontsize=8.5 if i >= 4 else 7.6,
            fontweight="bold",
            color=fc1,
        )

    ax3.text(
        4 + w3 / 2, 101.5, "+36.7 pp", ha="center", fontsize=8.2, fontweight="bold", color=C_GAIN
    )
    ax3.annotate(
        "+66.5 pp",
        xy=(5 + w3 / 2, 72.0),
        xytext=(5.02, 92.0),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_GAIN, lw=1.7),
        fontsize=8.6,
        fontweight="bold",
        color=C_GAIN,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#dcfce7", edgecolor=C_GAIN, lw=1.0),
    )
    ax3.set_xticks(x3, kinds, fontsize=7.9)
    ax3.set_ylim(0, 113)
    ax3.set_title(
        "(c) Omnidirectional & Curved Paths (v14, v16)",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=6,
    )
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.2)

    fig.tight_layout(w_pad=1.15)
    save_svg(fig, "chart5_generalization_results.svg")


# =============================================================================
# RIGHT CHART 6: Dedicated Failure Modes, Bottlenecks & Sim-Fidelity Diagnostics
# =============================================================================
def chart6_failures_and_limitations():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.6, 3.55), gridspec_kw={"width_ratios": [1.10, 1.18, 0.92]}
    )

    # (a) Episode Failure-Mode Decomposition (48 Test Tools, % of all episodes; README v9 & v10)
    modes = [
        "Unstable finish",
        "Missed ckpt / short",
        "Excursion > 3.5 cm",
        "Excursion 2.5–3.5 cm",
        "Near-miss (≤ 3.0 cm)",
    ]
    f_v5 = [1.3, 2.8, 2.9, 4.4, 6.5]  # 17.9% total failures
    f_v10 = [0.6, 1.8, 1.9, 2.4, 3.9]  # 10.6% total failures
    ym = np.arange(len(modes))
    h = 0.36

    clean_ax(ax1, grid_axis="x", labelsize=8.5)
    ax1.barh(ym + h / 2, f_v5, h, color=GRAY_BAR, label="Pre-v10 Stretched (17.9% fail)", zorder=3)
    ax1.barh(
        ym - h / 2,
        f_v10,
        h,
        color=C_FAIL,
        alpha=0.85,
        label="v10 Best (10.6% fail; 37% near-miss)",
        zorder=3,
    )
    ax1.scatter(
        [12.8],
        [1],
        s=58,
        facecolor="white",
        edgecolor=C_SHAPE,
        lw=2.0,
        zorder=5,
        label="PointNet Only stall (12.8%)",
    )

    for i, (v0, v1) in enumerate(zip(f_v5, f_v10)):
        ax1.text(v0 + 0.25, i + h / 2, f"{v0:.1f}%", va="center", fontsize=7.6, color=GRAY_DARK)
        ax1.text(
            v1 + 0.25,
            i - h / 2,
            f"{v1:.1f}%",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=C_FAIL,
        )
    ax1.text(
        12.8 - 0.5, 1.32, "12.8% stall", ha="right", fontsize=7.6, fontweight="bold", color=C_SHAPE
    )

    ax1.set_yticks(ym, modes, fontsize=8.2)
    ax1.set_xlim(0, 15.2)
    ax1.set_xlabel("Share of All Evaluation Episodes (%)", fontsize=8.5, color=SUB)
    ax1.set_title(
        "(a) Residual Failure Decomposition",
        fontsize=10.1,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=5,
    )
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.0)

    # (b) Primary Open Performance Bottlenecks vs 89.4% Nominal Benchmark
    cases = [
        "2 cm small disk (v11)",
        "Orthogonal 90° path (v16)",
        "Joint obj.+path DR (1k it.)",
        "Multi-prong rakes (v12)",
        "Hoe & squeegee (v12)",
        "Low friction μ=0.4 (v11)",
    ]
    rates = [63.3, 66.5, 66.7, 68.9, 73.0, 78.7]
    yc = np.arange(len(cases))
    bcols = [C_FAIL if r < 70.0 else C_WARN for r in rates]

    clean_ax(ax2, grid_axis="x", labelsize=8.5)
    ax2.barh(
        yc,
        [89.4 - r for r in rates],
        0.56,
        left=rates,
        color="#fee2e2",
        edgecolor="none",
        zorder=2,
    )
    ax2.barh(yc, rates, 0.56, color=bcols, alpha=0.90, zorder=3)
    ax2.axvline(89.4, color=C_OURS, lw=1.6, ls="--", zorder=4)
    ax2.text(
        89.4,
        5.58,
        "Nominal: 89.4%",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=C_OURS,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#eef2ff", edgecolor=C_OURS, lw=0.9),
        zorder=6,
    )
    for i, (r, col) in enumerate(zip(rates, bcols)):
        gap = r - 89.4
        ax2.text(
            r - 2.2,
            i,
            f"{r:.1f}%",
            va="center",
            ha="right",
            fontsize=8.0,
            fontweight="bold",
            color="white",
            zorder=5,
        )
        ax2.text(
            91.2,
            i,
            f"{gap:.1f} pp",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold",
            color=col,
            zorder=5,
        )
    ax2.set_yticks(yc, cases, fontsize=8.1)
    ax2.set_xlim(0, 114)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.55, 5.98)
    ax2.set_xlabel("Success Rate vs. 89.4% Nominal (%)", fontsize=8.5, color=SUB)
    ax2.set_title(
        "(b) Worst-Case Open Bottlenecks",
        fontsize=10.1,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=5,
    )

    # (c) Native MuJoCo vs MuJoCo Warp Contact-Fidelity Audit (312 Scripted Pushes across v2, v4, v12)
    # v2: 64/72 <=1cm (median 0.14cm); v4: 84/96 <=1cm (median 0.11cm); v12: 127/144 <=1cm (median 0.15cm)
    # Total: 275 / 312 (88.1%) <= 1.0 cm; 37 / 312 (11.9%) > 1.0 cm due to Warp 1-contact cap!
    sets = [
        "v2 Tools\n(n = 72)",
        "v4 Confirm.\n(n = 96)",
        "v12 Novel\n(n = 144)",
        "All 104 Tools\n(n = 312)",
    ]
    within_1cm = [100 * 64 / 72, 100 * 84 / 96, 100 * 127 / 144, 100 * 275 / 312]
    over_1cm = [100 - v for v in within_1cm]
    xs = np.arange(len(sets))

    clean_ax(ax3, grid_axis="y", labelsize=8.5)
    ax3.bar(
        xs, within_1cm, 0.52, color="#cbd5e1", label="Drift ≤ 1.0 cm (median 0.13 cm)", zorder=3
    )
    ax3.bar(
        xs,
        over_1cm,
        0.52,
        bottom=within_1cm,
        color=C_WARN,
        label="Drift > 1.0 cm (Warp 1-contact cap)",
        zorder=3,
    )
    for i, (w1, o1) in enumerate(zip(within_1cm, over_1cm)):
        ax3.text(
            i,
            w1 / 2,
            f"{w1:.0f}%",
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=INK,
        )
        ax3.text(
            i,
            w1 + o1 + 1.8,
            f"{o1:.1f}%",
            ha="center",
            fontsize=7.9,
            fontweight="bold",
            color=C_WARN,
        )
    ax3.set_xticks(xs, sets, fontsize=7.8)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Scripted Pushes (%)", fontsize=8.5, color=SUB)
    ax3.set_title(
        "(c) Native vs. Warp Physics Audit",
        fontsize=10.1,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=5,
    )
    ax3.legend(loc="lower center", frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.9)

    fig.tight_layout(w_pad=1.15)
    save_svg(fig, "chart6_failures_and_limitations.svg")


def main():
    chart1_task_corridor()
    chart2_method_and_splits()
    chart3_ablation_and_memory()
    chart4_main_results()
    chart5_generalization_results()
    chart6_failures_and_limitations()


if __name__ == "__main__":
    main()

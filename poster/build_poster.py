"""Compile the print-ready ISO A0 Portrait (841 x 1189 mm) vector PDF poster.

Uses PyCairo + PangoCairo + Librsvg so that all typography and all matplotlib SVG
charts remain 100% crisp vector paths in the output PDF, while automatically
verifying that no card overflows its allocated vertical space.

Run with:
    python3 -E poster/build_poster.py
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
gi.require_version("Rsvg", "2.0")
from gi.repository import Pango, PangoCairo, Rsvg  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CHARTS = HERE / "assets" / "charts"
TOOLS = HERE / "assets" / "tools"
OUT_PDF = HERE / "geometry-aware-pushing-poster.pdf"

# Exact ISO A0 Portrait in PostScript points (1 inch = 72 pt = 25.4 mm)
MM_TO_PT = 72.0 / 25.4
PAGE_W = 841.0 * MM_TO_PT  # 2383.94 pt
PAGE_H = 1189.0 * MM_TO_PT  # 3370.39 pt

# Unified Semantic Color Palette (matches generate_charts.py)
C_OURS = "#4338ca"  # Indigo: Joint Shape + History (PointNet + LSTM)
C_SHAPE = "#ea580c"  # Orange: Shape-Only (PointNet64-XYZ)
C_MEM = "#0d9488"  # Teal: History-Only (LSTM)
C_SCALE = "#0284c7"  # Deep Sky: Distribution Scaling
C_GAIN = "#15803d"  # Emerald: Significant Gain / Robust
C_FAIL = "#dc2626"  # Crimson: Significant Degradation / Failure

AMP_RE = re.compile(r"&(?!amp;|lt;|gt;|quot;|apos;|#)")


def safe_markup(text: str) -> str:
    return AMP_RE.sub("&amp;", text)


def hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def measure_pango(
    markup: str, width: float, font: str, line_spacing: float = 1.16
) -> tuple[float, float]:
    markup = safe_markup(markup)
    dummy = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    dctx = cairo.Context(dummy)
    layout = PangoCairo.create_layout(dctx)
    PangoCairo.context_set_resolution(layout.get_context(), 72.0)
    layout.context_changed()
    layout.set_font_description(Pango.FontDescription(font))
    layout.set_width(int(width * Pango.SCALE))
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_line_spacing(line_spacing)
    layout.set_markup(markup, -1)
    _, logical = layout.get_pixel_extents()
    return float(logical.width), float(logical.height)


def draw_pango(
    ctx: cairo.Context,
    markup: str,
    x: float,
    y: float,
    width: float,
    font: str = "Fira Sans 18",
    color: str = "#0f172a",
    line_spacing: float = 1.16,
    align: Pango.Alignment = Pango.Alignment.LEFT,
) -> float:
    """Render Pango markup and return the rendered block height in points."""
    markup = safe_markup(markup)
    ctx.save()
    ctx.translate(x, y)
    ctx.set_source_rgb(*hex_rgb(color))
    layout = PangoCairo.create_layout(ctx)
    pctx = layout.get_context()
    PangoCairo.context_set_resolution(pctx, 72.0)
    layout.context_changed()
    layout.set_font_description(Pango.FontDescription(font))
    layout.set_width(int(width * Pango.SCALE))
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_alignment(align)
    layout.set_line_spacing(line_spacing)
    layout.set_markup(markup, -1)
    PangoCairo.show_layout(ctx, layout)
    _, logical = layout.get_pixel_extents()
    ctx.restore()
    return float(logical.height)


def draw_svg(
    ctx: cairo.Context, svg_path: Path, x: float, y: float, max_w: float, max_h: float
) -> float:
    """Render a vector SVG fitted proportionally within (max_w, max_h); return actual height used."""
    handle = Rsvg.Handle.new_from_file(str(svg_path))
    ok, dim_w, dim_h = handle.get_intrinsic_size_in_pixels()
    if not ok or dim_w <= 0 or dim_h <= 0:
        vb_ok, _, _, log_rect = handle.get_geometry_for_element(None)
        dim_w = log_rect.width if vb_ok else max_w
        dim_h = log_rect.height if vb_ok else max_h
    scale = min(max_w / dim_w, max_h / dim_h)
    draw_w = dim_w * scale
    draw_h = dim_h * scale
    dx = x + (max_w - draw_w) / 2.0
    viewport = Rsvg.Rectangle()
    viewport.x = dx
    viewport.y = y
    viewport.width = draw_w
    viewport.height = draw_h
    handle.render_document(ctx, viewport)
    return draw_h


def draw_png(
    ctx: cairo.Context,
    png_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    radius: float = 10.0,
    cover: bool = False,
    border: str | None = "#e2e8f0",
    border_w: float = 1.4,
) -> None:
    surf = cairo.ImageSurface.create_from_png(str(png_path))
    iw, ih = surf.get_width(), surf.get_height()
    scale = max(w / iw, h / ih) if cover else min(w / iw, h / ih)
    sw, sh = iw * scale, ih * scale
    ox = x + (w - sw) / 2.0
    oy = y + (h - sh) / 2.0

    ctx.save()
    rounded_rect(ctx, x, y, w, h, radius)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill_preserve()
    ctx.clip()
    ctx.translate(ox, oy)
    ctx.scale(scale, scale)
    ctx.set_source_surface(surf, 0, 0)
    ctx.paint()
    ctx.restore()

    if border:
        ctx.save()
        rounded_rect(ctx, x, y, w, h, radius)
        ctx.set_source_rgb(*hex_rgb(border))
        ctx.set_line_width(border_w)
        ctx.stroke()
        ctx.restore()


def draw_card(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    num: str,
    title: str,
    accent: str,
    badge: str = "",
) -> float:
    """Draw a styled IROS/ICRA section card with a right-aligned quantitative summary pill."""
    ctx.save()
    rounded_rect(ctx, x + 3, y + 5, w, h, 16)
    ctx.set_source_rgba(15 / 255, 23 / 255, 42 / 255, 0.06)
    ctx.fill()
    ctx.restore()

    ctx.save()
    rounded_rect(ctx, x, y, w, h, 16)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill_preserve()
    ctx.set_source_rgb(*hex_rgb("#cbd5e1"))
    ctx.set_line_width(1.6)
    ctx.stroke()
    ctx.restore()

    band_h = 56.0
    ctx.save()
    rounded_rect(ctx, x, y, w, h, 16)
    ctx.clip()
    ctx.rectangle(x, y, w, band_h)
    r, g, b = hex_rgb(accent)
    ctx.set_source_rgba(r, g, b, 0.11)
    ctx.fill()
    ctx.move_to(x, y + band_h)
    ctx.line_to(x + w, y + band_h)
    ctx.set_source_rgba(r, g, b, 0.38)
    ctx.set_line_width(1.6)
    ctx.stroke()
    ctx.restore()

    pill_w, pill_h = 52.0, 34.0
    px, py = x + 16.0, y + (band_h - pill_h) / 2.0
    ctx.save()
    rounded_rect(ctx, px, py, pill_w, pill_h, 9)
    ctx.set_source_rgb(*hex_rgb(accent))
    ctx.fill()
    ctx.restore()
    draw_pango(
        ctx,
        f"<b>{num}</b>",
        px,
        py + 4.5,
        pill_w,
        font="Fira Sans Bold 18",
        color="#ffffff",
        align=Pango.Alignment.CENTER,
    )

    badge_reserve = 0.0
    if badge:
        bw_text, _ = measure_pango(f"<b>{badge}</b>", 420.0, "Fira Sans Bold 15.2")
        bw = bw_text + 26.0
        bh = 32.0
        bx = x + w - 16.0 - bw
        by = y + (band_h - bh) / 2.0
        ctx.save()
        rounded_rect(ctx, bx, by, bw, bh, 16)
        ctx.set_source_rgb(*hex_rgb(accent))
        ctx.fill()
        ctx.restore()
        draw_pango(
            ctx,
            f"<b>{badge}</b>",
            bx,
            by + 5.5,
            bw,
            font="Fira Sans Bold 15.2",
            color="#ffffff",
            align=Pango.Alignment.CENTER,
        )
        badge_reserve = bw + 20.0

    draw_pango(
        ctx,
        f"<b>{title}</b>",
        px + pill_w + 13.0,
        y + 13.5,
        w - (pill_w + 46.0 + badge_reserve),
        font="Fira Sans Bold 22.0",
        color="#0f172a",
    )
    return y + band_h + 14.0


def draw_callout(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    markup: str,
    accent: str = C_OURS,
    bg: str = "#f8fafc",
    font: str = "Fira Sans 17.2",
) -> float:
    """Draw a left-accented callout box sized dynamically to its text; return total height."""
    pad_x, pad_y = 16.0, 10.0
    _, th = measure_pango(markup, w - 2 * pad_x - 6.0, font, line_spacing=1.14)
    box_h = th + 2 * pad_y

    ctx.save()
    rounded_rect(ctx, x, y, w, box_h, 10)
    ctx.set_source_rgb(*hex_rgb(bg))
    ctx.fill_preserve()
    r, g, b = hex_rgb(accent)
    ctx.set_source_rgba(r, g, b, 0.38)
    ctx.set_line_width(1.3)
    ctx.stroke()

    rounded_rect(ctx, x, y, w, box_h, 10)
    ctx.clip()
    ctx.rectangle(x, y, 7.0, box_h)
    ctx.set_source_rgb(r, g, b)
    ctx.fill()
    ctx.restore()

    draw_pango(
        ctx,
        markup,
        x + pad_x + 4.0,
        y + pad_y,
        w - 2 * pad_x - 6.0,
        font=font,
        color="#0f172a",
        line_spacing=1.14,
    )
    return box_h


def draw_bullets(
    ctx: cairo.Context,
    items: list[str],
    x: float,
    y: float,
    w: float,
    accent: str,
    font: str = "Fira Sans 17.5",
    gap: float = 8.5,
) -> float:
    cy = y
    for item in items:
        ctx.save()
        ctx.arc(x + 7.0, cy + 11.5, 4.4, 0, 2 * math.pi)
        ctx.set_source_rgb(*hex_rgb(accent))
        ctx.fill()
        ctx.restore()
        h = draw_pango(
            ctx, item, x + 21.0, cy, w - 21.0, font=font, color="#1e293b", line_spacing=1.14
        )
        cy += h + gap
    return cy - y


def main() -> None:
    cfg = json.loads((HERE / "poster_config.json").read_text(encoding="utf-8"))
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    surface = cairo.PDFSurface(str(OUT_PDF), PAGE_W, PAGE_H)
    ctx = cairo.Context(surface)

    ctx.rectangle(0, 0, PAGE_W, PAGE_H)
    ctx.set_source_rgb(*hex_rgb("#f1f5f9"))
    ctx.fill()

    M = 54.0
    UW = PAGE_W - 2 * M
    G = 36.0
    CW = (UW - G) / 2.0

    # =========================================================================
    # HEADER BANNER (y = 0 .. 314)
    # =========================================================================
    HEADER_H = 314.0
    grad = cairo.LinearGradient(0, 0, PAGE_W, HEADER_H)
    grad.add_color_stop_rgb(0.0, *hex_rgb("#0f172a"))
    grad.add_color_stop_rgb(0.55, *hex_rgb("#1e293b"))
    grad.add_color_stop_rgb(1.0, *hex_rgb("#1e1b4b"))
    ctx.rectangle(0, 0, PAGE_W, HEADER_H)
    ctx.set_source(grad)
    ctx.fill()

    bar_colors = [C_OURS, C_SCALE, C_MEM, C_SHAPE, C_GAIN]
    seg_w = PAGE_W / len(bar_colors)
    for i, c in enumerate(bar_colors):
        ctx.rectangle(i * seg_w, HEADER_H - 7.0, seg_w + 1.0, 7.0)
        ctx.set_source_rgb(*hex_rgb(c))
        ctx.fill()

    hx = M
    hy = 24.0
    left_w = UW - 525.0
    hy += (
        draw_pango(
            ctx, f"<b>{cfg['badge']}</b>", hx, hy, left_w, font="Fira Sans Bold 18", color="#38bdf8"
        )
        + 6.0
    )
    hy += (
        draw_pango(
            ctx,
            f"<b>{cfg['title']}</b>",
            hx,
            hy,
            left_w,
            font="Fira Sans ExtraBold 48",
            color="#ffffff",
            line_spacing=1.05,
        )
        + 7.0
    )
    hy += (
        draw_pango(
            ctx, cfg["subtitle"], hx, hy, left_w, font="Fira Sans Medium 20.5", color="#cbd5e1"
        )
        + 13.0
    )
    hy += (
        draw_pango(
            ctx,
            f"<b>{cfg['authors']}</b>",
            hx,
            hy,
            left_w,
            font="Fira Sans SemiBold 21",
            color="#ffffff",
        )
        + 4.0
    )
    draw_pango(ctx, cfg["affiliation"], hx, hy, left_w, font="Fira Sans 18", color="#94a3b8")

    # Right header card
    rc_w, rc_h = 495.0, 258.0
    rc_x, rc_y = PAGE_W - M - rc_w, 24.0
    ctx.save()
    rounded_rect(ctx, rc_x, rc_y, rc_w, rc_h, 14)
    ctx.set_source_rgba(1, 1, 1, 0.08)
    ctx.fill_preserve()
    ctx.set_source_rgba(1, 1, 1, 0.22)
    ctx.set_line_width(1.3)
    ctx.stroke()
    ctx.restore()

    ry = rc_y + 12.0
    ry += (
        draw_pango(
            ctx,
            "<b>SOURCE CODE &amp; SUPPLEMENTARY MATERIAL</b>",
            rc_x + 18,
            ry,
            rc_w - 36,
            font="Fira Sans Bold 15.5",
            color="#38bdf8",
        )
        + 3.0
    )
    ry += (
        draw_pango(
            ctx,
            f"<tt><b>{cfg['repo_url']}</b></tt>",
            rc_x + 18,
            ry,
            rc_w - 36,
            font="Fira Mono Bold 16.5",
            color="#ffffff",
        )
        + 3.0
    )
    ry += (
        draw_pango(
            ctx,
            cfg["lecture_note"],
            rc_x + 18,
            ry,
            rc_w - 36,
            font="Fira Sans 14.3",
            color="#cbd5e1",
        )
        + 9.0
    )

    mini_tools = [
        (301, "Hook (301)"),
        (600, "Fork (600)"),
        (7500, "Two-Arm (7500)"),
        (7811, "Mug (7811)"),
    ]
    mt_w = (rc_w - 36 - 3 * 10) / 4.0
    mt_h = 104.0
    for idx, (seed, lbl) in enumerate(mini_tools):
        tx = rc_x + 18 + idx * (mt_w + 10)
        draw_png(
            ctx,
            TOOLS / f"tool_{seed}.png",
            tx,
            ry,
            mt_w,
            mt_h,
            radius=8,
            cover=True,
            border="#475569",
        )
        draw_pango(
            ctx,
            f"<b>{lbl}</b>",
            tx - 2,
            ry + mt_h + 3,
            mt_w + 4,
            font="Fira Sans SemiBold 13.0",
            color="#e2e8f0",
            align=Pango.Alignment.CENTER,
        )

    # =========================================================================
    # HERO SUMMARY STRIP (y = 330 .. 486) + GLOBAL COLOR LEGEND (y = 498 .. 536)
    # =========================================================================
    KPI_Y = 330.0
    KPI_H = 156.0
    kpis = [
        (
            C_OURS,
            "#eef2ff",
            "59.0% → 89.4%",
            "Unseen-Tool Generalization (+30.4 pp)",
            "Mean success across 48 held-out tools (including hammer, hook & fork families) via 256-tool scaling & asymmetric AC.",
        ),
        (
            C_SCALE,
            "#f0f9ff",
            "87.1% Zero-Shot",
            "Out-of-Generator Topologies (n = 40)",
            "Evaluated without retraining across novel contact heads (83.7%), branched/loop structures (89.3%), and everyday tools (89.3%).",
        ),
        (
            C_MEM,
            "#f0fdfa",
            "0.5–2.0 s Window",
            "Recurrent Horizon & Contact Identification",
            "Short-term dynamics filtering suffices; under uniform initial postures, ~1.0 s of contact identifies tool length (R² = 0.71).",
        ),
        (
            C_GAIN,
            "#f0fdf4",
            "0.1% → 66.5%",
            "Omnidirectional & Curved Trajectories",
            "85.0% zero-shot on double-bend S-curves; multi-directional path training resolves orthogonal 90° lateral pushing (+66.5 pp).",
        ),
    ]
    kpi_gap = 22.0
    kpi_w = (UW - 3 * kpi_gap) / 4.0
    for i, (col, tint, big, head, desc) in enumerate(kpis):
        kx = M + i * (kpi_w + kpi_gap)
        ctx.save()
        rounded_rect(ctx, kx, KPI_Y, kpi_w, KPI_H, 14)
        ctx.set_source_rgb(*hex_rgb(tint))
        ctx.fill_preserve()
        r, g, b = hex_rgb(col)
        ctx.set_source_rgba(r, g, b, 0.45)
        ctx.set_line_width(1.6)
        ctx.stroke()
        rounded_rect(ctx, kx, KPI_Y, kpi_w, KPI_H, 14)
        ctx.clip()
        ctx.rectangle(kx, KPI_Y, 9.0, KPI_H)
        ctx.set_source_rgb(r, g, b)
        ctx.fill()
        ctx.restore()

        ky = KPI_Y + 11.0
        ky += (
            draw_pango(
                ctx,
                f"<b>{big}</b>",
                kx + 21,
                ky,
                kpi_w - 32,
                font="Fira Sans ExtraBold 32",
                color=col,
            )
            + 2.0
        )
        ky += (
            draw_pango(
                ctx,
                f"<b>{head}</b>",
                kx + 21,
                ky,
                kpi_w - 32,
                font="Fira Sans Bold 17.5",
                color="#0f172a",
            )
            + 3.0
        )
        draw_pango(
            ctx,
            desc,
            kx + 21,
            ky,
            kpi_w - 32,
            font="Fira Sans 14.8",
            color="#334155",
            line_spacing=1.12,
        )

    # Global Color Encoding Bar
    LEG_Y = KPI_Y + KPI_H + 12.0
    LEG_H = 38.0
    ctx.save()
    rounded_rect(ctx, M, LEG_Y, UW, LEG_H, 10)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill_preserve()
    ctx.set_source_rgb(*hex_rgb("#cbd5e1"))
    ctx.set_line_width(1.3)
    ctx.stroke()
    ctx.restore()

    legend_items = [
        ("#4338ca", "PointNet + LSTM (Shape + History)"),
        ("#ea580c", "PointNet (Explicit Shape Only)"),
        ("#0d9488", "LSTM (Interaction History Only)"),
        ("#94a3b8", "Baseline / Prior Stage"),
        ("#16a34a", "Significant Gain / Robust"),
        ("#dc2626", "Significant Degradation"),
    ]
    lx = M + 20.0
    lx += measure_pango("<b>COLOR ENCODING:</b>", 300, "Fira Sans Bold 15.2")[0] + 18.0
    draw_pango(
        ctx,
        "<b>COLOR ENCODING:</b>",
        M + 20.0,
        LEG_Y + 9.5,
        250,
        font="Fira Sans Bold 15.2",
        color="#0f172a",
    )
    rem_w = (UW - (lx - M) - 16.0) / len(legend_items)
    for idx, (lcol, ltxt) in enumerate(legend_items):
        ix = lx + idx * rem_w
        ctx.save()
        rounded_rect(ctx, ix, LEG_Y + 11.0, 16.0, 16.0, 4)
        ctx.set_source_rgb(*hex_rgb(lcol))
        ctx.fill()
        ctx.restore()
        draw_pango(
            ctx,
            f"<b>{ltxt}</b>",
            ix + 22.0,
            LEG_Y + 10.0,
            rem_w - 24.0,
            font="Fira Sans SemiBold 14.4",
            color="#1e293b",
        )

    # =========================================================================
    # TWO-COLUMN BODY (y = 550 .. 3136, total = 2586 pt per column)
    # =========================================================================
    BODY_Y = LEG_Y + LEG_H + 14.0
    CARD_GAP = 21.0
    LX = M
    RX = M + CW + G
    PAD = 20.0
    IW = CW - 2 * PAD

    overflows: list[str] = []

    def check_fit(name: str, cursor_y: float, card_top: float, card_h: float) -> None:
        used = cursor_y - card_top
        print(f"Card {name}: used {used:.1f} / {card_h:.1f} pt ({card_h - used:.1f} pt spare)")
        if used > card_h - 10.0:
            overflows.append(f"{name} overflowed ({used:.1f} > {card_h:.1f})")

    # -------------------------------------------------------------------------
    # LEFT COLUMN — CARD 01 (820 pt)
    # -------------------------------------------------------------------------
    c1_y, c1_h = BODY_Y, 820.0
    cy = draw_card(
        ctx,
        LX,
        c1_y,
        CW,
        c1_h,
        "01",
        "Problem Formulation & Experimental Setup",
        C_OURS,
        badge="Single-Tool Baseline: 95.7%",
    )

    img_w, img_h = 340.0, 220.0
    draw_png(
        ctx, REPO / "assets" / "panda-scene.png", LX + PAD, cy, img_w, img_h, radius=10, cover=True
    )
    cap_h = draw_pango(
        ctx,
        "<i>Simulated 7-DoF Franka Panda with a rigidly mounted procedural tool pushing a 3 cm, 100 g cylinder in MuJoCo Warp (mjlab 1.6).</i>",
        LX + PAD,
        cy + img_h + 5.0,
        img_w,
        font="Fira Sans 14.2",
        color="#475569",
        line_spacing=1.12,
    )

    tx = LX + PAD + img_w + 20.0
    tw = IW - img_w - 20.0
    ty = cy
    ty += (
        draw_callout(
            ctx,
            tx,
            ty,
            tw,
            "<b>Research Question:</b> Does closed-loop planar pushing with <b>unseen end-effector geometries</b> require <span foreground='#ea580c'><b>explicit 3D shape conditioning</b></span>, <span foreground='#0d9488'><b>online adaptation from interaction history</b></span>, or <span foreground='#4338ca'><b>joint conditioning</b></span>?",
            accent=C_OURS,
            bg="#eef2ff",
            font="Fira Sans 17.2",
        )
        + 10.0
    )
    ty += draw_bullets(
        ctx,
        [
            "<b>Contact Coupling:</b> Varying the <i>effector</i> alters moment arms (3.5–31 cm), multi-point contact faces, and concave cavities under non-prehensile sliding.",
            "<b>Control &amp; Sensing:</b> 50 Hz differential-IK flange pose commands from proprioception, object centroid state, and 4 path waypoints (2–8 cm look-ahead; no F/T sensor).",
            "<b>Confirmatory Protocol:</b> All 16 protocol versions, held-out tool splits, and 95% seed-bootstrap confidence intervals were pre-registered prior to test evaluation.",
        ],
        tx,
        ty,
        tw,
        accent=C_OURS,
        font="Fira Sans 16.8",
        gap=6.5,
    )
    cy = max(cy + img_h + 5.0 + cap_h, ty) + 10.0

    cy += draw_svg(ctx, CHARTS / "chart1_task_and_arch.svg", LX + PAD, cy, IW, 340.0) + 10.0

    cy += draw_callout(
        ctx,
        LX + PAD,
        cy,
        IW,
        "<b>Contact-Initialized Exploration:</b> Under pure reward shaping (<tt>limit</tt>–<tt>limit4</tt>), <span foreground='#dc2626'><b>10% of PPO seeds failed to discover contact (0% success)</b></span>. Initializing 50% of training episodes 3 mm pre-contact eliminated convergence failures (<span foreground='#15803d'><b>0/10 stalled seeds</b></span>), improving curved-path tracking from <b>85.0 ± 30.7% to <span foreground='#15803d'>95.7 ± 2.6%</span></b>.",
        accent=C_GAIN,
        bg="#f0fdf4",
        font="Fira Sans 16.7",
    )
    check_fit("01", cy, c1_y, c1_h)

    # -------------------------------------------------------------------------
    # LEFT COLUMN — CARD 02 (862 pt)
    # -------------------------------------------------------------------------
    c2_y, c2_h = c1_y + c1_h + CARD_GAP, 862.0
    cy = draw_card(
        ctx,
        LX,
        c2_y,
        CW,
        c2_h,
        "02",
        "Geometry Encoding vs. Recurrent Adaptation",
        C_OURS,
        badge="Held-Out: 72.3% · Unseen: 56.4%",
    )

    cy += draw_svg(ctx, CHARTS / "chart2_ablation_and_v3.svg", LX + PAD, cy, IW, 426.0) + 13.0

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>Complementary Modalities (v2, 16 Tools):</b> Concatenating ordered coordinates into an MLP overfits training tools (<b>81.5% vs. <span foreground='#dc2626'>18.0%</span></b> unseen families). <span foreground='#0d9488'><b>LSTM-Only</b></span> excels on coaxial tools (<b>91%</b>) via contact search, whereas <span foreground='#ea580c'><b>Explicit Shape</b></span> dominates on lateral lever arms (Spearman <b>ρ = −0.61, p = 0.002</b>).",
                "<b>4-Factor PointNet Ablation (v3):</b> Per-episode cloud resampling with 2 mm jitter prevents ID memorization (<span foreground='#15803d'><b>+14.4 pp</b></span>) and PointNet pooling adds <span foreground='#15803d'><b>+9.7 pp</b></span> out-of-family, whereas <span foreground='#dc2626'><b>exact surface normals degrade transfer (−11.7 pp)</b></span> by acting as piecewise-constant geometric identifiers.",
                "<b>End-to-End RL vs. Two-Phase RMA:</b> Distilling RMA from the stronger <tt>PointNet64-XYZ</tt> teacher improves training-tool performance (+8.0 pp) but yields no significant unseen-family gain (<b>+1.4 pp</b>, 95% CI includes 0), indicating partial observability of tool geometry from interaction trajectories alone.",
            ],
            LX + PAD,
            cy,
            IW,
            accent=C_OURS,
            font="Fira Sans 17.4",
            gap=8.5,
        )
        + 7.0
    )

    cy += draw_callout(
        ctx,
        LX + PAD,
        cy,
        IW,
        "<b>Out-of-Sample Confirmation (Protocol v4, 32 Untouched Tools, 10 Seeds):</b> Without retraining, <span foreground='#4338ca'><b>PointNet + LSTM</b></span> significantly outperforms both single-modality baselines on 16 seen-distribution tools (<b>57.9%</b>; <span foreground='#15803d'><b>+14.8 / +20.3 pp</b></span>), 8 hammers/hooks (<b>50.4%</b>; <span foreground='#15803d'><b>+19.0 / +15.6 pp</b></span>), and 8 unseen <b>fork</b> tools (<b>59.0%</b>; <span foreground='#15803d'><b>+22.7 / +13.2 pp</b></span>).",
        accent=C_OURS,
        bg="#eef2ff",
        font="Fira Sans 16.9",
    )
    check_fit("02", cy, c2_y, c2_h)

    # -------------------------------------------------------------------------
    # LEFT COLUMN — CARD 03 (862 pt)
    # -------------------------------------------------------------------------
    c3_y, c3_h = c2_y + c2_h + CARD_GAP, 862.0
    cy = draw_card(
        ctx,
        LX,
        c3_y,
        CW,
        c3_h,
        "03",
        "Training Distribution Scaling & Taxonomy",
        C_SCALE,
        badge="Stretched 256: 82.1% · Shape +34.5 pp",
    )

    cy += draw_svg(ctx, CHARTS / "chart3_scaling_and_ranking.svg", LX + PAD, cy, IW, 412.0) + 13.0

    split_cards = [
        (
            C_SCALE,
            "#f0f9ff",
            "Training Bank (12 Families)",
            "16 → 1,024 + Stretched 256\n9/12 heads at K=16; 12/12 at K≥64\n(box, sphere, scoop, prism…)",
        ),
        (
            "#64748b",
            "#f8fafc",
            "Validation Split (16 Tools)",
            "Seeds 200–207 (seen families)\nSeeds 300–307 (hammer, hook)\nGuided v3 encoder selection",
        ),
        (
            C_OURS,
            "#eef2ff",
            "Confirmation Split (32 Tools)",
            "Seeds 400–415 (seen families)\nSeeds 500–507 (hammer, hook)\nSeeds 600–607 (unseen fork)",
        ),
        (
            C_MEM,
            "#f0fdfa",
            "Out-of-Generator (22 Families)",
            "v12: ring, rake, notch, star\ntwo-arm, side-arm, closed loop\n+ 12 everyday tools (eval only)",
        ),
    ]
    sw_gap = 12.0
    sw = (IW - 3 * sw_gap) / 4.0
    sh = 114.0
    for i, (scol, sbg, stitle, sbody) in enumerate(split_cards):
        sx = LX + PAD + i * (sw + sw_gap)
        ctx.save()
        rounded_rect(ctx, sx, cy, sw, sh, 9)
        ctx.set_source_rgb(*hex_rgb(sbg))
        ctx.fill_preserve()
        ctx.set_source_rgb(*hex_rgb(scol))
        ctx.set_line_width(1.4)
        ctx.stroke()
        ctx.restore()
        sy = cy + 8.0
        sy += (
            draw_pango(
                ctx,
                f"<b>{stitle}</b>",
                sx + 10,
                sy,
                sw - 20,
                font="Fira Sans Bold 14.3",
                color=scol,
            )
            + 3.5
        )
        draw_pango(
            ctx,
            sbody,
            sx + 10,
            sy,
            sw - 20,
            font="Fira Sans 13.7",
            color="#1e293b",
            line_spacing=1.13,
        )
    cy += sh + 13.0

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>Instance Scaling Saturation (<span foreground='#15803d'>+19.0 pp</span>):</b> Expanding training diversity from 16 to <b>64 tools</b> (covering all 12 parametric head families) elevates 48-tool success from <b>59.0% to 78.0%</b>, with natural banks plateauing across 256 (76.0%) and 1,024 (78.7%) instances.",
                "<b>Kinematic Reach Coverage:</b> Enriching 50% of the 256-tool bank beyond 25.3 cm length or 11.4 cm lever arm raises performance on 14 out-of-range test geometries from <span foreground='#dc2626'><b>30.8%</b></span> to <span foreground='#15803d'><b>73.3% (+14.7 pp vs. natural 256)</b></span> and aggregate test success to <b>82.1%</b>.",
            ],
            LX + PAD,
            cy,
            IW,
            accent=C_SCALE,
            font="Fira Sans 17.4",
            gap=8.5,
        )
        + 7.0
    )

    cy += draw_callout(
        ctx,
        LX + PAD,
        cy,
        IW,
        "<b>Scale-Induced Policy Crossover:</b> At 256 training tools, feed-forward <span foreground='#ea580c'><b>PointNet</b></span> improves by <span foreground='#15803d'><b>+34.5 pp (41.3% → 75.8%)</b></span> to match <span foreground='#4338ca'><b>PointNet + LSTM (76.0%)</b></span>, whereas <span foreground='#0d9488'><b>LSTM-Only (61.0%)</b></span> trails by 15.0 pp—demonstrating that 16-tool recurrence largely compensated for limited shape diversity.",
        accent=C_SHAPE,
        bg="#fff7ed",
        font="Fira Sans 16.9",
    )
    check_fit("03", cy, c3_y, c3_h)

    # -------------------------------------------------------------------------
    # RIGHT COLUMN — CARD 04 (842 pt)
    # -------------------------------------------------------------------------
    c4_y, c4_h = BODY_Y, 842.0
    cy = draw_card(
        ctx,
        RX,
        c4_y,
        CW,
        c4_h,
        "04",
        "Mechanistic Analysis of Memory & Spatial Cues",
        C_MEM,
        badge="Horizon: 0.5–2.0 s · Contact: ~1.0 s",
    )

    cy += draw_svg(ctx, CHARTS / "chart4_memory_forensics.svg", RX + PAD, cy, IW, 426.0) + 12.0

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>Sensor Perturbation vs. Modality Ablation (v4, v6):</b> 5 mm surface noise, 5°/5 mm mount calibration error, or single-view partial clouds incur <span foreground='#15803d'><b>≤ 2.3 pp loss</b></span>. Conversely, substituting a mismatched cloud (<span foreground='#dc2626'><b>−75.4 pp</b></span>) or per-step LSTM resets (<span foreground='#dc2626'><b>−80.0 pp</b></span>, 88.0% → 8.0%) causes severe degradation.",
                "<b>Effective Temporal Horizon (v6):</b> Periodic hidden-state resets show <span foreground='#4338ca'><b>PointNet + LSTM</b></span> recovers asymptotic performance within <span foreground='#15803d'><b>~0.5 s (25 steps)</b></span>, whereas <span foreground='#0d9488'><b>LSTM-Only</b></span> requires <b>1.0–2.0 s (50–100 steps)</b>; context beyond 2.0 s contributes &lt; 1.5 pp.",
                "<b>Spatial Attribution vs. Max-Pool Salience (v6):</b> Removing contact-head points (<tt>support_only</tt>) degrades <span foreground='#ea580c'><b>PointNet by −37.3 to −40.0 pp</b></span> despite max-pooling selecting support-shaft points at <b>2.0×</b> enrichment, showing critical-point sets do not reflect causal action sensitivity.",
            ],
            RX + PAD,
            cy,
            IW,
            accent=C_MEM,
            font="Fira Sans 17.3",
            gap=8.0,
        )
        + 7.0
    )

    cy += draw_callout(
        ctx,
        RX + PAD,
        cy,
        IW,
        "<b>System Identification Under Uniform Initial Postures (v6–v9):</b> Eliminating <i>t = 0</i> reset-height correlation (length R²: 0.67 → <span foreground='#dc2626'><b>−0.02</b></span>) establishes that <span foreground='#15803d'><b>~1.0 s of physical contact</b></span> is required to decode tool length (<b>R² = 0.71</b>; tip width remains unidentifiable, R² &lt; 0). Because hidden-state R² never exceeds instantaneous state <i>s<sub>t</sub></i>, recurrence serves as a <b>short-horizon contact-dynamics filter</b> rather than a static shape accumulator.",
        accent=C_MEM,
        bg="#f0fdfa",
        font="Fira Sans 16.6",
    )
    check_fit("04", cy, c4_y, c4_h)

    # -------------------------------------------------------------------------
    # RIGHT COLUMN — CARD 05 (872 pt)
    # -------------------------------------------------------------------------
    c5_y, c5_h = c4_y + c4_h + CARD_GAP, 872.0
    cy = draw_card(
        ctx,
        RX,
        c5_y,
        CW,
        c5_h,
        "05",
        "Asymmetric Critic, Curriculum & Structural Transfer",
        C_OURS,
        badge="48-Tool: 89.4% · Out-of-Gen: 87.1%",
    )

    cy += draw_svg(ctx, CHARTS / "chart5_v10_and_novel_tools.svg", RX + PAD, cy, IW, 392.0) + 10.0

    strip_tools = [
        (300, "Hammer (300)", "Unseen head", "#cbd5e1"),
        (7101, "Ring (7101)", "85.5%", C_GAIN),
        (7202, "Rake (7202)", "68.9% (min)", C_FAIL),
        (7403, "Star (7403)", "87.5%", C_GAIN),
        (7500, "Two-Arm (7500)", "89.5%", C_GAIN),
        (7700, "Loop (7700)", "88.2%", C_GAIN),
        (7801, "Wrench (7801)", "Everyday", C_OURS),
        (7810, "Tongs (7810)", "Everyday", C_OURS),
        (7811, "Mug (7811)", "Everyday", C_OURS),
    ]
    tg = 8.0
    tw_tile = (IW - (len(strip_tools) - 1) * tg) / len(strip_tools)
    th_tile = 104.0
    for idx, (seed, tname, tsub, bcol) in enumerate(strip_tools):
        tx = RX + PAD + idx * (tw_tile + tg)
        bw = 2.2 if seed == 7202 else 1.5
        draw_png(
            ctx,
            TOOLS / f"tool_{seed}.png",
            tx,
            cy,
            tw_tile,
            th_tile,
            radius=8,
            cover=True,
            border=bcol,
            border_w=bw,
        )
        scol = C_FAIL if seed == 7202 else (C_GAIN if bcol == C_GAIN else "#334155")
        draw_pango(
            ctx,
            f"<b>{tname}</b>\n<span foreground='{scol}'><b>{tsub}</b></span>",
            tx - 3,
            cy + th_tile + 3,
            tw_tile + 6,
            font="Fira Sans 11.9",
            color="#0f172a",
            line_spacing=1.05,
            align=Pango.Alignment.CENTER,
        )
    cy += th_tile + 40.0

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>Asymmetric Critic &amp; Tolerance Curriculum (v10):</b> Because 61% of v5 failures occurred within 2.5–3.5 cm of the path (v9), providing privileged tracking state and geometric descriptors to the critic (<tt>pc_</tt>) alongside a per-environment 3.5 → 2.5 cm termination curriculum (<tt>tc_</tt>) elevates 48-tool test success to <span foreground='#4338ca'><b>89.4 ± 1.7% (+7.3 pp, 95% CI [+3.8, +11.2])</b></span>.",
                "<b>Out-of-Generator Topologies (v12, n = 40):</b> Evaluates zero-shot at <span foreground='#4338ca'><b>87.1%</b></span> overall (≥ 80% on 33/40 tools), achieving <span foreground='#15803d'><b>89.3% on branched two-arm and closed-loop structures</b></span> (where memoryless <span foreground='#ea580c'><b>PointNet drops to 44.7%</b></span> on two-arm designs) and <span foreground='#15803d'><b>89.3% across 12 everyday tools</b></span>.",
            ],
            RX + PAD,
            cy,
            IW,
            accent=C_OURS,
            font="Fira Sans 17.3",
            gap=8.0,
        )
        + 7.0
    )

    cy += draw_callout(
        ctx,
        RX + PAD,
        cy,
        IW,
        "<b>Topological Generalization Limits:</b> Pairwise surface-distance novelty exhibits no correlation with degradation (Spearman ρ = −0.07, p = 0.65; furthest family <tt>two_arms</tt> reaches <b>89.5%</b>); remaining errors concentrate on multi-pronged <span foreground='#dc2626'><b>rakes (68.9%)</b></span>.",
        accent=C_OURS,
        bg="#eef2ff",
        font="Fira Sans 16.8",
    )
    check_fit("05", cy, c5_y, c5_h)

    # -------------------------------------------------------------------------
    # RIGHT COLUMN — CARD 06 (830 pt)
    # -------------------------------------------------------------------------
    c6_y, c6_h = c5_y + c5_h + CARD_GAP, 830.0
    cy = draw_card(
        ctx,
        RX,
        c6_y,
        CW,
        c6_h,
        "06",
        "Object Dynamics & Trajectory Generalization",
        C_SHAPE,
        badge="90° Lateral: +66.5 pp · S-Curve: 85.0%",
    )

    cy += draw_svg(ctx, CHARTS / "chart6_objects_and_paths.svg", RX + PAD, cy, IW, 428.0) + 12.0

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>Unobserved Object Variation (v11):</b> Policies observe only object centroid motion. Zero-shot transfer holds for 4 cm (<b>90.8%</b>), 300 g (<b>93.4%</b>), and hexagonal (<b>87.7%</b>) objects, but degrades on <span foreground='#dc2626'><b>2 cm disks (−26.1 pp</b></span>; unmodeled 1 cm rim offset) and <span foreground='#dc2626'><b>low friction μ = 0.4 (−10.7 pp)</b></span>; recurrence offers no gain on yaw-unstable boxes/rectangles (−2.6 pp).",
                "<b>Omnidirectional &amp; Multi-Bend Paths (v14, v16):</b> Forward-trained policies transfer zero-shot to double-bend <span foreground='#15803d'><b>S-curves (85.0%)</b></span>, while multi-directional training (<tt>--vary-paths</tt>) resolves lateral failures: <b>45° improves from 55.6% to <span foreground='#15803d'>92.3% (+36.7 pp)</span></b> and <b>90° improves from <span foreground='#dc2626'>0.1%</span> to <span foreground='#15803d'>66.5% (+66.5 pp)</span></b>.",
            ],
            RX + PAD,
            cy,
            IW,
            accent=C_SHAPE,
            font="Fira Sans 17.3",
            gap=8.0,
        )
        + 7.0
    )

    cy += draw_callout(
        ctx,
        RX + PAD,
        cy,
        IW,
        "<b>Equivalence of Recurrence and Dynamics Randomization (v15, 5-Seed 2×2):</b> Randomizing disk radius, mass, and friction improves <span foreground='#ea580c'><b>memoryless PointNet by +4.8 to +6.7 pp (89.9% nominal)</b></span>—matching single-disk <span foreground='#4338ca'><b>PointNet + LSTM (89.0%)</b></span> with no additive gain when combined (−0.7 pp); joint object+path randomization (66.7%) remains under-converged at 1,000 iterations.",
        accent=C_SHAPE,
        bg="#fff7ed",
        font="Fira Sans 16.6",
    )
    check_fit("06", cy, c6_y, c6_h)

    # =========================================================================
    # FULL-WIDTH FOOTER: CONCLUSIONS, LIMITATIONS & REFERENCES
    # =========================================================================
    left_end = c3_y + c3_h
    right_end = c6_y + c6_h
    FOOT_Y = max(left_end, right_end) + 18.0
    FOOT_H = PAGE_H - FOOT_Y - 32.0

    ctx.save()
    rounded_rect(ctx, M, FOOT_Y, UW, FOOT_H, 14)
    ctx.set_source_rgb(*hex_rgb("#0f172a"))
    ctx.fill()
    ctx.restore()

    fx_l = M + 24.0
    fw_l = UW * 0.62 - 36.0
    fy = FOOT_Y + 13.0
    fy += (
        draw_pango(
            ctx,
            "<b>CONCLUSIONS &amp; LIMITATIONS</b>",
            fx_l,
            fy,
            fw_l,
            font="Fira Sans Bold 18",
            color="#38bdf8",
        )
        + 5.0
    )
    draw_pango(
        ctx,
        "<b>1. Explicit Geometry vs. Adaptation:</b> Under limited shape diversity (16 tools), joint PointNet64-XYZ (per-episode resampling, normals omitted) + LSTM outperforms either modality alone (+14–21 pp) and two-phase RMA. At ≥ 64–256 stretched training tools, feed-forward PointNet matches joint conditioning on single-stem tools, while recurrence remains critical on branched two-arm topologies (89.5% vs. 44.7%).\n"
        "<b>2. Role of Recurrent Memory:</b> A 0.5–2.0 s recurrent window filters short-term contact dynamics and executes coaxial contact search—acting as a functional substitute for object-physics randomization rather than encoding static shape descriptors beyond instantaneous contact posture (~1.0 s contact required under uniform initial postures).\n"
        "<b>3. Limitations:</b> Validated in simulation only (native MuJoCo vs. Warp contact discrepancy: 0.11–0.15 cm median drift over 312 pushes); unobserved 2 cm object radii (−22 to −26 pp), multi-prong rakes (68.9%), and extended training budgets (&gt; 1,000 iterations) for joint object-and-path randomization remain open for hardware transfer.",
        fx_l,
        fy,
        fw_l,
        font="Fira Sans 14.6",
        color="#e2e8f0",
        line_spacing=1.13,
    )

    div_x = M + UW * 0.62
    ctx.move_to(div_x, FOOT_Y + 16.0)
    ctx.line_to(div_x, FOOT_Y + FOOT_H - 16.0)
    ctx.set_source_rgba(1, 1, 1, 0.18)
    ctx.set_line_width(1.2)
    ctx.stroke()

    fx_r = div_x + 22.0
    fw_r = UW * 0.38 - 44.0
    ry_f = FOOT_Y + 13.0
    ry_f += (
        draw_pango(
            ctx,
            "<b>REFERENCES &amp; STATISTICAL METHODOLOGY</b>",
            fx_r,
            ry_f,
            fw_r,
            font="Fira Sans Bold 18",
            color="#a78bfa",
        )
        + 5.0
    )
    draw_pango(
        ctx,
        "• <b>Qi et al.</b>, <i>PointNet: Deep Learning on Point Sets for 3D Classification</i>, CVPR 2017.\n"
        "• <b>Ze et al.</b>, <i>3D Diffusion Policy: Generalizable Visuomotor Policy Learning</i>, RSS 2024.\n"
        "• <b>Kumar et al.</b>, <i>RMA: Rapid Motor Adaptation for Legged Robots</i>, RSS 2021.\n"
        "• <b>Pinto et al.</b>, <i>Asymmetric Actor Critic for Image-Based Robot Learning</i>, RSS 2018.\n"
        "• <b>Rudin et al.</b>, <i>Learning to Walk in Minutes Using Massively Parallel Deep RL</i>, CoRL 2021.\n"
        "• <b>Evaluation Rigor:</b> 16 pre-registered protocols · 16,384 parallel GPU worlds · 256 frozen paths/tool · 95% bootstrap CIs.",
        fx_r,
        ry_f,
        fw_r,
        font="Fira Sans 14.4",
        color="#cbd5e1",
        line_spacing=1.14,
    )

    surface.finish()
    print(
        f"left_end={left_end:.1f}, right_end={right_end:.1f}, FOOT_Y={FOOT_Y:.1f}, FOOT_H={FOOT_H:.1f}, PAGE_H={PAGE_H:.1f}"
    )
    if FOOT_H < 140.0:
        overflows.append(f"Footer compressed ({FOOT_H:.1f} pt)")
    if overflows:
        raise AssertionError("Layout overflow detected:\n  " + "\n  ".join(overflows))
    print(f"SUCCESS: Wrote print-ready A0 Portrait PDF -> {OUT_PDF}")


if __name__ == "__main__":
    main()

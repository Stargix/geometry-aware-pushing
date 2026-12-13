"""Compile the print-ready ISO A0 Portrait (841 x 1189 mm) vector PDF poster.

Asymmetric ICRA/IROS two-column architecture:
- Left column (41.0% width): Problem Formulation, Methodology & Mechanistic Analysis
  (Cards 01, 02, 03).
- Right column (59.0% width, visually dominant): Experimental Results I (with Master
  Quantitative Benchmark Table & 3D Tool Gallery), Experimental Results II (Unobserved
  Objects & Complex Trajectories), and a dedicated first-class Card 06 for Failure
  Modes, Limitations & Sim-to-Real Gap.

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

# Unified Semantic Color Palette
C_OURS = "#4338ca"  # Indigo: Joint Shape + History (PointNet + LSTM)
C_OURS_LT = "#818cf8"  # Soft Indigo: Held-out / Unseen-Family Tool Borders
C_SHAPE = "#ea580c"  # Orange: Shape-Only (PointNet64-XYZ)
C_MEM = "#0d9488"  # Teal: History-Only (LSTM)
C_SCALE = "#0284c7"  # Deep Sky: Methodology / Distribution Scaling
C_GAIN = "#15803d"  # Emerald: Significant Gain / Robust
C_FAIL = "#b91c1c"  # Deep Crimson: Failure Modes & Limitations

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
    markup: str, width: float, font: str, line_spacing: float = 1.15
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
    font: str = "Fira Sans 17",
    color: str = "#0f172a",
    line_spacing: float = 1.15,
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


def draw_zone_banner(
    ctx: cairo.Context, x: float, y: float, w: float, h: float, label: str, bg: str
) -> None:
    ctx.save()
    rounded_rect(ctx, x, y, w, h, 8)
    ctx.set_source_rgb(*hex_rgb(bg))
    ctx.fill()
    ctx.restore()
    draw_pango(
        ctx,
        f"<b>{label}</b>",
        x + 16.0,
        y + 6.5,
        w - 32.0,
        font="Fira Sans Bold 15.5",
        color="#ffffff",
    )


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
    prominent: bool = False,
) -> float:
    """Draw a styled IROS/ICRA section card. `prominent=True` uses a solid accent header bar."""
    ctx.save()
    rounded_rect(ctx, x + 3, y + 5, w, h, 15)
    ctx.set_source_rgba(15 / 255, 23 / 255, 42 / 255, 0.07 if prominent else 0.05)
    ctx.fill()
    ctx.restore()

    ctx.save()
    rounded_rect(ctx, x, y, w, h, 15)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill_preserve()
    r, g, b = hex_rgb(accent)
    if prominent:
        ctx.set_source_rgba(r, g, b, 0.55)
        ctx.set_line_width(2.2)
    else:
        ctx.set_source_rgb(*hex_rgb("#cbd5e1"))
        ctx.set_line_width(1.6)
    ctx.stroke()
    ctx.restore()

    band_h = 54.0
    ctx.save()
    rounded_rect(ctx, x, y, w, h, 15)
    ctx.clip()
    ctx.rectangle(x, y, w, band_h)
    if prominent:
        ctx.set_source_rgb(r, g, b)
        ctx.fill()
    else:
        ctx.set_source_rgba(r, g, b, 0.11)
        ctx.fill()
        ctx.move_to(x, y + band_h)
        ctx.line_to(x + w, y + band_h)
        ctx.set_source_rgba(r, g, b, 0.38)
        ctx.set_line_width(1.5)
        ctx.stroke()
    ctx.restore()

    pill_w, pill_h = 50.0, 32.0
    px, py = x + 16.0, y + (band_h - pill_h) / 2.0
    ctx.save()
    rounded_rect(ctx, px, py, pill_w, pill_h, 8)
    if prominent:
        ctx.set_source_rgba(1, 1, 1, 0.20)
    else:
        ctx.set_source_rgb(r, g, b)
    ctx.fill()
    ctx.restore()
    draw_pango(
        ctx,
        f"<b>{num}</b>",
        px,
        py + 4.5,
        pill_w,
        font="Fira Sans Bold 17.5",
        color="#ffffff",
        align=Pango.Alignment.CENTER,
    )

    badge_reserve = 0.0
    if badge:
        bw_text, _ = measure_pango(f"<b>{badge}</b>", 460.0, "Fira Sans Bold 14.8")
        bw = bw_text + 24.0
        bh = 31.0
        bx = x + w - 16.0 - bw
        by = y + (band_h - bh) / 2.0
        ctx.save()
        rounded_rect(ctx, bx, by, bw, bh, 15.5)
        if prominent:
            ctx.set_source_rgb(1, 1, 1)
        else:
            ctx.set_source_rgb(r, g, b)
        ctx.fill()
        ctx.restore()
        draw_pango(
            ctx,
            f"<b>{badge}</b>",
            bx,
            by + 5.5,
            bw,
            font="Fira Sans Bold 14.8",
            color=accent if prominent else "#ffffff",
            align=Pango.Alignment.CENTER,
        )
        badge_reserve = bw + 18.0

    draw_pango(
        ctx,
        f"<b>{title}</b>",
        px + pill_w + 12.0,
        y + 13.5,
        w - (pill_w + 44.0 + badge_reserve),
        font="Fira Sans Bold 21.5",
        color="#ffffff" if prominent else "#0f172a",
    )
    return y + band_h + 13.0


def draw_callout(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    markup: str,
    accent: str = C_OURS,
    bg: str = "#f8fafc",
    font: str = "Fira Sans 16.2",
) -> float:
    pad_x, pad_y = 14.0, 9.0
    _, th = measure_pango(markup, w - 2 * pad_x - 6.0, font, line_spacing=1.13)
    box_h = th + 2 * pad_y

    ctx.save()
    rounded_rect(ctx, x, y, w, box_h, 9)
    ctx.set_source_rgb(*hex_rgb(bg))
    ctx.fill_preserve()
    r, g, b = hex_rgb(accent)
    ctx.set_source_rgba(r, g, b, 0.38)
    ctx.set_line_width(1.3)
    ctx.stroke()

    rounded_rect(ctx, x, y, w, box_h, 9)
    ctx.clip()
    ctx.rectangle(x, y, 6.5, box_h)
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
        line_spacing=1.13,
    )
    return box_h


def draw_bullets(
    ctx: cairo.Context,
    items: list[str],
    x: float,
    y: float,
    w: float,
    accent: str,
    font: str = "Fira Sans 16.4",
    gap: float = 7.0,
) -> float:
    cy = y
    for item in items:
        ctx.save()
        ctx.arc(x + 6.5, cy + 10.5, 4.1, 0, 2 * math.pi)
        ctx.set_source_rgb(*hex_rgb(accent))
        ctx.fill()
        ctx.restore()
        h = draw_pango(
            ctx, item, x + 19.0, cy, w - 19.0, font=font, color="#1e293b", line_spacing=1.13
        )
        cy += h + gap
    return cy - y


def draw_results_table(ctx: cairo.Context, x: float, y: float, w: float) -> float:
    """Draw a vector IEEE benchmark summary table across all tool splits."""
    col_fracs = [0.33, 0.12, 0.19, 0.16, 0.20]
    col_w = [w * f for f in col_fracs]
    headers = [
        "Policy & Training Configuration",
        "Train (16)",
        "Unseen Test (48)",
        "Ext. Reach (14)",
        "Out-of-Gen. (40)",
    ]
    rows = [
        (
            "Blind MLP (16 tools, 10 seeds)",
            "51.1 ± 15.6%",
            "18.1% / 13.6%*",
            "4.7%",
            "—",
            "#475569",
            False,
        ),
        (
            "RMA-XYZ Student (16 tools, 10 seeds)",
            "67.1 ± 6.8%",
            "44.7% / 32.5%*",
            "—",
            "—",
            "#475569",
            False,
        ),
        (
            "PointNet + LSTM (16 tools, 10 seeds)",
            "88.1 ± 2.6%",
            "59.0 ± 3.8%",
            "30.8%",
            "—",
            C_OURS,
            False,
        ),
        ("LSTM Only (256 tools, 3 seeds)", "64.1%", "61.0 ± 9.1%", "37.5%", "61.4%", C_MEM, False),
        (
            "PointNet Only (256 tools, 3 seeds)",
            "89.1%",
            "75.8 ± 5.8%",
            "56.8%",
            "74.0% (44.7% 2-arm)",
            C_SHAPE,
            False,
        ),
        (
            "PointNet + LSTM (Stretched 256, 3 seeds)",
            "81.9%",
            "82.1 ± 3.8%",
            "73.3%",
            "78.0%",
            C_OURS,
            False,
        ),
        (
            "PointNet + LSTM + Asym. AC & Curric. (v10)",
            "92.3%",
            "89.4 ± 1.7%",
            "81.6%",
            "87.1% (89.3% everyday)",
            C_OURS,
            True,
        ),
    ]

    head_h = 28.0
    row_h = 25.5
    tot_h = head_h + len(rows) * row_h

    ctx.save()
    rounded_rect(ctx, x, y, w, tot_h, 9)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill_preserve()
    ctx.set_source_rgb(*hex_rgb("#cbd5e1"))
    ctx.set_line_width(1.2)
    ctx.stroke()
    ctx.restore()

    # Header row
    ctx.save()
    rounded_rect(ctx, x, y, w, tot_h, 9)
    ctx.clip()
    ctx.rectangle(x, y, w, head_h)
    ctx.set_source_rgb(*hex_rgb("#1e293b"))
    ctx.fill()
    ctx.restore()

    cx = x
    for idx, (hdr, cw) in enumerate(zip(headers, col_w)):
        al = Pango.Alignment.LEFT if idx == 0 else Pango.Alignment.CENTER
        draw_pango(
            ctx,
            f"<b>{hdr}</b>",
            cx + (10 if idx == 0 else 2),
            y + 5.5,
            cw - (14 if idx == 0 else 4),
            font="Fira Sans Bold 13.8",
            color="#ffffff",
            align=al,
        )
        cx += cw

    ry = y + head_h
    for r_idx, (cfg_name, c1, c2, c3, c4, rcol, is_best) in enumerate(rows):
        ctx.save()
        rounded_rect(ctx, x, y, w, tot_h, 9)
        ctx.clip()
        ctx.rectangle(x, ry, w, row_h)
        if is_best:
            ctx.set_source_rgb(*hex_rgb("#eef2ff"))
            ctx.fill()
        elif r_idx % 2 == 1:
            ctx.set_source_rgb(*hex_rgb("#f8fafc"))
            ctx.fill()
        ctx.move_to(x, ry)
        ctx.line_to(x + w, ry)
        ctx.set_source_rgb(*hex_rgb("#cbd5e1" if is_best else "#e2e8f0"))
        ctx.set_line_width(1.3 if is_best else 0.8)
        ctx.stroke()
        ctx.restore()

        vals = [cfg_name, c1, c2, c3, c4]
        cx = x
        for idx, (val, cw) in enumerate(zip(vals, col_w)):
            al = Pango.Alignment.LEFT if idx == 0 else Pango.Alignment.CENTER
            fnt = "Fira Sans Bold 13.8" if (is_best or idx == 0) else "Fira Sans 13.5"
            col = C_OURS if is_best else (rcol if idx == 0 else "#1e293b")
            txt = f"<b>{val}</b>" if (is_best or (idx == 2 and "±" in val)) else val
            draw_pango(
                ctx,
                txt,
                cx + (10 if idx == 0 else 2),
                ry + 4.5,
                cw - (14 if idx == 0 else 4),
                font=fnt,
                color=col,
                align=al,
            )
            cx += cw
        ry += row_h

    note_h = draw_pango(
        ctx,
        "<i>*16-tool Blind and RMA-XYZ evaluated on Held-Out (200–207) / Unseen-Family (300–307) subsets; all subsequent rows evaluated across all 48 test tools (256 frozen trajectories/tool).</i>",
        x + 4.0,
        y + tot_h + 3.5,
        w - 8.0,
        font="Fira Sans 12.2",
        color="#64748b",
    )
    return tot_h + 3.5 + note_h


def main() -> None:
    cfg = json.loads((HERE / "poster_config.json").read_text(encoding="utf-8"))
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    surface = cairo.PDFSurface(str(OUT_PDF), PAGE_W, PAGE_H)
    ctx = cairo.Context(surface)

    ctx.rectangle(0, 0, PAGE_W, PAGE_H)
    ctx.set_source_rgb(*hex_rgb("#f1f5f9"))
    ctx.fill()

    M = 48.0
    UW = PAGE_W - 2 * M  # 2287.94 pt
    G = 32.0
    # Asymmetric split: 40.5% Left (Method & Ablation) vs 59.5% Right (Results & Limitations)
    LW = (UW - G) * 0.405  # 913.6 pt
    RW = (UW - G) * 0.595  # 1342.3 pt
    LX = M
    RX = M + LW + G

    # =========================================================================
    # HEADER BANNER (y = 0 .. 304)
    # =========================================================================
    HEADER_H = 304.0
    grad = cairo.LinearGradient(0, 0, PAGE_W, HEADER_H)
    grad.add_color_stop_rgb(0.0, *hex_rgb("#0f172a"))
    grad.add_color_stop_rgb(0.55, *hex_rgb("#1e293b"))
    grad.add_color_stop_rgb(1.0, *hex_rgb("#1e1b4b"))
    ctx.rectangle(0, 0, PAGE_W, HEADER_H)
    ctx.set_source(grad)
    ctx.fill()

    bar_colors = [C_OURS, C_SCALE, C_MEM, C_SHAPE, C_FAIL]
    seg_w = PAGE_W / len(bar_colors)
    for i, c in enumerate(bar_colors):
        ctx.rectangle(i * seg_w, HEADER_H - 7.0, seg_w + 1.0, 7.0)
        ctx.set_source_rgb(*hex_rgb(c))
        ctx.fill()

    hx = M
    hy = 22.0
    left_w = UW - 520.0
    hy += (
        draw_pango(
            ctx,
            f"<b>{cfg['badge']}</b>",
            hx,
            hy,
            left_w,
            font="Fira Sans Bold 17.5",
            color="#38bdf8",
        )
        + 5.0
    )
    hy += (
        draw_pango(
            ctx,
            f"<b>{cfg['title']}</b>",
            hx,
            hy,
            left_w,
            font="Fira Sans ExtraBold 47",
            color="#ffffff",
            line_spacing=1.05,
        )
        + 6.0
    )
    hy += (
        draw_pango(
            ctx, cfg["subtitle"], hx, hy, left_w, font="Fira Sans Medium 20.0", color="#cbd5e1"
        )
        + 12.0
    )
    hy += (
        draw_pango(
            ctx,
            f"<b>{cfg['authors']}</b>",
            hx,
            hy,
            left_w,
            font="Fira Sans SemiBold 20.5",
            color="#ffffff",
        )
        + 4.0
    )
    draw_pango(ctx, cfg["affiliation"], hx, hy, left_w, font="Fira Sans 17.5", color="#94a3b8")

    # Right header card
    rc_w, rc_h = 492.0, 250.0
    rc_x, rc_y = PAGE_W - M - rc_w, 22.0
    ctx.save()
    rounded_rect(ctx, rc_x, rc_y, rc_w, rc_h, 14)
    ctx.set_source_rgba(1, 1, 1, 0.08)
    ctx.fill_preserve()
    ctx.set_source_rgba(1, 1, 1, 0.22)
    ctx.set_line_width(1.3)
    ctx.stroke()
    ctx.restore()

    ry = rc_y + 11.0
    ry += (
        draw_pango(
            ctx,
            "<b>SOURCE CODE &amp; SUPPLEMENTARY MATERIAL</b>",
            rc_x + 18,
            ry,
            rc_w - 36,
            font="Fira Sans Bold 15.0",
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
            font="Fira Mono Bold 16.2",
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
            font="Fira Sans 14.0",
            color="#cbd5e1",
        )
        + 8.0
    )

    mini_tools = [
        (301, "Hook (301)"),
        (600, "Fork (600)"),
        (7500, "Two-Arm (7500)"),
        (7811, "Mug (7811)"),
    ]
    mt_w = (rc_w - 36 - 3 * 10) / 4.0
    mt_h = 100.0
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
            font="Fira Sans SemiBold 12.8",
            color="#e2e8f0",
            align=Pango.Alignment.CENTER,
        )

    # =========================================================================
    # HERO SUMMARY STRIP (y = 318 .. 466) + COLOR ENCODING BAR (y = 476 .. 512)
    # =========================================================================
    KPI_Y = 318.0
    KPI_H = 148.0
    kpis = [
        (
            C_OURS,
            "#eef2ff",
            "59.0% → 89.4%",
            "Unseen-Tool Benchmark (+30.4 pp)",
            "Mean success across 48 held-out tools (including hammer, hook & fork families) via 256-tool scaling & asymmetric AC.",
        ),
        (
            C_GAIN,
            "#f0fdf4",
            "87.1% Zero-Shot",
            "40 Out-of-Generator Topologies",
            "Transfers without retraining to novel heads (83.7%), branched/loop structures (89.3%), and 12 everyday tools (89.3%).",
        ),
        (
            C_MEM,
            "#f0fdfa",
            "0.5–2.0 s Window",
            "Memory & Dynamics Equivalence",
            "Short-horizon dynamics filtering matches object-physics randomization (89.0% vs. 89.9%); ~1.0 s contact identifies length.",
        ),
        (
            C_FAIL,
            "#fef2f2",
            "−20.5 to −26.1 pp",
            "Primary Open Limitations",
            "Unobserved 2 cm object radii (63.3%), multi-prong rakes (68.9%), 1k-iter joint DR budget (66.7%), and sim-only contacts.",
        ),
    ]
    kpi_gap = 20.0
    kpi_w = (UW - 3 * kpi_gap) / 4.0
    for i, (col, tint, big, head, desc) in enumerate(kpis):
        kx = M + i * (kpi_w + kpi_gap)
        ctx.save()
        rounded_rect(ctx, kx, KPI_Y, kpi_w, KPI_H, 13)
        ctx.set_source_rgb(*hex_rgb(tint))
        ctx.fill_preserve()
        r, g, b = hex_rgb(col)
        ctx.set_source_rgba(r, g, b, 0.48)
        ctx.set_line_width(1.6)
        ctx.stroke()
        rounded_rect(ctx, kx, KPI_Y, kpi_w, KPI_H, 13)
        ctx.clip()
        ctx.rectangle(kx, KPI_Y, 9.0, KPI_H)
        ctx.set_source_rgb(r, g, b)
        ctx.fill()
        ctx.restore()

        ky = KPI_Y + 10.0
        ky += (
            draw_pango(
                ctx,
                f"<b>{big}</b>",
                kx + 20,
                ky,
                kpi_w - 30,
                font="Fira Sans ExtraBold 30.5",
                color=col,
            )
            + 2.0
        )
        ky += (
            draw_pango(
                ctx,
                f"<b>{head}</b>",
                kx + 20,
                ky,
                kpi_w - 30,
                font="Fira Sans Bold 17.0",
                color="#0f172a",
            )
            + 2.5
        )
        draw_pango(
            ctx,
            desc,
            kx + 20,
            ky,
            kpi_w - 30,
            font="Fira Sans 14.3",
            color="#334155",
            line_spacing=1.12,
        )

    LEG_Y = KPI_Y + KPI_H + 10.0
    LEG_H = 35.0
    ctx.save()
    rounded_rect(ctx, M, LEG_Y, UW, LEG_H, 9)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill_preserve()
    ctx.set_source_rgb(*hex_rgb("#cbd5e1"))
    ctx.set_line_width(1.2)
    ctx.stroke()
    ctx.restore()

    legend_items = [
        ("#4338ca", "PointNet + LSTM (Joint)"),
        ("#ea580c", "PointNet (Explicit Shape)"),
        ("#0d9488", "LSTM (History Only)"),
        ("#94a3b8", "Baseline / Reference"),
        ("#16a34a", "Significant Gain / Robust"),
        ("#dc2626", "Limitation / Degradation"),
    ]
    lx = M + 18.0
    lx += measure_pango("<b>COLOR ENCODING:</b>", 300, "Fira Sans Bold 14.8")[0] + 16.0
    draw_pango(
        ctx,
        "<b>COLOR ENCODING:</b>",
        M + 18.0,
        LEG_Y + 8.5,
        250,
        font="Fira Sans Bold 14.8",
        color="#0f172a",
    )
    rem_w = (UW - (lx - M) - 14.0) / len(legend_items)
    for idx, (lcol, ltxt) in enumerate(legend_items):
        ix = lx + idx * rem_w
        ctx.save()
        rounded_rect(ctx, ix, LEG_Y + 9.5, 15.0, 15.0, 4)
        ctx.set_source_rgb(*hex_rgb(lcol))
        ctx.fill()
        ctx.restore()
        draw_pango(
            ctx,
            f"<b>{ltxt}</b>",
            ix + 21.0,
            LEG_Y + 8.5,
            rem_w - 23.0,
            font="Fira Sans SemiBold 14.2",
            color="#1e293b",
        )

    # =========================================================================
    # COLUMN ZONE BANNERS (y = 523 .. 555)
    # =========================================================================
    ZONE_Y = LEG_Y + LEG_H + 12.0
    ZONE_H = 31.0
    draw_zone_banner(
        ctx,
        LX,
        ZONE_Y,
        LW,
        ZONE_H,
        "I. PROBLEM FORMULATION, METHODOLOGY &amp; MECHANISTIC ANALYSIS",
        "#334155",
    )
    draw_zone_banner(
        ctx,
        RX,
        ZONE_Y,
        RW,
        ZONE_H,
        "II. EXPERIMENTAL RESULTS, GENERALIZATION BENCHMARKS &amp; LIMITATIONS",
        "#312e81",
    )

    # =========================================================================
    # ASYMMETRIC TWO-COLUMN BODY (y = 566 .. 3034, total = 2468 pt per column)
    # =========================================================================
    BODY_Y = ZONE_Y + ZONE_H + 12.0  # 566.0
    CARD_GAP = 18.0
    PAD = 18.0
    LIW = LW - 2 * PAD  # 877.6 pt
    RIW = RW - 2 * PAD  # 1306.3 pt

    overflows: list[str] = []

    def check_fit(name: str, cursor_y: float, card_top: float, card_h: float) -> None:
        used = cursor_y - card_top
        print(f"Card {name}: used {used:.1f} / {card_h:.1f} pt ({card_h - used:.1f} pt spare)")
        if used > card_h - 10.0:
            overflows.append(f"{name} overflowed ({used:.1f} > {card_h:.1f})")

    # Left total: 696 + 18 + 858 + 18 + 878 = 2468 pt
    # Right total: 976 + 18 + 656 + 18 + 800 = 2468 pt

    # -------------------------------------------------------------------------
    # LEFT CARD 01 — Problem Formulation & Task Setup (696 pt)
    # -------------------------------------------------------------------------
    c1_y, c1_h = BODY_Y, 696.0
    cy = draw_card(
        ctx,
        LX,
        c1_y,
        LW,
        c1_h,
        "01",
        "Problem & Task Formulation",
        C_SCALE,
        badge="Baseline: 95.7%",
    )

    img_w, img_h = 285.0, 190.0
    draw_png(
        ctx, REPO / "assets" / "panda-scene.png", LX + PAD, cy, img_w, img_h, radius=9, cover=True
    )
    cap_h = draw_pango(
        ctx,
        "<i>7-DoF Franka Panda + rigid procedural tool pushing a 3 cm, 100 g disk in MuJoCo Warp (mjlab 1.6).</i>",
        LX + PAD,
        cy + img_h + 4.5,
        img_w,
        font="Fira Sans 13.4",
        color="#475569",
        line_spacing=1.11,
    )

    tx = LX + PAD + img_w + 16.0
    tw = LIW - img_w - 16.0
    ty = cy
    ty += (
        draw_callout(
            ctx,
            tx,
            ty,
            tw,
            "<b>Research Question:</b> Does closed-loop planar pushing with <b>unseen end-effectors</b> require <span foreground='#ea580c'><b>explicit 3D geometry</b></span>, <span foreground='#0d9488'><b>online adaptation from history</b></span>, or <span foreground='#4338ca'><b>joint conditioning</b></span>?",
            accent=C_OURS,
            bg="#eef2ff",
            font="Fira Sans 16.3",
        )
        + 9.0
    )
    ty += draw_bullets(
        ctx,
        [
            "<b>Effector Coupling:</b> Varying the <i>pusher</i> alters moment arms (3.5–31 cm), multi-point faces, and concave cavities under sliding contact.",
            "<b>50 Hz Control:</b> Differential-IK flange pose commands from proprioception, object centroid state, and 4 waypoints (2–8 cm; no F/T sensor).",
            "<b>Pre-Registration:</b> All 16 protocol versions, tool splits, and 95% bootstrap CIs were frozen in <tt>protocol.py</tt> prior to evaluation.",
        ],
        tx,
        ty,
        tw,
        accent=C_SCALE,
        font="Fira Sans 16.0",
        gap=6.5,
    )
    cy = max(cy + img_h + 4.5 + cap_h, ty) + 10.0

    cy += draw_svg(ctx, CHARTS / "chart1_task_corridor.svg", LX + PAD, cy, LIW, 270.0) + 9.0

    cy += draw_callout(
        ctx,
        LX + PAD,
        cy,
        LIW,
        "<b>Contact-Initialized Exploration:</b> Pure reward shaping exhibited a 10% seed-stalling rate; initializing 50% of training episodes 3 mm pre-contact eliminated convergence failures (<b>0/10 stalled</b>; curved tracking: <b>85.0% → <span foreground='#15803d'>95.7 ± 2.6%</span></b>).",
        accent=C_GAIN,
        bg="#f0fdf4",
        font="Fira Sans 16.0",
    )
    check_fit("01", cy, c1_y, c1_h)

    # -------------------------------------------------------------------------
    # LEFT CARD 02 — Method: Policy Spectrum, Scaling & Asymmetric RL (858 pt)
    # -------------------------------------------------------------------------
    c2_y, c2_h = c1_y + c1_h + CARD_GAP, 858.0
    cy = draw_card(
        ctx,
        LX,
        c2_y,
        LW,
        c2_h,
        "02",
        "Method: Architectures, Scaling & Asymmetric RL",
        C_OURS,
        badge="34 Tool Categories",
    )

    cy += draw_svg(ctx, CHARTS / "chart2_method_and_splits.svg", LX + PAD, cy, LIW, 398.0) + 11.0

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>PointNet64-XYZ + Per-Episode Resampling:</b> Encodes 64 flange-frame surface coordinates via shared MLP + LayerNorm + symmetric max-pooling (no T-Net/BatchNorm), drawing fresh surface subsamples + 2 mm jitter each training episode to prevent cloud-as-ID memorization.",
                "<b>Recurrent RL vs. Two-Phase RMA:</b> Contrasts end-to-end 256-unit LSTM RL (<span foreground='#0d9488'><b>LSTM Only</b></span> and <span foreground='#4338ca'><b>PointNet + LSTM</b></span>) against supervised Phase-2 RMA distillation (<tt>rma_xyz</tt> / <tt>rma_tcn_xyz</tt>) regressing the frozen teacher's 64-D shape latent from state-action trajectories.",
                "<b>Multi-Tool Batched Simulation &amp; Stretched Bank:</b> Simulates up to 1,024 distinct convex-decomposed tool meshes across 16,384 parallel GPU worlds; constructs a <b>Stretched 256-tool bank</b> enriching lengths &gt; 25.3 cm and lever arms &gt; 11.4 cm.",
                "<b>Asymmetric Critic &amp; Tolerance Curriculum (v10):</b> Supplies privileged cross-track state, 2–16 cm path look-ahead, and analytic descriptors exclusively to the training critic (<tt>pc_</tt>), paired with a per-world termination limit tightening from 3.5 → 2.5 cm (<tt>tc_</tt>).",
            ],
            LX + PAD,
            cy,
            LIW,
            accent=C_OURS,
            font="Fira Sans 16.2",
            gap=8.5,
        )
        + 6.0
    )

    cy += draw_callout(
        ctx,
        LX + PAD,
        cy,
        LIW,
        "<b>Strict Split &amp; Deployment Isolation:</b> All 48 held-out procedural tools and 40 out-of-generator tools were frozen prior to training; asymmetric privileged critic inputs (<tt>pc_</tt>) are discarded at evaluation time.",
        accent=C_OURS,
        bg="#eef2ff",
        font="Fira Sans 15.8",
    )
    check_fit("02", cy, c2_y, c2_h)

    # -------------------------------------------------------------------------
    # LEFT CARD 03 — Ablation & Mechanistic Memory Analysis (878 pt)
    # -------------------------------------------------------------------------
    c3_y, c3_h = c2_y + c2_h + CARD_GAP, 878.0
    cy = draw_card(
        ctx,
        LX,
        c3_y,
        LW,
        c3_h,
        "03",
        "Ablation & Mechanistic Memory Analysis",
        C_MEM,
        badge="Window: 0.5–2.0 s",
    )

    cy += draw_svg(ctx, CHARTS / "chart3_ablation_and_memory.svg", LX + PAD, cy, LIW, 456.0) + 11.0

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>4-Factor PointNet Ablation (v3):</b> Per-episode cloud resampling adds <span foreground='#15803d'><b>+14.4 pp</b></span> and PointNet pooling adds <span foreground='#15803d'><b>+9.7 pp</b></span> on unseen families, whereas <span foreground='#b91c1c'><b>exact surface normals degrade transfer (−11.7 pp)</b></span> by acting as piecewise-constant geometric identifiers.",
                "<b>Sensor Robustness &amp; Spatial Attribution (v4, v6):</b> 5 mm noise, 5°/5 mm mount error, or single-view occlusion cost <span foreground='#15803d'><b>≤ 2.3 pp</b></span>. Hiding the contact head (<tt>support_only</tt>) degrades PointNet by <span foreground='#ea580c'><b>−37.3 to −40.0 pp</b></span> despite max-pooling selecting shaft points at 2.0× enrichment.",
                "<b>Effective Recurrent Horizon &amp; Coaxial Search (v6, v7):</b> Periodic resets show <span foreground='#4338ca'><b>PointNet + LSTM</b></span> requires <span foreground='#15803d'><b>~0.5 s (25 steps)</b></span> and <span foreground='#0d9488'><b>LSTM Only</b></span> requires <b>1.0–2.0 s</b>; on the 13 cm offset lever (<tt>206</tt>), LSTM executes <b>3–6× higher lateral motion</b> early in the push to locate coaxial alignment.",
            ],
            LX + PAD,
            cy,
            LIW,
            accent=C_MEM,
            font="Fira Sans 16.1",
            gap=8.0,
        )
        + 6.0
    )

    cy += draw_callout(
        ctx,
        LX + PAD,
        cy,
        LIW,
        "<b>Shared-Posture Identifiability (v6–v9):</b> Removing <i>t = 0</i> reset-height correlation (R²: 0.67 → <b>−0.02</b>) proves <span foreground='#15803d'><b>~1.0 s of physical contact</b></span> is needed to decode tool length (<b>R² = 0.71</b>). Hidden-state R² never exceeds instantaneous state <i>s<sub>t</sub></i>, showing memory filters <b>short-term contact dynamics</b> rather than storing static shape codes.",
        accent=C_MEM,
        bg="#f0fdfa",
        font="Fira Sans 15.9",
    )
    check_fit("03", cy, c3_y, c3_h)

    # -------------------------------------------------------------------------
    # RIGHT CARD 04 — PROMINENT EXPERIMENTAL RESULTS I (976 pt)
    # -------------------------------------------------------------------------
    c4_y, c4_h = BODY_Y, 976.0
    cy = draw_card(
        ctx,
        RX,
        c4_y,
        RW,
        c4_h,
        "04",
        "EXPERIMENTAL RESULTS I — Unseen & Out-of-Generator Tools",
        C_OURS,
        badge="48-Tool: 89.4% · Out-of-Gen: 87.1%",
        prominent=True,
    )

    cy += draw_svg(ctx, CHARTS / "chart4_main_results.svg", RX + PAD, cy, RIW, 374.0) + 9.0

    # Master Quantitative Benchmark Table
    cy += draw_results_table(ctx, RX + PAD, cy, RIW) + 9.0

    # 11-Tool 3D MuJoCo Visual Showcase across the full 1306 pt width
    showcase = [
        (104, "Scoop (104)", "Train family", "#cbd5e1"),
        (206, "Lever (206)", "13 cm offset", "#cbd5e1"),
        (300, "Hammer (300)", "Unseen head", C_OURS_LT),
        (301, "Hook (301)", "Unseen head", C_OURS_LT),
        (600, "Fork (600)", "v4: 92.7%", C_GAIN),
        (7101, "Ring (7101)", "v12: 85.5%", C_GAIN),
        (7403, "Star (7403)", "v12: 87.5%", C_GAIN),
        (7500, "Two-Arm (7500)", "v12: 89.5%", C_GAIN),
        (7700, "Loop (7700)", "v12: 88.2%", C_GAIN),
        (7801, "Wrench (7801)", "Everyday: 89.3%", C_OURS),
        (7811, "Mug (7811)", "Everyday: 89.3%", C_OURS),
    ]
    tg = 8.0
    tw_tile = (RIW - (len(showcase) - 1) * tg) / len(showcase)
    th_tile = 91.0
    for idx, (seed, tname, tsub, bcol) in enumerate(showcase):
        tx = RX + PAD + idx * (tw_tile + tg)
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
            border_w=1.5,
        )
        scol = C_GAIN if bcol == C_GAIN else (C_OURS if bcol == C_OURS else "#475569")
        draw_pango(
            ctx,
            f"<b>{tname}</b>\n<span foreground='{scol}'><b>{tsub}</b></span>",
            tx - 3,
            cy + th_tile + 3,
            tw_tile + 6,
            font="Fira Sans 11.6",
            color="#0f172a",
            line_spacing=1.05,
            align=Pango.Alignment.CENTER,
        )
    cy += th_tile + 36.0

    cy += draw_bullets(
        ctx,
        [
            "<b>Scale Crossover &amp; Precision Gain:</b> Scaling from 16 to ≥ 64 tools adds <span foreground='#15803d'><b>+19.0 pp</b></span> and allows feed-forward <span foreground='#ea580c'><b>PointNet (+34.5 pp)</b></span> to match joint conditioning on single-stem tools, while stretched reach (<span foreground='#15803d'><b>+14.7 pp</b></span> on extended tools) plus asymmetric AC &amp; curriculum (<tt>v10</tt>) achieves <span foreground='#4338ca'><b>89.4 ± 1.7% (+7.3 pp, 95% CI [+3.8, +11.2])</b></span>.",
            "<b>End-to-End Recurrence vs. Two-Phase RMA:</b> Supervised RMA distillation (<tt>rma_xyz</tt> / <tt>rma_tcn_xyz</tt>) reaches only <b>44.7% held-out / 32.5% unseen-family</b> (−14 to −26 pp vs. <span foreground='#4338ca'><b>PointNet + LSTM</b></span>) due to exploration mismatch between privileged teacher and student trajectories.",
            "<b>Zero-Shot Structural &amp; Everyday Generalization (v12):</b> Without retraining, <tt>v10</tt> attains <span foreground='#4338ca'><b>87.1%</b></span> across 40 out-of-generator tools (≥ 80% on 33/40), outperforming memoryless PointNet by <span foreground='#15803d'><b>+44.8 pp on branched two-arm topologies</b></span> (89.5% vs. 44.7%) and reaching <b>89.3% across 12 everyday objects</b>.",
        ],
        RX + PAD,
        cy,
        RIW,
        accent=C_OURS,
        font="Fira Sans 15.8",
        gap=6.0,
    )
    check_fit("04", cy, c4_y, c4_h)

    # -------------------------------------------------------------------------
    # RIGHT CARD 05 — PROMINENT EXPERIMENTAL RESULTS II (656 pt)
    # -------------------------------------------------------------------------
    c5_y, c5_h = c4_y + c4_h + CARD_GAP, 656.0
    cy = draw_card(
        ctx,
        RX,
        c5_y,
        RW,
        c5_h,
        "05",
        "EXPERIMENTAL RESULTS II — Unobserved Objects & Trajectories",
        "#0f766e",
        badge="Object DR: 89.9% · 90° Path: +66.5 pp",
        prominent=True,
    )

    cy += (
        draw_svg(ctx, CHARTS / "chart5_generalization_results.svg", RX + PAD, cy, RIW, 352.0) + 9.0
    )

    cy += (
        draw_bullets(
            ctx,
            [
                "<b>Zero-Shot Object Transfer vs. Functional Equivalence of Memory and Dynamics DR (v11, v15):</b> Policies transfer zero-shot to 4 cm (<b>90.8%</b>), 300 g (<b>93.4%</b>), and hexagonal (<b>87.7%</b>) objects. Across a 5-seed 2×2 study (<tt>v15</tt>), randomizing disk radius, mass, and friction improves <span foreground='#ea580c'><b>memoryless PointNet by +4.8 to +6.7 pp (to 89.9% nominal)</b></span>—matching single-disk <span foreground='#4338ca'><b>PointNet + LSTM (89.0%)</b></span> with no additive gain when combined (−0.7 pp).",
                "<b>Multi-Bend &amp; Omnidirectional Trajectory Tracking (v14, v16):</b> Forward-trained <tt>v10</tt> generalizes zero-shot to unseen double-bend <span foreground='#15803d'><b>S-curves (85.0%)</b></span> and 18–22 cm paths (<b>84.1%</b>). Multi-directional training (<tt>--vary-paths</tt>, ±90° straight / ±45° curved) elevates <b>45° tracking from 55.6% to <span foreground='#15803d'>92.3% (+36.7 pp)</span></b> and <b>orthogonal 90° pushing from <span foreground='#b91c1c'>0.1%</span> to <span foreground='#15803d'>66.5% (+66.5 pp)</span></b> (−3.4 pp nominal trade-off).",
            ],
            RX + PAD,
            cy,
            RIW,
            accent="#0f766e",
            font="Fira Sans 15.9",
            gap=7.0,
        )
        + 6.0
    )

    cy += draw_callout(
        ctx,
        RX + PAD,
        cy,
        RIW,
        "<b>Synthesis Across Generalization Axes:</b> Short-horizon recurrence (<span foreground='#4338ca'><b>89.0%</b></span>) and object-physics domain randomization (<span foreground='#ea580c'><b>89.9%</b></span>) act as <b>functional substitutes</b> for unmeasured dynamics, whereas large heading shifts require explicit multi-directional path diversity during training.",
        accent="#0f766e",
        bg="#f0fdfa",
        font="Fira Sans 15.7",
    )
    check_fit("05", cy, c5_y, c5_h)

    # -------------------------------------------------------------------------
    # RIGHT CARD 06 — DEDICATED FAILURE MODES & LIMITATIONS CARD (800 pt)
    # -------------------------------------------------------------------------
    c6_y, c6_h = c5_y + c5_h + CARD_GAP, 800.0
    cy = draw_card(
        ctx,
        RX,
        c6_y,
        RW,
        c6_h,
        "06",
        "FAILURE MODES, LIMITATIONS & SIM-TO-REAL GAP",
        C_FAIL,
        badge="Diagnostic Audit Across 104 Tools",
        prominent=True,
    )

    cy += (
        draw_svg(ctx, CHARTS / "chart6_failures_and_limitations.svg", RX + PAD, cy, RIW, 334.0)
        + 10.0
    )

    # 2 x 2 Structured Limitation Cards inside Card 06!
    lim_gap_x, lim_gap_y = 14.0, 11.0
    lim_w = (RIW - lim_gap_x) / 2.0
    lim_h = 178.0

    lim_items = [
        (
            "1. Discontinuous Contact Geometries &amp; Residual Near-Misses",
            "Multi-pronged <b>rakes drop to <span foreground='#b91c1c'>68.9%</span></b> (tools 7202/7203: 55% and 48%) and wide flat blades (hoe, squeegee) to <b>73.0%</b> due to edge snagging and unstable multi-point sliding. Across all 48 test tools, <b>37% of residual <tt>v10</tt> failures (3.9% of all episodes)</b> remain 2.5–3.0 cm cross-track near-misses.",
            True,  # embed red-framed Rake 7202 thumbnail!
        ),
        (
            "2. Partial Observability of Unannounced Object Geometry &amp; Friction",
            "Because policies observe object centroid position and velocity without visual radius or tactile feedback, a <b>2 cm disk incurs <span foreground='#b91c1c'>−26.1 pp</span></b> (contact occurs 1 cm later than expected) and <b>low friction (μ = 0.4) incurs <span foreground='#b91c1c'>−10.7 pp</span></b> via post-push sliding. Recurrence provides no zero-shot advantage on yaw-unstable rectangles (<b>−2.6 pp</b> vs. shape-only).",
            False,
        ),
        (
            "3. Joint Domain-Randomization Sample Budget &amp; Statistical Power",
            "Simultaneously randomizing disk dynamics and omnidirectional path headings reduces success to <b><span foreground='#b91c1c'>66.7%</span> at 1,000 PPO iterations</b>; training curves gain +8.8 pp over iterations 800–1,000, indicating under-convergence rather than asymptotic capacity. Post-<tt>v5</tt> arms use <b>3 seeds</b> (5 in <tt>v15</tt>), limiting sensitivity below ~3 pp.",
            False,
        ),
        (
            "4. MuJoCo Warp Single-Contact Cap &amp; Hardware Transfer Gap",
            "MuJoCo Warp caps cylinder–mesh pairs to one contact point: across <b>312 scripted pushes on 104 tools</b>, median drift vs. native MuJoCo is <b>0.11–0.15 cm</b>, but <b><span foreground='#d97706'>11.9% (37 pushes)</span> diverge &gt; 1.0 cm</b> on faceted/cylindrical edges. Real deployment requires online depth-cloud segmentation under occlusion and physical actuator latency compensation.",
            False,
        ),
    ]

    for idx, (ltitle, lbody, has_rake) in enumerate(lim_items):
        col_i = idx % 2
        row_i = idx // 2
        bx = RX + PAD + col_i * (lim_w + lim_gap_x)
        by = cy + row_i * (lim_h + lim_gap_y)

        ctx.save()
        rounded_rect(ctx, bx, by, lim_w, lim_h, 10)
        ctx.set_source_rgb(*hex_rgb("#fffafa"))
        ctx.fill_preserve()
        ctx.set_source_rgba(*hex_rgb(C_FAIL), 0.35)
        ctx.set_line_width(1.3)
        ctx.stroke()
        rounded_rect(ctx, bx, by, lim_w, lim_h, 10)
        ctx.clip()
        ctx.rectangle(bx, by, 6.0, lim_h)
        ctx.set_source_rgb(*hex_rgb(C_FAIL))
        ctx.fill()
        ctx.restore()

        inner_w = lim_w - 26.0 - (112.0 if has_rake else 0.0)
        ly = by + 10.0
        ly += (
            draw_pango(
                ctx,
                f"<b>{ltitle}</b>",
                bx + 15.0,
                ly,
                lim_w - 26.0,
                font="Fira Sans Bold 16.0",
                color=C_FAIL,
            )
            + 5.0
        )
        draw_pango(
            ctx,
            lbody,
            bx + 15.0,
            ly,
            inner_w,
            font="Fira Sans 15.1",
            color="#1e293b",
            line_spacing=1.15,
        )
        if has_rake:
            rx_img = bx + lim_w - 108.0
            ry_img = by + 34.0
            draw_png(
                ctx,
                TOOLS / "tool_7202.png",
                rx_img,
                ry_img,
                96.0,
                104.0,
                radius=8,
                cover=True,
                border=C_FAIL,
                border_w=1.8,
            )
            draw_pango(
                ctx,
                "<b>Rake (7202): 55%</b>",
                rx_img - 6,
                ry_img + 106.0,
                108.0,
                font="Fira Sans Bold 11.5",
                color=C_FAIL,
                align=Pango.Alignment.CENTER,
            )

    cy += 2 * lim_h + lim_gap_y
    check_fit("06", cy, c6_y, c6_h)

    # =========================================================================
    # FULL-WIDTH PROMINENT CARD 07: CONCLUSIONS & HARDWARE TRANSFER (y = 3052..3276)
    # =========================================================================
    left_end = c3_y + c3_h
    right_end = c6_y + c6_h
    CONC_Y = max(left_end, right_end) + 18.0
    CONC_H = 228.0
    conc_cy = draw_card(
        ctx,
        M,
        CONC_Y,
        UW,
        CONC_H,
        "07",
        "CONCLUSIONS & HARDWARE TRANSFER PRIORITIES",
        "#1e3a8a",
        badge="Key Findings Across Protocols v2–v16",
        prominent=True,
    )

    conc_gap = 16.0
    conc_inner_w = UW - 2 * PAD
    cbox_w = (conc_inner_w - 2 * conc_gap) / 3.0
    cbox_h = 144.0

    conclusions = [
        (
            C_OURS,
            "#eef2ff",
            "1. Explicit Geometry vs. Adaptation Across Scale",
            "Under scarce diversity (16 tools), joint <span foreground='#4338ca'><b>PointNet64-XYZ + LSTM</b></span> outperforms single modalities (<b>+14–21 pp</b>) and two-phase RMA (<b>+14–26 pp</b>). Scaling to <b>≥ 64–256 stretched tools</b> lets feed-forward PointNet match joint conditioning on single-stem tools, whereas recurrence remains essential on <b>branched two-arm topologies (<span foreground='#15803d'>+44.8 pp</span>; 89.4% unseen, 87.1% out-of-gen.)</b>.",
        ),
        (
            C_MEM,
            "#f0fdfa",
            "2. Mechanistic Role of Short-Horizon Memory",
            "Shared-posture probes (<b>R²: −0.02 → 0.71</b> over <b>~1.0 s</b> of contact) and periodic hidden-state resets demonstrate that a <b>0.5–2.0 s</b> recurrent horizon filters <b>short-term contact dynamics</b> and executes coaxial search rather than storing static shape descriptors—acting as a <b>functional substitute for object-physics randomization (<span foreground='#4338ca'>89.0%</span> vs. <span foreground='#ea580c'>89.9%</span>)</b>.",
        ),
        (
            C_GAIN,
            "#f0fdf4",
            "3. Priority Directions for Real-Robot Transfer",
            "Residual deficits concentrate in unobserved 2 cm object radii (<span foreground='#b91c1c'><b>−26.1 pp</b></span>), multi-prong rake snagging (<b>68.9%</b>), and 1k-iteration joint-DR under-convergence (<b>66.7%</b>). Physical Franka deployment prioritizes <b>visual object-extent estimation</b>, online depth-cloud segmentation under occlusion, and <b>extended multi-task PPO budgets (&gt; 1,000 iterations)</b>.",
        ),
    ]

    for idx, (ccol, cbg, ctitle, cbody) in enumerate(conclusions):
        bx = M + PAD + idx * (cbox_w + conc_gap)
        by = conc_cy
        ctx.save()
        rounded_rect(ctx, bx, by, cbox_w, cbox_h, 10)
        ctx.set_source_rgb(*hex_rgb(cbg))
        ctx.fill_preserve()
        ctx.set_source_rgba(*hex_rgb(ccol), 0.42)
        ctx.set_line_width(1.4)
        ctx.stroke()
        rounded_rect(ctx, bx, by, cbox_w, cbox_h, 10)
        ctx.clip()
        ctx.rectangle(bx, by, 7.0, cbox_h)
        ctx.set_source_rgb(*hex_rgb(ccol))
        ctx.fill()
        ctx.restore()

        ty_c = by + 9.0
        ty_c += (
            draw_pango(
                ctx,
                f"<b>{ctitle}</b>",
                bx + 17.0,
                ty_c,
                cbox_w - 28.0,
                font="Fira Sans Bold 16.5",
                color=ccol,
            )
            + 4.0
        )
        draw_pango(
            ctx,
            cbody,
            bx + 17.0,
            ty_c,
            cbox_w - 28.0,
            font="Fira Sans 14.9",
            color="#0f172a",
            line_spacing=1.14,
        )
    check_fit("07", conc_cy + cbox_h, CONC_Y, CONC_H)

    # =========================================================================
    # COMPACT REFERENCES & STATISTICAL METHODOLOGY STRIP (y = 3288 .. 3344)
    # =========================================================================
    FOOT_Y = CONC_Y + CONC_H + 12.0
    FOOT_H = PAGE_H - FOOT_Y - 26.0

    ctx.save()
    rounded_rect(ctx, M, FOOT_Y, UW, FOOT_H, 10)
    ctx.set_source_rgb(*hex_rgb("#0f172a"))
    ctx.fill()
    ctx.restore()

    draw_pango(
        ctx,
        "<span foreground='#a78bfa'><b>REFERENCES &amp; STATISTICAL METHODOLOGY:</b></span>  "
        "<b>[1]</b> Qi et al., <i>PointNet: Deep Learning on Point Sets</i>, CVPR 2017.   "
        "<b>[2]</b> Kumar et al., <i>RMA: Rapid Motor Adaptation</i>, RSS 2021.   "
        "<b>[3]</b> Pinto et al., <i>Asymmetric Actor Critic for Robot Learning</i>, RSS 2018.\n"
        "<b>[4]</b> Rudin et al., <i>Massively Parallel Deep RL</i>, CoRL 2021.   "
        "<b>[5]</b> Ze et al., <i>3D Diffusion Policy</i>, RSS 2024.   "
        "<span foreground='#38bdf8'><b>|   Protocol Rigor:</b></span> 16 pre-registered protocols (<tt>protocol.py</tt>) · 16,384 GPU worlds · 256 frozen evaluation trajectories/tool · 95% bootstrap CIs.",
        M + 18.0,
        FOOT_Y + 9.0,
        UW - 36.0,
        font="Fira Sans 13.3",
        color="#cbd5e1",
        line_spacing=1.18,
    )

    surface.finish()
    print(
        f"left_end={left_end:.1f}, right_end={right_end:.1f}, CONC_Y={CONC_Y:.1f}, FOOT_Y={FOOT_Y:.1f}, FOOT_H={FOOT_H:.1f}, PAGE_H={PAGE_H:.1f}"
    )
    if FOOT_H < 48.0:
        overflows.append(f"Footer compressed ({FOOT_H:.1f} pt)")
    if overflows:
        raise AssertionError("Layout overflow detected:\n  " + "\n  ".join(overflows))
    print(f"SUCCESS: Wrote print-ready A0 Portrait PDF -> {OUT_PDF}")


if __name__ == "__main__":
    main()

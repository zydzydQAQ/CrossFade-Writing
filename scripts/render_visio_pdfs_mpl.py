#!/usr/bin/env python3
"""Render VisioCanvas diagrams (fig1, fig2, fig4, fig5) directly to crisp vector PDFs via Matplotlib + bundled Arial TTF.

Hooks `visio_xml_lib.ShapeCollector` so coordinates, fills, borders, dashes, arrowheads,
and rich text spans match the native .vsdx sources 1:1 without requiring LibreOffice.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
WRITING_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import visio_xml_lib as vlib


def _load_mpl() -> tuple[Any, Any, Any]:
    """Lazily import Matplotlib AFTER passing the memory gate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    for fname in ("arial.ttf", "arialbd.ttf"):
        fp = WRITING_ROOT / fname
        if fp.is_file():
            fm.fontManager.addfont(str(fp))
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.bf": "Arial:bold",
        "mathtext.it": "Arial",
        "mathtext.default": "rm",
    })
    return plt, mpatches, fm


def _linestyle(lp: int) -> Any:
    if lp == vlib.LP_SHDASH:
        return (0, (3.2, 1.8))
    if lp == vlib.LP_DOT:
        return (0, (1.2, 1.4))
    return "-"


def _format_spans(spans: list[tuple[str, bool, int]]) -> tuple[str, bool]:
    """Convert Visio RichSpan list into Arial-safe text with real mathtext subscripts/superscripts."""
    # Superscript digits confirmed present in ArialMT/Arial-BoldMT (zero non-Arial fallback)
    sup_map = str.maketrans("123", "¹²³")
    out_parts: list[str] = []
    any_bold = False
    all_bold = True
    for txt, is_b, pos in spans:
        if txt.strip():
            any_bold = any_bold or bool(is_b)
            all_bold = all_bold and bool(is_b)
        if pos == 1:
            out_parts.append(txt.translate(sup_map))
        elif pos == 2:
            # Render ASCII base+subscript via Arial-custom mathtext (identical to fig6 $F_{\mathrm{all}}$)
            # and keep Greek bases (e.g., α) outside mathtext with pure-ASCII subscript $_{g}$ so only ArialMT is used.
            cmd = r"\mathbf" if is_b else r"\mathrm"
            if (
                out_parts
                and len(out_parts[-1]) >= 2
                and out_parts[-1][-1] == "\u0302"
                and out_parts[-1][-2].isascii()
                and out_parts[-1][-2].isalpha()
                and txt.isascii()
                and txt.isalnum()
            ):
                base = out_parts[-1][-2]
                out_parts[-1] = out_parts[-1][:-2]
                out_parts.append(f"$\\hat{{{cmd}{{{base}}}}}_{{{cmd}{{{txt}}}}}$")
            elif (
                out_parts
                and out_parts[-1]
                and out_parts[-1][-1].isascii()
                and out_parts[-1][-1].isalpha()
                and txt.isascii()
                and txt.isalnum()
            ):
                base = out_parts[-1][-1]
                out_parts[-1] = out_parts[-1][:-1]
                out_parts.append(f"${cmd}{{{base}}}_{{{cmd}{{{txt}}}}}$")
            elif txt.isascii() and txt.isalnum():
                out_parts.append(f"$_{{{cmd}{{{txt}}}}}$")
            else:
                out_parts.append(f"_{txt}")
        else:
            out_parts.append(txt)
    return "".join(out_parts), all_bold


def _verify_pdf_fonts(pdf_path: Path) -> None:
    """Verify embedded PDF fonts contain ONLY subsetted ArialMT / Arial-BoldMT (if pdffonts exists)."""
    import subprocess
    try:
        out = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
    except FileNotFoundError:
        return
    lines = [ln.strip() for ln in out.splitlines()[2:] if ln.strip()]
    for ln in lines:
        parts = ln.split()
        font_name = parts[0].split("+")[-1]
        if font_name not in {"ArialMT", "Arial-BoldMT"}:
            raise RuntimeError(f"Non-Arial font embedded in {pdf_path}: {font_name}\n{out}")
        # Check subset column ('sub' is the 2nd yes/no flag, or '+' prefix on font name)
        if "+" not in parts[0]:
            raise RuntimeError(f"Unsubsetted font embedded in {pdf_path}: {parts[0]}\n{out}")


class RecordingCollector(vlib.ShapeCollector):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[tuple[str, dict[str, Any]]] = []

    def add_rect(self, *args: Any, **kwargs: Any) -> int:
        # Bind positional & keyword args cleanly (1:1 with visio_xml_lib.ShapeCollector.add_rect)
        keys = [
            "name_u", "x0", "y0", "x1", "y1", "fill_hex", "stroke_hex", "stroke_pt",
            "line_pattern", "line_cap", "corner_r", "text", "spans", "font_pt",
            "font_color", "bold", "horz_align", "vert_align", "sp_line",
            "margin_lr", "margin_tb", "margin_top", "margin_bot",
            "txt_dy", "txt_min_w", "txt_min_h", "lock_bg",
        ]
        rec = dict(zip(keys, args))
        rec.update(kwargs)
        self.ops.append(("rect", rec))
        return super().add_rect(*args, **kwargs)

    def add_circle(self, *args: Any, **kwargs: Any) -> int:
        keys = [
            "name_u", "cx", "cy", "r", "fill_hex", "stroke_hex", "stroke_pt",
            "text", "font_pt", "font_color", "bold", "txt_dy",
        ]
        rec = dict(zip(keys, args))
        rec.update(kwargs)
        self.ops.append(("circle", rec))
        return super().add_circle(*args, **kwargs)

    def add_line(self, *args: Any, **kwargs: Any) -> int:
        keys = [
            "name_u", "x1", "y1", "x2", "y2", "stroke_hex", "stroke_pt",
            "line_pattern", "line_cap", "end_arrow", "end_arrow_size",
        ]
        rec = dict(zip(keys, args))
        rec.update(kwargs)
        self.ops.append(("line", rec))
        return super().add_line(*args, **kwargs)

    def add_polygon(self, *args: Any, **kwargs: Any) -> int:
        keys = ["name_u", "pts", "fill_hex", "stroke_hex", "stroke_pt"]
        rec = dict(zip(keys, args))
        rec.update(kwargs)
        self.ops.append(("poly", rec))
        return super().add_polygon(*args, **kwargs)


def _draw_spans_or_text(ax: Any, rec: dict[str, Any], x0: float, y0: float, x1: float, y1: float, z: float = 1000.0) -> None:
    text = rec.get("text")
    spans = rec.get("spans")
    if not text and not spans:
        return
    fs = float(rec.get("font_pt", 7.0))
    col = rec.get("font_color", vlib.COL_TEXT)
    ha_i = int(rec.get("horz_align", 1))
    va_i = int(rec.get("vert_align", 1))
    mlr = float(rec.get("margin_lr") or 0.0)
    mtop = float(rec.get("margin_top") if rec.get("margin_top") is not None else (rec.get("margin_tb") or 0.0))
    mbot = float(rec.get("margin_bot") if rec.get("margin_bot") is not None else (rec.get("margin_tb") or 0.0))
    ha = {0: "left", 1: "center", 2: "right"}.get(ha_i, "center")
    va = {0: "top", 1: "center", 2: "bottom"}.get(va_i, "center")
    tx = (x0 + mlr) if ha == "left" else ((x1 - mlr) if ha == "right" else 0.5 * (x0 + x1))
    ty = (y1 - mtop) if va == "top" else ((y0 + mbot) if va == "bottom" else 0.5 * (y0 + y1))
    sp_line = rec.get("sp_line")
    ls_mult = abs(float(sp_line)) * 1.15 if sp_line is not None else 1.18

    if spans:
        # Split into lines preserving bold on line 0 when mixed (title + body callout)
        lines: list[list[tuple[str, bool, int]]] = [[]]
        for txt, is_b, pos in spans:
            parts = txt.split("\n")
            for idx, part in enumerate(parts):
                if idx > 0:
                    lines.append([])
                if part:
                    lines[-1].append((part, bool(is_b), int(pos)))
        # Render multi-line mixed bold cleanly line-by-line
        line_texts = []
        line_bolds = []
        for ln in lines:
            s_txt, s_bold = _format_spans(ln)
            line_texts.append(s_txt)
            line_bolds.append(s_bold)
        if len(set(line_bolds)) == 1:
            ax.text(
                tx, ty, "\n".join(line_texts),
                fontsize=fs, fontweight="bold" if line_bolds[0] else "normal",
                color=col, ha=ha, va=va, linespacing=ls_mult, zorder=z,
            )
        else:
            # Draw each line stacked vertically with exact line step in inches
            n_ln = len(line_texts)
            step_in = (fs / 72.0) * ls_mult * 1.05
            if va == "top":
                start_y = ty - 0.5 * (fs / 72.0)
            elif va == "bottom":
                start_y = ty + (n_ln - 0.5) * step_in
            else:
                start_y = ty + 0.5 * (n_ln - 1) * step_in
            for i, (lt, lb) in enumerate(zip(line_texts, line_bolds)):
                ax.text(
                    tx, start_y - i * step_in, lt,
                    fontsize=fs, fontweight="bold" if lb else "normal",
                    color=col, ha=ha, va="center", zorder=z,
                )
    else:
        ax.text(
            tx, ty, str(text),
            fontsize=fs, fontweight="bold" if rec.get("bold", False) else "normal",
            color=col, ha=ha, va=va, linespacing=ls_mult, zorder=z,
        )


def render_diagram(script_rel: str, fn_name: str, out_rel: str, plt: Any, mpatches: Any) -> Path:
    orig_cls = vlib.ShapeCollector
    vlib.ShapeCollector = RecordingCollector  # type: ignore[misc]
    try:
        mod_path = WRITING_ROOT / script_rel
        spec = importlib.util.spec_from_file_location(mod_path.stem, str(mod_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        canvas = getattr(mod, fn_name)()
    finally:
        vlib.ShapeCollector = orig_cls  # type: ignore[misc]

    fig = plt.figure(figsize=(canvas.page_w, canvas.page_h))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, canvas.page_w)
    ax.set_ylim(0.0, canvas.page_h)
    ax.axis("off")

    z = 1
    for kind, rec in canvas.sc.ops:
        z += 1
        if kind == "rect":
            x0, y0, x1, y1 = float(rec["x0"]), float(rec["y0"]), float(rec["x1"]), float(rec["y1"])
            w, h = x1 - x0, y1 - y0
            fc = rec.get("fill_hex")
            ec = rec.get("stroke_hex")
            lw = float(rec.get("stroke_pt", vlib.LW_BOX))
            lp = int(rec.get("line_pattern", vlib.LP_SOLID))
            cr = float(rec.get("corner_r", 0.0))
            if fc is not None or (ec is not None and lw > 0):
                if cr > 1e-4:
                    patch = mpatches.FancyBboxPatch(
                        (x0, y0), w, h,
                        boxstyle=f"round,pad=0,rounding_size={cr}",
                        facecolor=fc if fc is not None else "none",
                        edgecolor=ec if (ec is not None and lw > 0) else "none",
                        linewidth=lw if (ec is not None and lw > 0) else 0.0,
                        linestyle=_linestyle(lp),
                        zorder=z,
                    )
                else:
                    patch = mpatches.Rectangle(
                        (x0, y0), w, h,
                        facecolor=fc if fc is not None else "none",
                        edgecolor=ec if (ec is not None and lw > 0) else "none",
                        linewidth=lw if (ec is not None and lw > 0) else 0.0,
                        linestyle=_linestyle(lp),
                        zorder=z,
                    )
                ax.add_patch(patch)
            _draw_spans_or_text(ax, rec, x0, y0, x1, y1, z=z + 0.5)
        elif kind == "circle":
            cx, cy, r = float(rec["cx"]), float(rec["cy"]), float(rec["r"])
            fc = rec.get("fill_hex", "#FFFFFF")
            ec = rec.get("stroke_hex")
            lw = float(rec.get("stroke_pt", 0.45))
            c = mpatches.Circle(
                (cx, cy), r,
                facecolor=fc if fc is not None else "none",
                edgecolor=ec if (ec is not None and lw > 0) else "none",
                linewidth=lw if (ec is not None and lw > 0) else 0.0,
                zorder=z,
            )
            ax.add_patch(c)
            if rec.get("text"):
                dy = float(rec.get("txt_dy") or 0.0)
                ax.text(
                    cx, cy + dy * 0.15, str(rec["text"]),
                    fontsize=float(rec.get("font_pt", 7.0)),
                    fontweight="bold" if rec.get("bold", True) else "normal",
                    color=rec.get("font_color", "#FFFFFF"),
                    ha="center", va="center", zorder=z + 1,
                )
        elif kind == "line":
            ax.plot(
                [float(rec["x1"]), float(rec["x2"])],
                [float(rec["y1"]), float(rec["y2"])],
                color=rec.get("stroke_hex", "#000000"),
                linewidth=float(rec.get("stroke_pt", vlib.LW_ARROW)),
                linestyle=_linestyle(int(rec.get("line_pattern", vlib.LP_SOLID))),
                solid_capstyle="round",
                dash_capstyle="round",
                zorder=z,
            )
        elif kind == "poly":
            pts = [(float(px), float(py)) for px, py in rec["pts"]]
            fc = rec.get("fill_hex", "#000000")
            ec = rec.get("stroke_hex")
            lw = float(rec.get("stroke_pt", 0.0))
            p = mpatches.Polygon(
                pts, closed=True,
                facecolor=fc if fc is not None else "none",
                edgecolor=ec if (ec is not None and lw > 0) else "none",
                linewidth=lw if (ec is not None and lw > 0) else 0.0,
                zorder=z,
            )
            ax.add_patch(p)

    out_pdf = WRITING_ROOT / out_rel
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    print(f"[OK] Rendered Visio->PDF (subsetted Arial): {out_pdf} ({out_pdf.stat().st_size:,} bytes)")
    return out_pdf


def main() -> None:
    import argparse
    import subprocess

    parser = argparse.ArgumentParser(description="Render VisioCanvas diagrams (fig1, fig2, fig4, fig5) to vector PDFs.")
    parser.add_argument("--only", type=str, default="fig1,fig2,fig4,fig5", help="Comma-separated figure ids to render.")
    parser.add_argument("--force-mem", action="store_true", help="Bypass WSL free -m memory safety gate.")
    args = parser.parse_args()

    if not args.force_mem:
        out = subprocess.check_output(["free", "-m"], text=True)
        mem_avail, swap_total, swap_free = 0, 0, 0
        for line in out.splitlines():
            parts = line.split()
            if parts and parts[0] == "Mem:":
                mem_avail = int(parts[6])
            elif parts and parts[0] == "Swap:":
                swap_total = int(parts[1])
                swap_free = int(parts[3])
        print(f"[mem-gate] MemAvailable={mem_avail} MiB, SwapTotal={swap_total} MiB, SwapFree={swap_free} MiB")
        swap_tripped = (swap_total > 0 and swap_free < 512)
        if mem_avail < 1536 or swap_tripped:
            raise SystemExit(
                f"[BLOCKED] WSL memory gate tripped (MemAvailable={mem_avail} MiB < 1536 or "
                f"SwapFree={swap_free} MiB < 512 with SwapTotal={swap_total} MiB)."
            )

    targets = {
        "fig1": ("figure/01-introduction/visio/generate_fig1_visio.py", "build_fig1", "figure/01-introduction/fig1_intro_paradigm.pdf"),
        "fig2": ("figure/02-background/visio/generate_fig2_visio.py", "build_fig2", "figure/02-background/fig2_cptg_models.pdf"),
        "fig4": ("figure/04-design/visio/generate_fig4_visio.py", "build_fig4", "figure/04-design/fig4_architecture.pdf"),
        "fig5": ("figure/04-design/visio/generate_fig5_visio.py", "build_fig5", "figure/04-design/fig5_tripool_preempt.pdf"),
    }
    wanted = [tok.strip() for tok in args.only.split(",") if tok.strip()]
    plt, mpatches, _ = _load_mpl()
    for key in wanted:
        if key not in targets:
            raise ValueError(f"Unknown figure id: {key}")
        render_diagram(*targets[key], plt=plt, mpatches=mpatches)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate native editable OpenXML Visio (.vsdx) for Figure 1 of MorphServe (OSDI '27).

Canvas: 3.335 in x 2.55 in (240.12 pt x 183.60 pt) — exact USENIX single-column width.
Compares 3 stacked horizontal lanes:
  1. Static Colocation (Monolithic-DP / Prism+TetriServe)
  2. Static Disaggregation (Static-Fission / TwoStage-SHM)
  3. MorphServe (Ours — Elastic TriPool-VMM + Dual-Path + Layer-Chunk EDF)
"""

from __future__ import annotations

import sys
from pathlib import Path

VISIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = VISIO_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from visio_xml_lib import (  # noqa: E402
    BG_AMBER_MID,
    BG_AMBER_SOFT,
    BG_BLUE_MID,
    BG_GREEN_SOFT,
    BG_HEADER,
    BG_PURPLE_MID,
    BG_RED_MIST,
    BG_RED_SOFT,
    BG_REGION,
    BG_TEAL_MID,
    COL_AMBER,
    COL_BLUE,
    COL_BORDER,
    COL_BORDER_MUTED,
    COL_MUTED,
    COL_OURS,
    COL_PURPLE,
    COL_TEAL,
    COL_TEXT,
    LP_SHDASH,
    VisioCanvas,
)

OUT_VSDX = VISIO_DIR / "fig1_intro_paradigm.vsdx"


def build_fig1() -> VisioCanvas:
    c = VisioCanvas(
        width_in=3.335,
        height_in=2.55,
        title="Figure 1 - MorphServe Paradigm Comparison",
        page_name="Figure 1",
    )
    # 240.12 pt x 183.60 pt
    x_l, w_all = 2.5, 235.1

    # =========================================================================
    # LANE 1 (TOP): STATIC COLOCATION (y: 124.2 .. 181.6, h = 57.4 pt)
    # =========================================================================
    c.box_pt("Lane1_Frame", x_l, 124.2, w_all, 57.4, fc=BG_REGION, ec=COL_BORDER, lw=0.62, r_pt=1.6)
    c.box_pt(
        "Lane1_Header", x_l, 170.2, w_all, 11.4,
        fc=BG_HEADER, ec=COL_BORDER, lw=0.58, r_pt=1.0,
        text="1. Static Colocation (Monolithic-DP / Prism+TetriServe)",
        fs=7.1, bold=True, col=COL_TEXT, horz_align=0, margin_lr_pt=3.2,
    )

    # Left: 40 GB HBM bar + HoL timeline
    c.txt_pt(
        "Lane1_HBM_Lbl", 6.0, 164.4,
        "40 GB A100 HBM (27.5 GiB Weights)",
        fs=7.0, bold=False, col=COL_MUTED, ha="left", box_w_pt=132.0, box_h_pt=8.4,
    )
    c.box_pt(
        "Lane1_Und", 6.0, 146.2, 47.5, 13.8,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.55, r_pt=0.8,
        text="Und 14.2 GiB", fs=7.0, bold=True, col="#1E3A8A", margin_lr_pt=0.6,
    )
    c.box_pt(
        "Lane1_Gen", 54.3, 146.2, 47.5, 13.8,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.55, r_pt=0.8,
        text="Gen 12.2 GiB", fs=7.0, bold=True, col="#5B21B6", margin_lr_pt=0.6,
    )
    c.box_pt(
        "Lane1_KV_VAE", 102.6, 146.2, 35.5, 13.8,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.68, r_pt=0.8, lp=LP_SHDASH,
        text="KV+VAE!", fs=7.0, bold=True, col=COL_OURS, margin_lr_pt=0.5,
    )

    # Mini HoL timeline bar
    c.box_pt(
        "Lane1_DiT_Block", 6.0, 128.0, 85.5, 13.4,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.55, r_pt=0.8,
        text="DiT (289 ms) Blocks AR", fs=7.0, bold=False, col=COL_TEXT, margin_lr_pt=0.5,
    )
    c.box_pt(
        "Lane1_AR_Stall", 92.3, 128.0, 45.8, 13.4,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.60, r_pt=0.8,
        text="AR HoL Stall", fs=7.0, bold=True, col=COL_OURS, margin_lr_pt=0.5,
    )

    # Right failure callout
    c.box_pt(
        "Lane1_Issue", 141.0, 127.6, 93.8, 39.4,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.68, r_pt=1.2, lp=LP_SHDASH,
        spans=[
            ("OOM + Severe HoL\n", True, 0),
            ("38.7 GiB Peak -> OOM\n26-66 s TTFT | 442 ms TPOT", False, 0),
        ],
        fs=6.8, col=COL_TEXT, sp_line=-1.06, margin_lr_pt=0.6,
    )

    # =========================================================================
    # LANE 2 (MIDDLE): STATIC DISAGGREGATION (y: 63.2 .. 120.6, h = 57.4 pt)
    # =========================================================================
    c.box_pt("Lane2_Frame", x_l, 63.2, w_all, 57.4, fc=BG_REGION, ec=COL_BORDER, lw=0.62, r_pt=1.6)
    c.box_pt(
        "Lane2_Header", x_l, 109.2, w_all, 11.4,
        fc=BG_HEADER, ec=COL_BORDER, lw=0.58, r_pt=1.0,
        text="2. Static Disaggregation (Static-Fission / TwoStage-SHM)",
        fs=7.1, bold=True, col=COL_TEXT, horz_align=0, margin_lr_pt=3.2,
    )

    c.box_pt(
        "Lane2_UndPool", 6.0, 81.0, 46.5, 24.5,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.58, r_pt=1.0,
        text="Und Pool\n(4U:4G)", fs=7.0, bold=True, col="#1E3A8A",
    )
    c.arrow_pt("Lane2_ShipArrow", 53.0, 93.2, 90.0, 93.2, col=COL_AMBER, lw=0.95, lp=LP_SHDASH)
    c.txt_pt(
        "Lane2_ShipTop", 71.5, 100.8,
        "KV Ship", fs=7.0, bold=True, col=COL_AMBER, box_w_pt=36.0, box_h_pt=8.4,
    )
    c.txt_pt(
        "Lane2_ShipBot", 71.5, 85.4,
        "1.07 GB/s", fs=7.0, bold=False, col=COL_MUTED, box_w_pt=38.0, box_h_pt=8.4,
    )
    c.box_pt(
        "Lane2_GenPool", 90.5, 81.0, 47.6, 24.5,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.58, r_pt=1.0,
        text="Gen Pool\n(4U:4G)", fs=7.0, bold=True, col="#92400E",
    )

    c.box_pt(
        "Lane2_Note", 6.0, 66.5, 132.1, 11.6,
        fc="#FFFFFF", ec=COL_BORDER_MUTED, lw=0.45, r_pt=0.8,
        text="4U:4G Skew | 1.20 GiB Cross-Node KV",
        fs=7.0, bold=False, col=COL_MUTED, margin_lr_pt=0.6,
    )

    c.box_pt(
        "Lane2_Issue", 141.0, 66.6, 93.8, 39.4,
        fc=BG_AMBER_SOFT, ec=COL_AMBER, lw=0.68, r_pt=1.2, lp=LP_SHDASH,
        spans=[
            ("Rigid Split Bottleneck\n", True, 0),
            ("OOM DNF Under Skew;\n2.0x Lower Max QPS", False, 0),
        ],
        fs=7.0, col=COL_TEXT, sp_line=-1.06, margin_lr_pt=0.8,
    )

    # =========================================================================
    # LANE 3 (BOTTOM): MORPHSERVE (OURS) (y: 2.0 .. 59.6, h = 57.6 pt)
    # =========================================================================
    c.box_pt("Lane3_Frame", x_l, 2.0, w_all, 57.6, fc=BG_RED_MIST, ec=COL_OURS, lw=0.90, r_pt=1.6)
    c.box_pt(
        "Lane3_Header", x_l, 48.2, w_all, 11.4,
        fc=COL_OURS, ec=COL_OURS, lw=0.60, r_pt=1.0,
        text="3. MorphServe (Ours): Elastic VMM + Dual-Path + Chunk-EDF",
        fs=7.0, bold=True, col="#FFFFFF", horz_align=0, margin_lr_pt=3.2,
    )

    # Top: Elastic shared physical pool bar
    c.box_pt(
        "Lane3_Und", 6.0, 29.8, 22.5, 15.2,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.55, r_pt=0.8,
        text="Und", fs=7.0, bold=True, col="#1E3A8A", margin_lr_pt=0.4,
    )
    c.box_pt(
        "Lane3_Gen", 29.5, 29.8, 34.5, 15.2,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.65, r_pt=0.8, lp=LP_SHDASH,
        spans=[("Gen (α", True, 0), ("g", True, 2), (")", True, 0)],
        fs=7.0, col=COL_OURS, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Lane3_KV", 65.0, 29.8, 36.0, 15.2,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.55, r_pt=0.8,
        text="KV 2 MiB", fs=7.0, bold=True, col=COL_TEAL, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Lane3_VAE", 102.0, 29.8, 43.0, 15.2,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.55, r_pt=0.8,
        text="VAE 64 MiB", fs=7.0, bold=True, col="#92400E", margin_lr_pt=0.4,
    )

    # Bottom: Dual-Path + Layer-Chunk EDF pills
    c.box_pt(
        "Lane3_DualPath", 6.0, 5.8, 80.5, 21.0,
        fc="#FFFFFF", ec=COL_BLUE, lw=0.55, r_pt=1.0,
        text="Dual-Path Router\nShip <=13.2 MiB / Morph", fs=7.0, bold=False, col=COL_TEXT,
        sp_line=-1.04, margin_lr_pt=0.5,
    )
    c.box_pt(
        "Lane3_ChunkEDF", 87.5, 5.8, 60.5, 21.0,
        fc="#FFFFFF", ec=COL_TEAL, lw=0.55, r_pt=1.0,
        text="Layer-Chunk EDF\nk=3, 94.5 ms TPOT", fs=7.0, bold=False, col=COL_TEXT,
        sp_line=-1.04, margin_lr_pt=0.4,
    )

    # Right outcome callout
    c.box_pt(
        "Lane3_Gain", 149.8, 5.8, 85.0, 39.2,
        fc=BG_GREEN_SOFT, ec=COL_TEAL, lw=0.78, r_pt=1.2,
        spans=[
            ("0 OOM | 100% Surv.\n", True, 0),
            ("1.67x Max QPS (8.5x TTFT)\n3.1x 16-GPU Turn SLO", False, 0),
        ],
        fs=6.8, col=COL_TEXT, sp_line=-1.06, margin_lr_pt=0.4,
    )
    return c


def main() -> None:
    canvas = build_fig1()
    n_shapes = canvas.save_and_validate(OUT_VSDX)
    print(f"[OK] {OUT_VSDX} ({OUT_VSDX.stat().st_size:,} bytes, {n_shapes} shapes, XML validated)")


if __name__ == "__main__":
    main()

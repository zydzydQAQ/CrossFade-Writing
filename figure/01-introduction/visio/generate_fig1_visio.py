#!/usr/bin/env python3
"""Generate native editable OpenXML Visio (.vsdx) for Figure 1 of Crossfade (OSDI '27).

Canvas: 3.335 in x 2.55 in (240.12 pt x 183.60 pt) — exact USENIX single-column width.
Compares 3 stacked horizontal lanes:
  1. Static Colocation (Pin AR & DiT Experts in HBM)
  2. Static Disaggregation (Fixed AR & DiT Pools)
  3. Crossfade (Ours — Elastic Memory, Routing & Sub-Step Preemption)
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
        title="Figure 1 - Crossfade Paradigm Comparison",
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
        text="1. Static Colocation (Pin AR & DiT Experts in HBM)",
        fs=7.1, bold=True, col=COL_TEXT, horz_align=0, margin_lr_pt=3.2,
    )

    # Left: 40 GB HBM bar (27.5 GiB = 14.2 AR + 12.2 DiT + 1.1 ViT/VAE) + HoL timeline
    c.txt_pt(
        "Lane1_HBM_Lbl", 6.0, 164.4,
        "40 GB HBM (27.5 GiB: AR+DiT+ViT/VAE)",
        fs=6.5, bold=False, col=COL_MUTED, ha="left", box_w_pt=134.0, box_h_pt=8.4,
    )
    c.box_pt(
        "Lane1_Und", 6.0, 146.2, 40.0, 13.8,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.55, r_pt=0.8,
        text="AR 14.2", fs=6.9, bold=True, col="#1E3A8A", margin_lr_pt=0.4,
    )
    c.box_pt(
        "Lane1_Gen", 46.8, 146.2, 34.4, 13.8,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.55, r_pt=0.8,
        text="DiT 12.2", fs=6.9, bold=True, col="#5B21B6", margin_lr_pt=0.3,
    )
    c.box_pt(
        "Lane1_ViTVAE", 82.0, 146.2, 22.0, 13.8,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.55, r_pt=0.8,
        text="1.1", fs=6.8, bold=True, col="#92400E", margin_lr_pt=0.3,
    )
    c.box_pt(
        "Lane1_KV_VAE", 104.8, 146.2, 33.3, 13.8,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.68, r_pt=0.8, lp=LP_SHDASH,
        text="KV+VAE!", fs=6.8, bold=True, col=COL_OURS, margin_lr_pt=0.3,
    )

    # Mini HoL timeline bar
    c.box_pt(
        "Lane1_DiT_Block", 6.0, 128.0, 85.5, 13.4,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.55, r_pt=0.8,
        text="DiT Step (279 ms)", fs=6.9, bold=False, col=COL_TEXT, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Lane1_AR_Stall", 92.3, 128.0, 45.8, 13.4,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.60, r_pt=0.8,
        text="AR HoL Stall", fs=6.9, bold=True, col=COL_OURS, margin_lr_pt=0.4,
    )

    # Right failure callout
    c.box_pt(
        "Lane1_Issue", 141.0, 127.6, 93.8, 39.4,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.68, r_pt=1.2, lp=LP_SHDASH,
        spans=[
            ("OOM + Severe HoL\n", True, 0),
            ("38.7+ GiB Res. → OOM\n279 ms Step > 101 ms SLO", False, 0),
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
        text="2. Static Disaggregation (Fixed AR & DiT Pools)",
        fs=7.1, bold=True, col=COL_TEXT, horz_align=0, margin_lr_pt=3.2,
    )

    c.box_pt(
        "Lane2_UndPool", 6.0, 81.0, 46.5, 24.5,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.58, r_pt=1.0,
        text="AR Pool\n(Fixed GPUs)", fs=6.9, bold=True, col="#1E3A8A",
    )
    c.arrow_pt("Lane2_ShipArrow", 53.0, 93.2, 90.0, 93.2, col=COL_AMBER, lw=0.95, lp=LP_SHDASH)
    c.txt_pt(
        "Lane2_ShipTop", 71.5, 100.8,
        "KV Ship", fs=7.0, bold=True, col=COL_AMBER, box_w_pt=36.0, box_h_pt=8.4,
    )
    c.txt_pt(
        "Lane2_ShipBot", 71.5, 85.4,
        "PCIe / Eth", fs=6.8, bold=False, col=COL_MUTED, box_w_pt=38.0, box_h_pt=8.4,
    )
    c.box_pt(
        "Lane2_GenPool", 90.5, 81.0, 47.6, 24.5,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.58, r_pt=1.0,
        text="DiT Pool\n(Fixed GPUs)", fs=6.9, bold=True, col="#92400E",
    )

    c.box_pt(
        "Lane2_Note", 6.0, 66.5, 132.1, 11.6,
        fc="#FFFFFF", ec=COL_BORDER_MUTED, lw=0.45, r_pt=0.8,
        text="Rigid Split Strands GPUs Under Skew",
        fs=6.7, bold=False, col=COL_MUTED, margin_lr_pt=0.5,
    )

    c.box_pt(
        "Lane2_Issue", 141.0, 66.6, 93.8, 39.4,
        fc=BG_AMBER_SOFT, ec=COL_AMBER, lw=0.68, r_pt=1.2, lp=LP_SHDASH,
        spans=[
            ("Rigid Split Bottleneck\n", True, 0),
            ("Multi-GiB KV Stalls;\nGPU Stranding on Skew", False, 0),
        ],
        fs=6.9, col=COL_TEXT, sp_line=-1.06, margin_lr_pt=0.8,
    )

    # =========================================================================
    # LANE 3 (BOTTOM): CROSSFADE (OURS) (y: 2.0 .. 59.6, h = 57.6 pt)
    # =========================================================================
    c.box_pt("Lane3_Frame", x_l, 2.0, w_all, 57.6, fc=BG_RED_MIST, ec=COL_OURS, lw=0.90, r_pt=1.6)
    c.box_pt(
        "Lane3_Header", x_l, 48.2, w_all, 11.4,
        fc=COL_OURS, ec=COL_OURS, lw=0.60, r_pt=1.0,
        text="3. Crossfade (Ours): Elastic Memory, Routing & Preemption",
        fs=7.0, bold=True, col="#FFFFFF", horz_align=0, margin_lr_pt=3.2,
    )

    # Top: Elastic shared physical pool bar (AR 14.2 GiB vs DiT 12.2 GiB visually proportionate, aligned to x=141.0)
    c.box_pt(
        "Lane3_Und", 6.0, 29.8, 39.0, 15.2,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.55, r_pt=0.8,
        text="AR 14.2\n(Resident)", fs=6.4, bold=True, col="#1E3A8A",
        sp_line=-0.96, margin_lr_pt=0.2,
    )
    c.box_pt(
        "Lane3_Gen", 45.9, 29.8, 33.5, 15.2,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.65, r_pt=0.8, lp=LP_SHDASH,
        text="DiT 12.2\n(Elastic)", fs=6.4, bold=True, col=COL_OURS,
        sp_line=-0.96, margin_lr_pt=0.2,
    )
    c.box_pt(
        "Lane3_KV", 80.3, 29.8, 28.5, 15.2,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.55, r_pt=0.8,
        text="KV\n2 MiB", fs=6.4, bold=True, col=COL_TEAL,
        sp_line=-0.96, margin_lr_pt=0.2,
    )
    c.box_pt(
        "Lane3_VAE", 109.7, 29.8, 29.5, 15.2,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.55, r_pt=0.8,
        text="VAE\n64 MiB", fs=6.4, bold=True, col="#92400E",
        sp_line=-0.96, margin_lr_pt=0.2,
    )

    # Bottom: Elastic Router + Sub-Step Preemption pills
    c.box_pt(
        "Lane3_DualPath", 6.0, 5.8, 66.5, 21.0,
        fc="#FFFFFF", ec=COL_BLUE, lw=0.55, r_pt=1.0,
        text="Elastic Router\nShip vs. Local Exec.", fs=6.8, bold=False, col=COL_TEXT,
        sp_line=-1.04, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Lane3_ChunkEDF", 73.5, 5.8, 65.7, 21.0,
        fc="#FFFFFF", ec=COL_TEAL, lw=0.55, r_pt=1.0,
        text="Sub-Step Preempt\nk-Layer + Coalesce", fs=6.8, bold=False, col=COL_TEXT,
        sp_line=-1.04, margin_lr_pt=0.4,
    )

    # Right outcome callout (exact x=141.0, w=93.8 alignment with Lanes 1-2)
    c.box_pt(
        "Lane3_Gain", 141.0, 5.8, 93.8, 39.2,
        fc=BG_GREEN_SOFT, ec=COL_TEAL, lw=0.78, r_pt=1.2,
        spans=[
            ("0 OOM | 100% Surv.\n", True, 0),
            ("1.33× RPS (Swap/vLLM)\nLossless (B=1 Exact)", False, 0),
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

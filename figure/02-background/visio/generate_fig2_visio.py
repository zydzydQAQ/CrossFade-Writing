#!/usr/bin/env python3
"""Generate native editable OpenXML Visio (.vsdx) for Figure 2 of Crossfade (OSDI '27).

Canvas: 3.335 in x 2.25 in (240.12 pt x 162.00 pt) — exact USENIX single-column width.
Two clean panels with bottom sub-captions strictly below each panel:
  (a) Tightly Coupled MoT (BAGEL-7B-MoT, L=28): multi-GiB KV & 3-way CFG + loopback
  (b) Semantic-Bridge MLLM-DiT (InternVL-U, L=20): 0.44 MiB compact semantic bridge (24 MiB x-node bench)
"""

from __future__ import annotations

import sys
from pathlib import Path

VISIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = VISIO_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from visio_xml_lib import (  # noqa: E402
    BG_AMBER_MID,
    BG_BLUE_MID,
    BG_PURPLE_MID,
    BG_RED_SOFT,
    BG_REGION,
    BG_TEAL_MID,
    BG_TEAL_SOFT,
    COL_AMBER,
    COL_BLUE,
    COL_BORDER,
    COL_MUTED,
    COL_OURS,
    COL_PURPLE,
    COL_TEAL,
    COL_TEXT,
    LP_SHDASH,
    VisioCanvas,
)

OUT_VSDX = VISIO_DIR / "fig2_cptg_models.vsdx"


def build_fig2() -> VisioCanvas:
    c = VisioCanvas(
        width_in=3.335,
        height_in=2.25,
        title="Figure 2 - Unified Multimodal CPTG Archetypes",
        page_name="Figure 2",
    )
    # 240.12 pt x 162.00 pt
    x_l, w_all = 2.5, 235.1

    # =========================================================================
    # PANEL (a): TIGHTLY COUPLED MoT (BAGEL-7B-MoT, L=28)
    # Frame y: 94.0 .. 159.5 (h = 65.5 pt), Subcaption strictly below at y = 87.8
    # =========================================================================
    c.box_pt("PanelA_Frame", x_l, 94.0, w_all, 65.5, fc=BG_REGION, ec=COL_BORDER, lw=0.62, r_pt=1.5)

    # Row of 4 pipeline stages (y: 129.0 .. 156.0, h = 27.0 pt)
    c.box_pt(
        "PanelA_Und", 6.0, 129.0, 47.0, 27.0,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.60, r_pt=1.0,
        spans=[("Und Expert\n", True, 0), ("14.2 GiB\nAR / Prefill", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.5,
    )
    c.arrow_pt("PanelA_A1", 53.2, 142.5, 60.8, 142.5, col=COL_OURS, lw=0.90, head_l_pt=2.8, head_w_pt=2.3)

    c.box_pt(
        "PanelA_KV", 61.0, 129.0, 72.0, 27.0,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.82, r_pt=1.0,
        spans=[("Shared Multi-GiB KV\n", True, 0), ("4.9–976 MiB (4-Turn)\n3-Way CFG Prefix", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.5,
    )
    c.arrow_pt("PanelA_A2", 133.2, 142.5, 140.8, 142.5, col=COL_OURS, lw=0.90, head_l_pt=2.8, head_w_pt=2.3)

    c.box_pt(
        "PanelA_Gen", 141.0, 129.0, 47.0, 27.0,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.60, r_pt=1.0,
        spans=[("Gen Expert\n", True, 0), ("12.2 GiB\nDiT Flow", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.5,
    )
    c.arrow_pt("PanelA_A3", 188.2, 142.5, 195.8, 142.5, col=COL_AMBER, lw=0.90, head_l_pt=2.8, head_w_pt=2.3)

    c.box_pt(
        "PanelA_VAE", 196.0, 129.0, 38.3, 27.0,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.60, r_pt=1.0,
        spans=[("VAE\n", True, 0), ("0.9–7.0 GiB\nSpike", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )

    # Multi-turn loopback path below stages
    c.polyline_arrow_pt(
        "PanelA_Loopback",
        [(215.1, 129.0), (215.1, 118.5), (29.5, 118.5), (29.5, 129.0)],
        col=COL_OURS, lw=0.80, lp=LP_SHDASH, head_l_pt=2.8, head_w_pt=2.3,
    )
    c.txt_pt(
        "PanelA_LoopLbl", 122.3, 122.8,
        "Multi-Turn Loopback (ViT + VAE Re-Encode)",
        fs=7.0, bold=False, col=COL_OURS, box_w_pt=160.0, box_h_pt=8.4,
    )

    # CPTG takeaway pill inside Panel (a)
    c.box_pt(
        "PanelA_Takeaway", 6.0, 97.2, 228.3, 15.2,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.60, r_pt=1.0, lp=LP_SHDASH,
        spans=[
            ("Heavy S", True, 0), ("kv", True, 2),
            (" (≤1 GiB) → Path B + CoW + Loopback", True, 0),
        ],
        fs=7.0, col="#991B1B", margin_lr_pt=0.6,
    )

    # Sub-caption (a) strictly BELOW Panel (a)
    c.txt_pt(
        "Subcap_A", 120.06, 87.8,
        "(a) Tightly Coupled MoT (BAGEL-7B-MoT, L=28, 27.5 GiB)",
        fs=7.2, bold=True, col=COL_TEXT, box_w_pt=235.0, box_h_pt=9.5,
    )

    # =========================================================================
    # PANEL (b): SEMANTIC-BRIDGE MLLM-DiT (InternVL-U, L=20)
    # Frame y: 14.0 .. 79.5 (h = 65.5 pt), Subcaption strictly below at y = 7.6
    # =========================================================================
    c.box_pt("PanelB_Frame", x_l, 14.0, w_all, 65.5, fc=BG_REGION, ec=COL_BORDER, lw=0.62, r_pt=1.5)

    # Row of 4 pipeline stages (y: 49.0 .. 76.0, h = 27.0 pt)
    c.box_pt(
        "PanelB_MLLM", 6.0, 49.0, 51.0, 27.0,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.60, r_pt=1.0,
        spans=[("MLLM Und\n", True, 0), ("3.91 GiB\nAR / Prefill", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )
    c.arrow_pt("PanelB_A1", 57.2, 62.5, 64.3, 62.5, col=COL_TEAL, lw=0.90, head_l_pt=2.8, head_w_pt=2.3)

    c.box_pt(
        "PanelB_Bridge", 64.5, 49.0, 74.5, 27.0,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.82, r_pt=1.0,
        spans=[
            ("Semantic Bridge\n", True, 0),
            ("S", False, 0), ("br", False, 2), (" = 0.44 MiB\n(24 MiB x-node)", False, 0),
        ],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )
    c.arrow_pt("PanelB_A2", 139.2, 62.5, 146.3, 62.5, col=COL_TEAL, lw=0.90, head_l_pt=2.8, head_w_pt=2.3)

    c.box_pt(
        "PanelB_DiT", 146.5, 49.0, 49.5, 27.0,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.60, r_pt=1.0,
        spans=[("DiT Decoder\n", True, 0), ("L=20 Layers\n4.25 GiB", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )
    c.arrow_pt("PanelB_A3", 196.2, 62.5, 203.3, 62.5, col=COL_AMBER, lw=0.90, head_l_pt=2.8, head_w_pt=2.3)

    c.box_pt(
        "PanelB_VAE", 203.5, 49.0, 30.8, 27.0,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.60, r_pt=1.0,
        spans=[("VAE\n", True, 0), ("Image\nOut", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )

    c.txt_pt(
        "PanelB_DecoupledNote", 120.06, 40.4,
        "Decoupled Stages (8.16 GiB tot.): Zero Multi-GiB KV Coupling",
        fs=7.0, bold=False, col=COL_MUTED, box_w_pt=228.0, box_h_pt=9.0,
    )

    c.box_pt(
        "PanelB_Takeaway", 6.0, 17.5, 228.3, 16.5,
        fc=BG_TEAL_SOFT, ec=COL_TEAL, lw=0.60, r_pt=1.0, lp=LP_SHDASH,
        spans=[
            ("Tiny S", True, 0), ("br", True, 2),
            (" < S", True, 0), ("exp", True, 2),
            (" → Ship / Local-Hot (40 GB) or Morph (12 GiB)", True, 0),
        ],
        fs=6.6, col=COL_TEAL, margin_lr_pt=0.5,
    )

    # Sub-caption (b) strictly BELOW Panel (b)
    c.txt_pt(
        "Subcap_B", 120.06, 7.6,
        "(b) Semantic-Bridge MLLM-DiT (InternVL-U, L=20, 8.16 GiB)",
        fs=7.2, bold=True, col=COL_TEXT, box_w_pt=235.0, box_h_pt=9.5,
    )
    return c


def main() -> None:
    canvas = build_fig2()
    n_shapes = canvas.save_and_validate(OUT_VSDX)
    print(f"[OK] {OUT_VSDX} ({OUT_VSDX.stat().st_size:,} bytes, {n_shapes} shapes, XML validated)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate native editable OpenXML Visio (.vsdx) for Figure 5 of Crossfade (OSDI '27).

Canvas: 7.000 in x 2.55 in (504.00 pt x 183.60 pt) — exact USENIX double-column width.
Two side-by-side panels with bold sub-captions strictly below each panel:
  (a) TriPool-VMM 3-Arena Dual-Tier (2 MiB / 64 MiB) Page Sharing & Scoped-VAE Drop-Clean
  (b) Deterministic Layer-Chunk EDF Preemption + Anti-Phase [B, d] Coalescing Timeline
      vs. Non-Preemptive FCFS & Step-Level Preemption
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
    BG_BAR,
    BG_BLUE_MID,
    BG_GREEN_SOFT,
    BG_PURPLE_MID,
    BG_PURPLE_SOFT,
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

OUT_VSDX = VISIO_DIR / "fig5_tripool_preempt.vsdx"


def build_fig5() -> VisioCanvas:
    c = VisioCanvas(
        width_in=7.000,
        height_in=2.55,
        title="Figure 5 - TriPool-VMM & Layer-Chunk EDF Preemption",
        page_name="Figure 5",
    )
    # 504.00 pt x 183.60 pt

    # =========================================================================
    # PANEL (a): TRIPOOL-VMM DUAL-TIER PAGE SHARING & SCOPED-VAE DROP-CLEAN
    # Frame x: 2.5 .. 248.5 (w=246.0), y: 14.5 .. 181.6 (h=167.1)
    # =========================================================================
    c.box_pt("PanelA_Frame", 2.5, 14.5, 246.0, 167.1, fc=BG_REGION, ec=COL_BORDER, lw=0.65, r_pt=1.6)

    # Top title banner inside Panel (a)
    c.txt_pt(
        "PanelA_TopLbl", 125.5, 175.8,
        "Three Virtual Arenas Sharing One Dual-Tier Physical HBM Pool",
        fs=7.1, bold=True, col=COL_TEXT, box_w_pt=235.0, box_h_pt=8.6,
    )

    # Left column: 3 Virtual Address Arenas (matching Section 4.1 numbering: A1 KV, A2 VAE, A3 Expert)
    c.box_pt(
        "PanelA_Arena1", 6.0, 147.8, 78.5, 21.8,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.62, r_pt=1.0,
        spans=[
            ("Arena 1: KV Cache\n", True, 0),
            ("P", False, 0), ("f", False, 2), ("=2 MiB Split K/V", False, 0),
        ],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )
    c.box_pt(
        "PanelA_Arena2", 6.0, 122.4, 78.5, 21.8,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.62, r_pt=1.0,
        spans=[
            ("Arena 2: Scoped VAE\n", True, 0),
            ("P", False, 0), ("s", False, 2), ("=16/64 MiB Scratch", False, 0),
        ],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )
    c.box_pt(
        "PanelA_Arena3", 6.0, 97.0, 78.5, 21.8,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.62, r_pt=1.0,
        spans=[("Arena 3: Expert Cache\n", True, 0), ("28L × 448 MiB (0-D2H)", False, 0)],
        fs=6.9, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )

    # Center column: Dual-Tier Physical Pool (x: 95.0 .. 161.5, w = 66.5, y: 97.0 .. 169.6)
    c.box_pt(
        "PanelA_PhysPool", 95.0, 97.0, 66.5, 72.6,
        fc="#FFFFFF", ec=COL_BORDER, lw=0.65, r_pt=1.2,
        text="Physical HBM Pool", fs=7.0, bold=True, col=COL_TEXT,
        horz_align=1, vert_align=0, margin_top_pt=1.5,
    )
    c.box_pt(
        "PanelA_Fine", 98.0, 138.0, 60.5, 21.0,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.55, r_pt=0.9,
        spans=[("2 MiB Fine\n", True, 0), ("84 μs / page", False, 0)],
        fs=7.0, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )
    # Offset bidirectional arrow to left of label so shaft never cuts through text
    c.arrow_pt("PanelA_CarveArr", 103.5, 137.8, 103.5, 122.2, col=COL_TEAL, lw=0.80, head_l_pt=2.4, head_w_pt=2.0, bidir=True)
    c.txt_pt("PanelA_CarveLbl", 134.5, 130.0, "Carve / Bundle", fs=6.6, bold=True, col=COL_TEAL, box_w_pt=48.0, box_h_pt=8.2)
    c.box_pt(
        "PanelA_Super", 98.0, 100.5, 60.5, 21.5,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.55, r_pt=0.9,
        spans=[("64 MiB Super\n", True, 0), ("0.66 ms / 512 MiB", False, 0)],
        fs=6.8, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )

    # Right column: Two stacked Host DRAM pools (x: 185.5 .. 245.0, w = 59.5)
    # Top right: Host Pinned RAM for bidirectional 2 MiB KV swap
    c.box_pt(
        "PanelA_HostKV", 185.5, 135.5, 59.5, 34.1,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.60, r_pt=1.2,
        spans=[
            ("Host Pinned KV\n", True, 0),
            ("40 GB: 1.0/0.99\nQuota: 0.85/0.65\nWM Swap", False, 0),
        ],
        fs=6.4, col=COL_TEXT, sp_line=-1.02, margin_lr_pt=0.3,
    )
    # Bottom right: Read-only NUMA memfd Host Mirror (one-way H2D reload into 64 MiB Super; Drop-Clean has 0 D2H!)
    c.box_pt(
        "PanelA_Mirror", 185.5, 97.0, 59.5, 35.5,
        fc=BG_PURPLE_SOFT, ec=COL_PURPLE, lw=0.62, r_pt=1.2,
        spans=[
            ("NUMA memfd\nHost Mirror\n", True, 0),
            ("12.21 GiB Clean\n12.3 GB/s H2D", False, 0),
        ],
        fs=6.8, col=COL_TEXT, sp_line=-1.04, margin_lr_pt=0.4,
    )

    # Remap arrows: Arenas -> Physical Pool (zero crossings!)
    c.arrow_pt("PanelA_Map1", 84.7, 158.0, 94.8, 150.0, col=COL_TEAL, lw=0.82, head_l_pt=2.6, head_w_pt=2.1)
    c.arrow_pt("PanelA_Map2", 84.7, 133.0, 94.8, 115.0, col=COL_AMBER, lw=0.82, lp=LP_SHDASH, head_l_pt=2.6, head_w_pt=2.1)
    c.arrow_pt("PanelA_Map3", 84.7, 108.0, 94.8, 108.0, col=COL_OURS, lw=0.82, head_l_pt=2.6, head_w_pt=2.1)

    # Physical Pool <-> Host DRAM arrows (factually accurate directions, 24 pt clear channel!)
    # 1. Bidirectional KV swap between 2 MiB Fine and Host Pinned RAM
    c.arrow_pt("PanelA_KVSwap", 161.7, 148.5, 185.3, 148.5, col=COL_TEAL, lw=0.85, head_l_pt=2.5, head_w_pt=2.0, bidir=True)
    c.txt_pt("PanelA_KVSwapLbl", 173.5, 155.2, "Swap", fs=6.4, bold=True, col=COL_TEAL, box_w_pt=22.0, box_h_pt=7.5)
    # 2. One-way H2D reload FROM NUMA memfd Host Mirror INTO 64 MiB Super (Zero D2H writeback!)
    c.arrow_pt("PanelA_H2D", 185.3, 111.5, 161.7, 111.5, col=COL_PURPLE, lw=0.88, head_l_pt=2.6, head_w_pt=2.1)
    c.txt_pt("PanelA_H2DLbl", 173.5, 118.2, "H2D", fs=6.4, bold=True, col=COL_PURPLE, box_w_pt=22.0, box_h_pt=7.5)
    c.txt_pt("PanelA_NoD2HLbl", 173.5, 104.2, "0-D2H", fs=6.0, bold=True, col=COL_OURS, box_w_pt=23.0, box_h_pt=7.2)

    # Bottom lifecycle strip inside Panel (a): Scoped-VAE Drop-Clean (y: 19.0 .. 90.5)
    c.box_pt(
        "PanelA_VAE_Frame", 6.5, 19.0, 238.0, 71.5,
        fc="#FFFFFF", ec=COL_BORDER_MUTED, lw=0.58, r_pt=1.2,
        spans=[
            ("Scoped-VAE Lifecycle (1024", True, 0),
            ("2", True, 1),
            (" Spike +3.5–7.0 GiB, 0 OOM)", True, 0),
        ],
        fs=7.0, col=COL_TEXT, horz_align=1, vert_align=0, margin_top_pt=1.8,
    )
    c.box_pt(
        "PanelA_Step1", 10.5, 23.8, 70.5, 52.5,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.58, r_pt=1.0,
        spans=[
            ("1. Drop-Clean\n", True, 0),
            ("Unmap Tail\nα", False, 0), ("g", False, 2), (": 1.0→0.25\n~2.0 ms\n(Zero D2H)", False, 0),
        ],
        fs=7.0, col=COL_TEXT, sp_line=-1.05, margin_lr_pt=0.4,
    )
    c.arrow_pt("PanelA_S12", 81.2, 50.0, 90.2, 50.0, col=COL_OURS, lw=0.85, head_l_pt=2.6, head_w_pt=2.1)

    c.box_pt(
        "PanelA_Step2", 90.5, 23.8, 70.5, 52.5,
        fc=BG_AMBER_SOFT, ec=COL_AMBER, lw=0.58, r_pt=1.0,
        spans=[
            ("2. VAE Spike\n", True, 0),
            ("Map 64 MiB Super\n5.39 ms / 4 GiB\n35.5× vs 2 MiB\nZero Overflow", False, 0),
        ],
        fs=7.0, col=COL_TEXT, sp_line=-1.05, margin_lr_pt=0.4,
    )
    c.arrow_pt("PanelA_S23", 161.2, 50.0, 170.2, 50.0, col=COL_TEAL, lw=0.85, head_l_pt=2.6, head_w_pt=2.1)

    c.box_pt(
        "PanelA_Step3", 170.5, 23.8, 70.0, 52.5,
        fc=BG_GREEN_SOFT, ec=COL_TEAL, lw=0.58, r_pt=1.0,
        spans=[
            ("3. Restore H2D\n", True, 0),
            ("Async Stream\n805 ms Hid.\n(91.1% at α", False, 0), ("g", False, 2), ("=0.25)\nBit-Exact", False, 0),
        ],
        fs=7.0, col=COL_TEXT, sp_line=-1.05, margin_lr_pt=0.4,
    )

    # Bottom sub-caption (a) strictly BELOW Panel (a)
    c.txt_pt(
        "Subcap_A", 125.5, 7.2,
        "(a) TriPool-VMM Dual-Tier Sharing & Scoped-VAE Drop-Clean",
        fs=7.2, bold=True, col=COL_TEXT, box_w_pt=244.0, box_h_pt=9.5,
    )

    # =========================================================================
    # PANEL (b): LAYER-CHUNK EDF PREEMPTION & [B, d] COALESCING TIMELINE
    # Frame x: 255.5 .. 501.5 (w=246.0), y: 14.5 .. 181.6 (h=167.1)
    # =========================================================================
    c.box_pt("PanelB_Frame", 255.5, 14.5, 246.0, 167.1, fc=BG_REGION, ec=COL_BORDER, lw=0.65, r_pt=1.6)

    # Legend strip at top of Panel (b)
    c.box_pt("PanelB_LegBg", 259.5, 166.8, 238.0, 11.4, fc=BG_BAR, ec=COL_BORDER_MUTED, lw=0.45, r_pt=0.9)
    c.box_pt("PanelB_SwDiT", 263.0, 169.3, 8.5, 6.4, fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.50)
    c.txt_pt("PanelB_SwDiTLbl", 273.5, 172.5, "DiT Layers", fs=7.0, ha="left", box_w_pt=40.0, box_h_pt=8.2)

    c.box_pt("PanelB_SwAR", 314.5, 169.3, 8.5, 6.4, fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.50)
    c.txt_pt("PanelB_SwARLbl", 325.0, 172.5, "AR [B, d]", fs=7.0, ha="left", box_w_pt=38.0, box_h_pt=8.2)

    c.box_pt("PanelB_SwMiss", 365.5, 169.3, 8.5, 6.4, fc=BG_RED_SOFT, ec=COL_OURS, lw=0.55)
    c.txt_pt("PanelB_SwMissLbl", 376.0, 172.5, "SLO Miss", fs=7.0, ha="left", box_w_pt=40.0, box_h_pt=8.2)

    c.line_pt("PanelB_SwTick", 420.5, 168.8, 420.5, 176.2, col=COL_OURS, lw=1.10)
    c.txt_pt("PanelB_SwTickLbl", 424.5, 172.5, "Layer Yield", fs=7.0, ha="left", box_w_pt=46.0, box_h_pt=8.2)

    tx0 = 313.0  # Timeline X start (width = 182 pt -> x: 313..495)

    # --- Track 1: Non-Preemptive FCFS (y: 131.0 .. 164.0) ---
    c.txt_pt("Track1_Lbl", 285.0, 152.0, "FCFS\n(No Preempt)", fs=7.0, bold=True, col=COL_TEXT, box_w_pt=50.0, box_h_pt=18.0)
    c.box_pt(
        "Track1_DiT", tx0, 145.5, 146.0, 16.5,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.58, r_pt=0.8,
        text="DiT 20-Step Run (5,017 ms, // broken scale)", fs=6.7, bold=False, col=COL_TEXT,
    )
    c.box_pt(
        "Track1_AR", tx0 + 146.8, 145.5, 35.2, 16.5,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.58, r_pt=0.8,
        text="AR1+2", fs=7.0, bold=True, col="#1E3A8A",
    )
    c.box_pt(
        "Track1_Stall", tx0, 131.0, 182.0, 12.2,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.55, r_pt=0.8, lp=LP_SHDASH,
        text="AR Blocked Behind Full DiT: TTFT max = 4,616 ms",
        fs=7.0, bold=True, col=COL_OURS,
    )

    # --- Track 2: Step-Level Preempt (y: 90.0 .. 125.0; true-to-scale at 0.295 pt/ms: 286 ms = 84.4 pt) ---
    c.txt_pt("Track2_Lbl", 285.0, 111.0, "Step-Preempt\n(Prism/Tetri.)", fs=7.0, bold=True, col=COL_TEXT, box_w_pt=52.0, box_h_pt=18.0)
    c.box_pt("Track2_S1", tx0, 104.5, 84.4, 16.5, fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.58, r_pt=0.8, text="Step 1 (286 ms CFG)", fs=6.8, col=COL_TEXT, margin_lr_pt=0.3)
    c.box_pt("Track2_AR1", tx0 + 85.0, 104.5, 17.5, 16.5, fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.58, r_pt=0.8, text="AR", fs=7.0, bold=True, col="#1E3A8A", margin_lr_pt=0.3)
    c.box_pt("Track2_S2", tx0 + 103.1, 104.5, 64.9, 16.5, fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.58, r_pt=0.8, text="Step 2 (286 ms...)", fs=6.7, col=COL_TEXT, margin_lr_pt=0.3)
    c.box_pt("Track2_Ell", tx0 + 168.6, 104.5, 13.4, 16.5, fc="#FFFFFF", ec=COL_BORDER_MUTED, lw=0.45, r_pt=0.8, text="...", fs=7.0, bold=True, col=COL_MUTED)
    c.box_pt(
        "Track2_Miss", tx0, 90.0, 182.0, 12.2,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.55, r_pt=0.8, lp=LP_SHDASH,
        text="1-tok: 348 ms (0%) | WT: 354 ms TTFT (3.88×)",
        fs=6.7, bold=True, col=COL_OURS, margin_lr_pt=0.4,
    )

    # --- Track 3: Crossfade Deterministic Layer-Chunk EDF (y: 37.5 .. 87.5; true-to-scale on 0..600 ms) ---
    c.box_pt("Track3_HiBg", 258.5, 37.5, 240.0, 50.0, fc=BG_RED_MIST, ec=COL_OURS, lw=0.82, r_pt=1.2)
    c.txt_pt("Track3_Lbl", 285.0, 61.5, "Crossfade\nChunk-EDF\n(k=3, [B, d])", fs=7.0, bold=True, col="#991B1B", box_w_pt=52.0, box_h_pt=28.0)

    # 5 alternating chunks (~31 ms kL + ~64 ms B=2 AR ≈ 95-105 ms/cycle -> ~544 ms across 160.5 pt + ...)
    cur_x = tx0
    for idx in range(5):
        w_dit = 14.5
        w_ar = 16.0
        c.box_pt(
            f"Track3_DiT_{idx}", cur_x, 57.5, w_dit, 15.0,
            fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.55, r_pt=0.6,
            text="kL", fs=6.8, bold=False, col=COL_TEXT, margin_lr_pt=0.2,
        )
        # Crimson yield tick at layer-chunk boundary
        c.line_pt(f"Track3_Yld_{idx}", cur_x + w_dit + 0.5, 56.0, cur_x + w_dit + 0.5, 74.0, col=COL_OURS, lw=1.05)
        cur_x += w_dit + 1.0
        c.box_pt(
            f"Track3_AR_{idx}", cur_x, 57.5, w_ar, 15.0,
            fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.58, r_pt=0.6,
            text="AR", fs=6.8, bold=True, col="#1E3A8A", margin_lr_pt=0.2,
        )
        cur_x += w_ar + 0.6
    c.box_pt(
        "Track3_Ell", cur_x, 57.5, tx0 + 182.0 - cur_x, 15.0,
        fc="#FFFFFF", ec=COL_BORDER_MUTED, lw=0.45, r_pt=0.6,
        text="...", fs=7.0, bold=True, col=COL_MUTED,
    )

    # Anti-phase coalescing window callout (Wave A live 2-AR probe)
    c.txt_pt(
        "Track3_CoalLbl", tx0 + 91.0, 79.8,
        spans=[
            ("w", True, 0), ("coal", True, 2),
            (": 2-AR B=1 0% (114 ms) → B=2 100%", True, 0),
        ],
        fs=6.6, col="#1E3A8A", box_w_pt=182.0, box_h_pt=8.0,
    )

    c.box_pt(
        "Track3_Pass", tx0, 40.0, 182.0, 14.0,
        fc=BG_GREEN_SOFT, ec=COL_TEAL, lw=0.65, r_pt=0.9,
        text="2-AR B=2: TTFT 91.3 ms | TPOT P95 88.1 ms (100%)",
        fs=6.7, bold=True, col=COL_TEAL, margin_lr_pt=0.4,
    )

    # Bottom time axis arrow with true-to-scale numeric ticks (0..600 ms at 0.295 pt/ms for Tracks 2-3)
    c.arrow_pt("PanelB_TimeAxis", tx0, 33.2, tx0 + 182.0, 33.2, col=COL_BORDER, lw=0.80, head_l_pt=3.0, head_w_pt=2.3)
    for t_ms in (0, 150, 300, 450, 600):
        xt = tx0 + t_ms * 0.295
        c.line_pt(f"PanelB_Tick_{t_ms}", xt, 30.8, xt, 33.2, col=COL_BORDER, lw=0.65)
        c.txt_pt(
            f"PanelB_TickLbl_{t_ms}", xt, 26.8, str(t_ms),
            fs=6.0, bold=False, col=COL_MUTED, box_w_pt=18.0, box_h_pt=6.8,
        )
    c.txt_pt(
        "PanelB_AxisLbl", tx0 + 91.0, 19.2,
        spans=[
            ("Timeline (ms) — 2.0× TPOT Deadline D", False, 0),
            ("ar", False, 2),
            (" = 101.4 ms", False, 0),
        ],
        fs=6.5, col=COL_MUTED, box_w_pt=188.0, box_h_pt=7.2,
    )

    # Bottom sub-caption (b) strictly BELOW Panel (b)
    c.txt_pt(
        "Subcap_B", 378.5, 7.2,
        "(b) Deterministic Layer-Chunk EDF & [B, d] Coalescing Timeline",
        fs=7.2, bold=True, col=COL_TEXT, box_w_pt=244.0, box_h_pt=9.5,
    )
    return c


def main() -> None:
    canvas = build_fig5()
    n_shapes = canvas.save_and_validate(OUT_VSDX)
    print(f"[OK] {OUT_VSDX} ({OUT_VSDX.stat().st_size:,} bytes, {n_shapes} shapes, XML validated)")


if __name__ == "__main__":
    main()

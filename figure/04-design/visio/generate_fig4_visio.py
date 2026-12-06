#!/usr/bin/env python3
"""Generate native editable OpenXML Visio (.vsdx) for Figure 4 of Crossfade (OSDI '27).

Canvas: 7.000 in x 2.85 in (504.00 pt x 205.20 pt) — exact USENIX double-column width.
Crossfade Two-Plane C++17 Control/VMM/Runtime + Python CPTG/Kernels Architecture
via Pure C ABI (`c_api.h` + `dlopen(libcuda.so.1)`), illustrating M1-M4 control & data flows.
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
    BG_BLUE_SOFT,
    BG_HEADER,
    BG_PURPLE_MID,
    BG_PURPLE_SOFT,
    BG_RED_MIST,
    BG_RED_SOFT,
    BG_REGION,
    BG_TEAL_MID,
    BG_TEAL_SOFT,
    COL_AMBER,
    COL_BLUE,
    COL_BORDER,
    COL_BORDER_MUTED,
    COL_MUTED,
    COL_OURS,
    COL_PURPLE,
    COL_TEAL,
    COL_TEXT,
    LP_DOT,
    LP_SHDASH,
    LP_SOLID,
    VisioCanvas,
)

OUT_VSDX = VISIO_DIR / "fig4_architecture.vsdx"


def build_fig4() -> VisioCanvas:
    c = VisioCanvas(
        width_in=7.000,
        height_in=2.85,
        title="Figure 4 - Crossfade Two-Plane System Architecture",
        page_name="Figure 4",
    )
    # 504.00 pt x 205.20 pt

    # =========================================================================
    # 1. TOP WORKLOAD BAR (y: 190.4 .. 203.2, h = 12.8 pt)
    # =========================================================================
    c.box_pt(
        "Workload_Bar", 3.0, 190.4, 498.0, 12.8,
        fc=BG_BAR, ec=COL_BORDER, lw=0.65, r_pt=1.5,
        text="Multi-Turn Multimodal Sessions:  Multi-Image VQA  |  High-Res T2I  |  Visual CoT  |  Multi-Turn Edit",
        fs=7.3, bold=True, col=COL_TEXT,
    )

    # =========================================================================
    # 2. UPPER PLANE: C++17 CONTROL PLANE (y: 125.0 .. 181.6, h = 56.6 pt)
    # =========================================================================
    c.box_pt(
        "ControlPlane_Frame", 3.0, 125.0, 498.0, 56.6,
        fc=BG_REGION, ec=COL_BLUE, lw=0.72, r_pt=1.8,
        text="C++17 Control Plane (ControlEngine, Router, BudgetPlanner, Atlas, Aggregator; 6.1k of 13.4k-LOC C++ Core)",
        fs=7.1, bold=True, col="#1E3A8A", horz_align=0, vert_align=0,
        margin_lr_pt=4.5, margin_top_pt=1.8,
    )

    # M2 Dual-Path Router & Half-Node PCIe H2D Pacer (x: 8..224, w=216)
    c.box_pt(
        "Ctrl_M2_Box", 8.0, 128.8, 216.0, 40.2,
        fc=BG_BLUE_SOFT, ec=COL_BLUE, lw=0.62, r_pt=1.3,
        text="C2: Dual-Path Router & E3 Pacer", fs=7.0, bold=True, col="#1E3A8A",
        horz_align=1, vert_align=0, margin_top_pt=1.6,
    )
    c.box_pt(
        "Ctrl_M2_Topo", 11.5, 132.0, 66.5, 25.0,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.50, r_pt=1.0,
        text="3-Tier Fabric Topo\nintra / xsock / xnode", fs=7.0, col=COL_TEXT, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Ctrl_M2_Cost", 81.5, 132.0, 70.5, 25.0,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.50, r_pt=1.0,
        spans=[
            ("Path A vs Path B\nmin(T", False, 0), ("ship", False, 2),
            (", T", False, 0), ("morph", False, 2), (")", False, 0),
        ],
        fs=7.0, col=COL_TEXT, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Ctrl_M2_Pacer", 155.5, 132.0, 65.0, 25.0,
        fc=BG_PURPLE_MID, ec=COL_PURPLE, lw=0.50, r_pt=1.0,
        text="E3: PCIe\nH2D Pacer", fs=7.0, col=COL_TEXT, margin_lr_pt=0.4,
    )

    # M1 Budget & Morph Controller (x: 233..311, w=78)
    c.box_pt(
        "Ctrl_M1_Box", 233.0, 128.8, 78.0, 40.2,
        fc=BG_RED_MIST, ec=COL_OURS, lw=0.62, r_pt=1.3,
        text="C2: Budget", fs=7.0, bold=True, col="#991B1B",
        horz_align=1, vert_align=0, margin_top_pt=1.6,
    )
    c.box_pt(
        "Ctrl_M1_Alpha", 236.5, 132.0, 71.0, 25.0,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.50, r_pt=1.0,
        spans=[
            ("Pool Cap & Target\n0 ≤ α", False, 0), ("g", False, 2), (" ≤ 1", False, 0),
        ],
        fs=7.0, col=COL_TEXT, margin_lr_pt=0.4,
    )

    # M4 Causal GPU Queue & Layer-Chunk EDF Planner (x: 320..496, w=176)
    c.box_pt(
        "Ctrl_M4_Box", 320.0, 128.8, 176.0, 40.2,
        fc=BG_TEAL_SOFT, ec=COL_TEAL, lw=0.62, r_pt=1.3,
        text="C1: Causal Queue & Chunk-EDF Planner", fs=7.0, bold=True, col=COL_TEAL,
        horz_align=1, vert_align=0, margin_top_pt=1.6,
    )
    c.box_pt(
        "Ctrl_M4_Queue", 323.5, 132.0, 56.0, 25.0,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.50, r_pt=1.0,
        text="GpuWaitQueue\nMem+Slack", fs=7.0, col=COL_TEXT, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Ctrl_M4_Chunk", 382.5, 132.0, 54.0, 25.0,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.50, r_pt=1.0,
        spans=[
            ("Quantum k\n(t\u0302", False, 0), ("lay", False, 2),
            (", t\u0302", False, 0), ("ar", False, 2),
            (", t", False, 0), ("grd", False, 2), (")", False, 0),
        ],
        fs=7.0, col=COL_TEXT, margin_lr_pt=0.4,
    )
    c.box_pt(
        "Ctrl_M4_Coal", 439.5, 132.0, 53.0, 25.0,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.50, r_pt=1.0,
        spans=[
            ("EDF Batch\n(w", False, 0), ("coal", False, 2), (", [B, d])", False, 0),
        ],
        fs=7.0, col=COL_TEXT, margin_lr_pt=0.4,
    )

    # Inter-module arrows inside Control Plane
    c.arrow_pt("Arrow_M2_M1", 224.2, 147.0, 232.8, 147.0, col=COL_BLUE, lw=0.88, lp=LP_SHDASH, head_l_pt=2.8, head_w_pt=2.3)
    c.arrow_pt("Arrow_M1_M4", 311.2, 147.0, 319.8, 147.0, col=COL_BLUE, lw=0.88, lp=LP_SHDASH, head_l_pt=2.8, head_w_pt=2.3)

    # =========================================================================
    # 3. PURE C ABI BOUNDARY STRIP (y: 105.6 .. 117.6, h = 12.0 pt)
    # =========================================================================
    c.box_pt(
        "C_ABI_Bar", 3.0, 105.6, 498.0, 12.0,
        fc=BG_AMBER_SOFT, ec=COL_AMBER, lw=0.72, r_pt=1.2, lp=LP_SHDASH,
        text="Pure C ABI (c_api.h 292 LOC, 121 sym.; Bridge 1.7k LOC) + dlopen(libcuda.so.1) | Zero-nvcc, Zero-GIL Bridge",
        fs=7.0, bold=True, col="#92400E",
    )

    # =========================================================================
    # 4. LOWER PLANE: EXECUTION & MEMORY PLANE (y: 36.8 .. 95.6, h = 58.8 pt)
    # =========================================================================
    c.box_pt(
        "ExecPlane_Frame", 3.0, 36.8, 498.0, 58.8,
        fc=BG_REGION, ec=COL_BORDER, lw=0.72, r_pt=1.8,
        text="Per-Worker Data & Execution Plane (C++17 VMM/Transport 5.5k LOC + Python WorkerRuntime/Adapters 21.9k LOC)",
        fs=7.1, bold=True, col=COL_TEXT, horz_align=0, vert_align=0,
        margin_lr_pt=4.5, margin_top_pt=1.8,
    )

    # Col 1: M1 TriPool-VMM (C++17)
    c.box_pt(
        "Exec_M1_Box", 8.0, 39.8, 121.0, 43.2,
        fc=BG_RED_MIST, ec=COL_OURS, lw=0.62, r_pt=1.3,
        text="C2: TriPool-VMM (C++)", fs=7.0, bold=True, col="#991B1B",
        horz_align=1, vert_align=0, margin_top_pt=1.5,
    )
    c.box_pt(
        "Exec_M1_Arenas", 11.5, 57.4, 114.0, 14.2,
        fc=BG_RED_SOFT, ec=COL_OURS, lw=0.48, r_pt=0.9,
        text="A1:KV, A2:VAE, A3:Exp (2/64 MiB)", fs=7.0, col=COL_TEXT, margin_lr_pt=0.5,
    )
    c.box_pt(
        "Exec_M1_Carve", 11.5, 42.2, 114.0, 13.4,
        fc="#FFFFFF", ec=COL_OURS, lw=0.48, r_pt=0.9,
        text="Carve/Coalesce + Drop (2 ms)", fs=7.0, col=COL_TEXT, margin_lr_pt=0.6,
    )

    # Col 2: M2 Transport & NUMA Mirror (C++17)
    c.box_pt(
        "Exec_M2_Box", 135.5, 39.8, 113.5, 43.2,
        fc=BG_BLUE_SOFT, ec=COL_BLUE, lw=0.62, r_pt=1.3,
        text="C2 + E3–4: Peer & Mirror", fs=6.9, bold=True, col="#1E3A8A",
        horz_align=1, vert_align=0, margin_top_pt=1.5,
    )
    c.box_pt(
        "Exec_M2_Peer", 139.0, 57.4, 106.5, 14.2,
        fc=BG_PURPLE_SOFT, ec=COL_PURPLE, lw=0.48, r_pt=0.9,
        text="E4: Rank-Ordered NCCL P2P", fs=6.5, col=COL_TEXT, margin_lr_pt=0.3,
    )
    c.box_pt(
        "Exec_M2_Mirror", 139.0, 42.2, 106.5, 13.4,
        fc=BG_PURPLE_SOFT, ec=COL_PURPLE, lw=0.48, r_pt=0.9,
        text="E3: memfd (0.15/24.5G)", fs=6.6, col=COL_TEXT, margin_lr_pt=0.3,
    )

    # Col 3: M3 CPTG Adapters & Enablers 1-2 (Python)
    c.box_pt(
        "Exec_M3_Box", 255.5, 39.8, 126.5, 43.2,
        fc=BG_PURPLE_SOFT, ec=COL_PURPLE, lw=0.62, r_pt=1.3,
        text="Adapters & Enablers 1–2 (Py)", fs=6.9, bold=True, col="#5B21B6",
        horz_align=1, vert_align=0, margin_top_pt=1.5,
    )
    c.box_pt(
        "Exec_M3_Adapters", 259.0, 57.4, 119.5, 14.2,
        fc=BG_BLUE_MID, ec=COL_BLUE, lw=0.48, r_pt=0.9,
        text="BAGEL-MoT & InternVL-U CPTG", fs=6.9, col=COL_TEXT, margin_lr_pt=0.5,
    )
    c.box_pt(
        "Exec_M3_CoW", 259.0, 42.2, 119.5, 13.4,
        fc="#FFFFFF", ec=COL_PURPLE, lw=0.48, r_pt=0.9,
        text="E1–2: CoW CFG + GPU Loopback", fs=6.6, col=COL_TEXT, margin_lr_pt=0.4,
    )

    # Col 4: M4 Worker Preemptor (Python)
    c.box_pt(
        "Exec_M4_Box", 388.5, 39.8, 107.5, 43.2,
        fc=BG_TEAL_SOFT, ec=COL_TEAL, lw=0.62, r_pt=1.3,
        text="C1: Preempt Hook (Py)", fs=7.0, bold=True, col=COL_TEAL,
        horz_align=1, vert_align=0, margin_top_pt=1.5,
    )
    c.box_pt(
        "Exec_M4_Yield", 392.0, 57.4, 100.5, 14.2,
        fc=BG_TEAL_MID, ec=COL_TEAL, lw=0.48, r_pt=0.9,
        text="Layer-Boundary Yield (1..L)", fs=7.0, col=COL_TEXT, margin_lr_pt=0.6,
    )
    c.box_pt(
        "Exec_M4_Pack", 392.0, 42.2, 100.5, 13.4,
        fc="#FFFFFF", ec=COL_TEAL, lw=0.48, r_pt=0.9,
        text="[B, d] Packed AR (+BI Opt.)", fs=6.7, col=COL_TEXT, margin_lr_pt=0.4,
    )

    # Data flow arrow between M1 <-> M2 -> M3 -> M4 inside execution plane
    c.arrow_pt("Arrow_Exec_M1M2", 129.2, 63.2, 135.3, 63.2, col=COL_OURS, lw=0.80, head_l_pt=2.5, head_w_pt=2.0, bidir=True)
    c.arrow_pt("Arrow_Exec_M2M3", 249.2, 63.2, 255.3, 63.2, col=COL_OURS, lw=0.80, head_l_pt=2.5, head_w_pt=2.0)
    c.arrow_pt("Arrow_Exec_M3M4", 382.2, 63.2, 388.3, 63.2, col=COL_OURS, lw=0.80, head_l_pt=2.5, head_w_pt=2.0)

    # =========================================================================
    # 5. HARDWARE POOL STRIP (y: 15.8 .. 30.2, h = 14.4 pt)
    # =========================================================================
    c.box_pt(
        "HW_GPU_Strip", 3.0, 15.8, 328.0, 14.4,
        fc=BG_HEADER, ec=COL_BORDER, lw=0.60, r_pt=1.2,
        text="Multi-Node GPU Fleet (8–16× A100-40GB) | Intra 5.54 / UPI 3.10 / Eth 1.12 GB/s",
        fs=6.9, bold=True, col=COL_TEXT,
    )
    c.box_pt(
        "HW_RAM_Strip", 336.0, 15.8, 165.0, 14.4,
        fc=BG_AMBER_MID, ec=COL_AMBER, lw=0.60, r_pt=1.2,
        text="NUMA Host memfd (Lazy: 0.15 / 24.5 GiB)",
        fs=6.8, bold=True, col="#92400E",
    )

    # =========================================================================
    # 6. VERTICAL FLOWS + LIFECYCLE CALLOUT BADGES (1)-(6)
    # =========================================================================
    # (1) Request Ingress: Workload -> M2 Router
    c.arrow_pt("Flow1_Ingress", 48.0, 190.4, 48.0, 181.6, col=COL_OURS, lw=0.95, head_l_pt=2.8, head_w_pt=2.3)
    c.badge_pt("Badge1", "1", 39.5, 186.0, COL_OURS, r_pt=3.8, fs=7.0)
    c.txt_pt("Lbl1", 53.0, 186.0, "Submit Session", fs=7.0, col=COL_TEXT, ha="left", box_w_pt=58.0, box_h_pt=8.4)

    # (2) Route / Ship Command: M2 Control -> ABI -> M2 Exec (x = 168.0, completely clear of Lbl3!)
    c.arrow_pt("Flow2_CtrlTop", 168.0, 125.0, 168.0, 117.6, col=COL_BLUE, lw=0.88, lp=LP_SHDASH, head_l_pt=2.6, head_w_pt=2.1)
    c.arrow_pt("Flow2_CtrlBot", 168.0, 105.6, 168.0, 95.6, col=COL_BLUE, lw=0.88, lp=LP_SHDASH, head_l_pt=2.6, head_w_pt=2.1)
    c.badge_pt("Badge2", "2", 158.5, 121.3, COL_BLUE, r_pt=3.7, fs=7.0)
    c.txt_pt("Lbl2", 173.5, 121.3, "Path A/B Plan", fs=7.0, col="#1E3A8A", ha="left", box_w_pt=54.0, box_h_pt=8.4)

    # (3) Morph / VMM Map Command: M1 Control -> ABI -> M1 Exec (x = 34.0, zero overlap with Flow2!)
    c.arrow_pt("Flow3_Top", 272.0, 125.0, 272.0, 117.6, col=COL_OURS, lw=0.88, lp=LP_SOLID, head_l_pt=2.6, head_w_pt=2.1)
    c.arrow_pt("Flow3_Bot", 34.0, 105.6, 34.0, 95.6, col=COL_OURS, lw=0.88, lp=LP_SOLID, head_l_pt=2.6, head_w_pt=2.1)
    c.badge_pt("Badge3", "3", 24.5, 100.6, COL_OURS, r_pt=3.6, fs=6.8)
    c.txt_pt("Lbl3", 39.5, 100.6, "VMM Map / Paced H2D", fs=6.8, col="#991B1B", ha="left", box_w_pt=78.0, box_h_pt=8.0)

    # (4) Preempt Quantum & EDF Schedule: M4 Control -> ABI -> M4 Exec
    c.arrow_pt("Flow4_Top", 425.0, 125.0, 425.0, 117.6, col=COL_TEAL, lw=0.88, lp=LP_SOLID, head_l_pt=2.6, head_w_pt=2.1)
    c.arrow_pt("Flow4_Bot", 425.0, 105.6, 425.0, 95.6, col=COL_TEAL, lw=0.88, lp=LP_SOLID, head_l_pt=2.6, head_w_pt=2.1)
    c.badge_pt("Badge4", "4", 415.5, 100.6, COL_TEAL, r_pt=3.6, fs=6.8)
    c.txt_pt("Lbl4", 430.5, 100.6, "EDF Yield / k", fs=6.8, col=COL_TEAL, ha="left", box_w_pt=58.0, box_h_pt=8.0)

    # (5) Telemetry Feedback: Exec Plane -> ABI -> Control Plane
    c.arrow_pt("Flow5_Bot", 318.0, 95.6, 318.0, 105.6, col=COL_MUTED, lw=0.80, lp=LP_DOT, head_l_pt=2.5, head_w_pt=2.0)
    c.arrow_pt("Flow5_Top", 318.0, 117.6, 318.0, 125.0, col=COL_MUTED, lw=0.80, lp=LP_DOT, head_l_pt=2.5, head_w_pt=2.0)
    c.badge_pt("Badge5", "5", 308.5, 121.3, COL_MUTED, r_pt=3.7, fs=7.0)
    c.txt_pt("Lbl5", 323.5, 121.3, "EMA / HBM Telemetry", fs=7.0, col=COL_MUTED, ha="left", box_w_pt=80.0, box_h_pt=8.4)

    # (6) Hardware Execution & Output Return (memfd routes cleanly into P2: Peer & Mirror!)
    c.arrow_pt("Flow6_HW_GPU", 72.0, 36.8, 72.0, 30.2, col=COL_OURS, lw=0.85, head_l_pt=2.5, head_w_pt=2.0, bidir=True)
    c.arrow_pt("Flow6_HW_NCCL", 172.0, 36.8, 172.0, 30.2, col=COL_OURS, lw=0.85, head_l_pt=2.5, head_w_pt=2.0, bidir=True)
    c.polyline_arrow_pt(
        "Flow6_HW_RAM",
        [(418.0, 30.2), (418.0, 33.5), (222.0, 33.5), (222.0, 36.8)],
        col=COL_AMBER, lw=0.88, head_l_pt=2.5, head_w_pt=2.0,
    )
    c.arrow_pt("Flow6_Return", 458.0, 181.6, 458.0, 190.4, col=COL_TEAL, lw=0.95, head_l_pt=2.8, head_w_pt=2.3)
    c.badge_pt("Badge6", "6", 448.5, 186.0, COL_TEAL, r_pt=3.8, fs=7.0)
    c.txt_pt("Lbl6", 441.5, 186.0, "AR Tokens & Image", fs=7.0, col=COL_TEAL, ha="right", box_w_pt=74.0, box_h_pt=8.4)

    # =========================================================================
    # 7. BOTTOM LEGEND BAR (y: 1.8 .. 13.0, h = 11.2 pt) — ALL arrow/badge colors
    # =========================================================================
    c.box_pt("Legend_Bar", 3.0, 1.8, 498.0, 11.2, fc=BG_BAR, ec=COL_BORDER_MUTED, lw=0.50, r_pt=1.2)
    ly = 7.4
    c.arrow_pt("Leg_Data_Arr", 7.0, ly, 19.5, ly, col=COL_OURS, lw=0.90, lp=LP_SOLID, head_l_pt=2.4, head_w_pt=2.0)
    c.txt_pt("Leg_Data_Txt", 22.0, ly, "Data / VMM", fs=6.4, ha="left", box_w_pt=44.0, box_h_pt=8.0)

    c.arrow_pt("Leg_Ctrl_Arr", 70.0, ly, 82.5, ly, col=COL_BLUE, lw=0.90, lp=LP_SHDASH, head_l_pt=2.4, head_w_pt=2.0)
    c.txt_pt("Leg_Ctrl_Txt", 85.0, ly, "Control / ABI", fs=6.4, ha="left", box_w_pt=48.0, box_h_pt=8.0)

    c.arrow_pt("Leg_Pre_Arr", 137.0, ly, 149.5, ly, col=COL_TEAL, lw=0.90, lp=LP_SOLID, head_l_pt=2.4, head_w_pt=2.0)
    c.txt_pt("Leg_Pre_Txt", 152.0, ly, "Preempt / Out", fs=6.4, ha="left", box_w_pt=52.0, box_h_pt=8.0)

    c.arrow_pt("Leg_Mem_Arr", 208.0, ly, 220.5, ly, col=COL_AMBER, lw=0.90, lp=LP_SOLID, head_l_pt=2.4, head_w_pt=2.0)
    c.txt_pt("Leg_Mem_Txt", 223.0, ly, "memfd H2D", fs=6.4, ha="left", box_w_pt=45.0, box_h_pt=8.0)

    c.arrow_pt("Leg_Tel_Arr", 272.0, ly, 284.5, ly, col=COL_MUTED, lw=0.90, lp=LP_DOT, head_l_pt=2.4, head_w_pt=2.0)
    c.txt_pt("Leg_Tel_Txt", 287.0, ly, "Telemetry", fs=6.4, ha="left", box_w_pt=40.0, box_h_pt=8.0)

    c.badge_pt("Leg_Badge1", "1", 336.0, ly, COL_OURS, r_pt=3.0, fs=6.0)
    c.badge_pt("Leg_Badge2", "2", 343.2, ly, COL_BLUE, r_pt=3.0, fs=6.0)
    c.badge_pt("Leg_Badge3", "3", 350.4, ly, COL_OURS, r_pt=3.0, fs=6.0)
    c.badge_pt("Leg_Badge4", "4", 357.6, ly, COL_TEAL, r_pt=3.0, fs=6.0)
    c.badge_pt("Leg_Badge5", "5", 364.8, ly, COL_MUTED, r_pt=3.0, fs=6.0)
    c.badge_pt("Leg_Badge6", "6", 372.0, ly, COL_TEAL, r_pt=3.0, fs=6.0)
    c.txt_pt("Leg_Badge_Txt", 378.0, ly, "Lifecycle Steps (1–6)", fs=6.4, ha="left", box_w_pt=118.0, box_h_pt=8.0)
    return c


def main() -> None:
    canvas = build_fig4()
    n_shapes = canvas.save_and_validate(OUT_VSDX)
    print(f"[OK] {OUT_VSDX} ({OUT_VSDX.stat().st_size:,} bytes, {n_shapes} shapes, XML validated)")


if __name__ == "__main__":
    main()

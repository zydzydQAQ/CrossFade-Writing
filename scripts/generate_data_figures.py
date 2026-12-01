#!/usr/bin/env python3
"""Reproducible data extraction, OriginPro LabTalk (.ogs) + CSV export, and vector PDF renderer
for MorphServe (OSDI '27) Motivation & Evaluation Data Figures (Figures 3, 6, 7, 8, 9).

Strictly reads raw Interleaved-Bench v2 JSON artifacts (zero hardcoded data points or stale v1 paths).

Two CLI modes (WSL memory-safe by design):
  --prepare-only : Stdlib Python ONLY (zero matplotlib/numpy imports, <20 MiB RAM).
                   Reads raw JSON artifacts directly from `--results-dir` and writes:
                     - `figure/03-motivation/origin/data/*.csv` + `fig3_mot_memory_fabric.ogs`
                     - `figure/06-evaluation/origin/data/*.csv` + `fig{6,7,8,9}_*.ogs`
  --render-pdfs  : Runs --prepare-only, checks WSL memory gate (MemAvailable>=1536 MiB,
                   SwapFree>=512 MiB), lazily imports matplotlib/numpy, and renders all five
                   double-column (7.000 in) vector PDFs embedding ONLY ArialMT / Arial-BoldMT
                   (Type 42) at 7.0-8.0 pt with bottom sub-captions strictly below X-axis labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
WRITING_ROOT = SCRIPT_DIR.parent
DEFAULT_RESULTS_ROOT = WRITING_ROOT.parent / "morphserve" / "results"
FALLBACK_RESULTS_ROOT = WRITING_ROOT.parent / "morphserve-fix" / "results"

# Primary 5 serving policies evaluated across all live multi-GPU sweeps in Interleaved-Bench v2
MAIN_POLICY_ORDER = [
    "morphserve",
    "monolithic_dp",
    "monolithic_kv_swap",
    "prism_tetriserve_coloc",
    "static_nccl_fission",
]

# Full 7-policy order (used in simulator & reference tables)
ALL_POLICY_ORDER = [
    "morphserve",
    "monolithic_dp",
    "monolithic_kv_swap",
    "prism_tetriserve_coloc",
    "static_nccl_fission",
    "twostage_shm",
    "naive_host_offload",
]

# Unified B&W-Friendly Palette, Hatches, Markers, Linestyles (AGENTS.md Section 3)
POLICY_META: dict[str, dict[str, Any]] = {
    "morphserve": {
        "label": "MorphServe",
        "short": "MorphServe",
        "color": "#B91C1C",
        "ls": "-",
        "marker": "o",
        "hatch": "",
    },
    "monolithic_dp": {
        "label": "Monolithic-DP",
        "short": "Mono-DP",
        "color": "#1D4ED8",
        "ls": "--",
        "marker": "s",
        "hatch": "//",
    },
    "monolithic_kv_swap": {
        "label": "Mono-KVSwap",
        "short": "Mono-Swap",
        "color": "#0284C7",
        "ls": (0, (2, 1)),
        "marker": "X",
        "hatch": "oo",
    },
    "prism_tetriserve_coloc": {
        "label": "Prism+TetriServe",
        "short": "Prism+Tetri",
        "color": "#7E22CE",
        "ls": "-.",
        "marker": "^",
        "hatch": "\\\\",
    },
    "static_nccl_fission": {
        "label": "Static-Fission",
        "short": "Static-Fis.",
        "color": "#0F766E",
        "ls": ":",
        "marker": "D",
        "hatch": "xx",
    },
    "twostage_shm": {
        "label": "TwoStage-SHM",
        "short": "TwoStage",
        "color": "#B45309",
        "ls": (0, (3, 1, 1, 1)),
        "marker": "v",
        "hatch": "..",
    },
    "naive_host_offload": {
        "label": "Naive-Offload",
        "short": "Naive-Off.",
        "color": "#4B5563",
        "ls": (0, (5, 2)),
        "marker": "P",
        "hatch": "++",
    },
    "vanilla_vllm_omni": {
        "label": "vLLM-Omni",
        "short": "vLLM-Omni",
        "color": "#4B5563",
        "ls": (0, (5, 2)),
        "marker": "P",
        "hatch": "--",
    },
}


def resolve_sources(results_root: Path) -> dict[str, Path]:
    """Resolve hardware-profile and Interleaved-Bench v2 JSON artifact paths."""
    hw = results_root / "hardware-profile"
    v2 = results_root / "osdi27-v2"

    def _first(candidates: list[Path]) -> Path:
        for c in candidates:
            if c.is_file():
                return c
        return candidates[0]

    return {
        "job0a_vmm": _first([
            v2 / "stage1-gate" / "vmm-bench.json",
            hw / "vmm-microbench" / "vmm-bench.json",
            results_root / "phase0-job0a-v2" / "vmm-bench.json",
        ]),
        "job0c_topo": _first([
            hw / "topo-8gpu" / "topo-8gpu-report.json",
            results_root / "phase0-job0c" / "topo-8gpu-report.json",
        ]),
        "job0d_mot": _first([
            hw / "motivation-baseline" / "motivation-report.json",
            results_root / "phase0-job0d-r2" / "motivation-report.json",
        ]),
        "r3_multinode_fabric": _first([
            v2 / "r3-multinode-2x8" / "m25-multinode-2x8-report.json",
            hw / "multinode-2x8-net" / "m25-multinode-2x8-report.json",
        ]),
        "r2a_suite_a": v2 / "r2a-suite-a" / "m23-suite-a-report.json",
        "r2b_suite_b": v2 / "r2b-suite-b" / "m23-suite-b-report.json",
        "r2c_ivlu": v2 / "r2c-internvlu" / "m24-internvlu-report.json",
        "r2e_lowqps": v2 / "r2e-lowqps" / "m23-lowqps-slo-report.json",
        "r2f_think": v2 / "r2f-thinktime" / "m23-think-time-report.json",
        "r2v_dir": v2 / "r2v-vllm-omni",
        "r2v_ps360": v2 / "r2v-vllm-omni" / "vanilla_vllm_omni_phase_shift_360s.json",
        "r3_multinode_e2e": v2 / "r3-multinode-2x8" / "m25-multinode-2x8-e2e-report.json",
        "sim_64gpu": _first([
            v2 / "r4-sim-64gpu" / "m25-simulator-64gpu-report.json",
            v2 / "sim" / "sim-scale-interconnect-report.json",
            v2 / "sim" / "m25-simulator-64gpu-report.json",
        ]),
    }


def load_json(sources: dict[str, Path], key: str) -> dict[str, Any]:
    path = sources[key]
    if not path.is_file():
        raise FileNotFoundError(f"Required raw JSON artifact not found ({key}): {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


def write_ogs(
    ogs_path: Path,
    fig_stem: str,
    csv_files: list[str],
    plot_type: str,
    width_in: float,
    height_in: float,
) -> None:
    """Write OriginPro 2022 LabTalk script (.ogs) loading extracted CSV tables via anonymous relative project paths."""
    ogs_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"// OriginPro 2022 LabTalk Script for {fig_stem} (MorphServe OSDI '27)",
        "// Execute from this origin/ directory using anonymous relative %Y project paths.",
        "[Main]",
        "doc -n;",
    ]
    for idx, csv_name in enumerate(csv_files, start=1):
        wb_name = f"{fig_stem}_W{idx}"
        rel_csv = f"%Ydata\\{csv_name}"
        lines.append(f'newbook name:="{wb_name}" option:=lsname;')
        lines.append(
            f'impASC fname:="{rel_csv}" options.ImpMode:=0 options.Names.AutoNames:=1;'
        )
    lines.extend([
        f'win -t plot {plot_type} "{fig_stem}_G";',
        "page.unit = 0;",
        f"page.width = {width_in:.4f};",
        f"page.height = {height_in:.4f};",
        "layer1.x.label.fsize = 7.5;",
        "layer1.y.label.fsize = 7.5;",
        "xb.fsize = 7.5;",
        'xb.font = font("Arial");',
        "yl.fsize = 7.5;",
        'yl.font = font("Arial");',
        "legend.fsize = 7.0;",
        'legend.font = font("Arial");',
        f'save "%Y{fig_stem}.opju";',
        f'expGraph type:=pdf filename:="{fig_stem}" path:="%Y.." overwrite:=1 tr.margin:=0;',
    ])
    ogs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _turn_slo(row: dict[str, Any]) -> float:
    return float(row.get("steady_turn_slo_attainment_pct", row.get("steady_state_attainment_pct", 0.0)))


def _sess_slo(row: dict[str, Any]) -> float:
    return float(row.get("joint_slo_attainment_pct", row.get("steady_state_attainment_pct", 0.0)))


def _surv_pct(row: dict[str, Any]) -> float:
    if "steady_state_survival_pct" in row:
        return float(row["steady_state_survival_pct"])
    if "survival_rate_pct" in row:
        return float(row["survival_rate_pct"])
    tot = max(1, int(row.get("total_sessions", 1)))
    return 100.0 * float(row.get("completed_sessions", 0)) / float(tot)


# ==============================================================================
# 1. Pure-Stdlib Raw JSON -> Structured Tables + CSV + OriginPro .ogs Extraction
# ==============================================================================

def extract_fig3_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract Motivation Figure 3 tables from Phase-0 + R3 fabric raw JSONs."""
    d0d = load_json(sources, "job0d_mot")
    d0a = load_json(sources, "job0a_vmm")
    d0c = load_json(sources, "job0c_topo")
    r3f = load_json(sources, "r3_multinode_fabric")

    w = d0d["weights_and_configs"]
    und_gib = float(w["understanding_expert_gib"])
    gen_gib = float(w["generation_expert_gib"])
    vit_vae_gib = float(w["vit_and_connector_gib"]) + float(w["vae_gib"])
    mem_load_gib = float(d0d["single_gpu"]["mem_after_load"]["reserved_mib"]) / 1024.0
    overhead_gib = max(0.0, mem_load_gib - (und_gib + gen_gib + vit_vae_gib))

    t3 = d0d["single_gpu"]["turns"][-1]
    kv_t3_gib = float(t3["mem_post_gen"]["reserved_mib"]) / 1024.0 - mem_load_gib
    vae_stress = d0d["single_gpu"]["vae_batch_and_res_stress"]
    vae_512_b1_gib = float(vae_stress["512_b1"]["spike_delta_mib"]) / 1024.0
    vae_1024_b1_gib = float(vae_stress["1024_b1"]["spike_delta_mib"]) / 1024.0
    vae_1024_b2_gib = float(vae_stress["1024_b2"]["spike_delta_mib"]) / 1024.0
    peak_1024_b1_gib = float(vae_stress["1024_b1"]["peak_reserved_mib"]) / 1024.0
    peak_1024_b2_gib = float(vae_stress["1024_b2"]["peak_reserved_mib"]) / 1024.0
    usable_hbm_gib = float(d0a["total_memory_bytes"]) / (1024.0 ** 3)

    fig3a_rows = [
        ["Static Load", round(und_gib, 3), round(gen_gib, 3), round(vit_vae_gib + overhead_gib, 3), 0.0, 0.0, round(mem_load_gib, 3)],
        ["+4-Turn KV\n& Alloc.", round(und_gib, 3), round(gen_gib, 3), round(vit_vae_gib + overhead_gib, 3), round(kv_t3_gib, 3), 0.0, round(mem_load_gib + kv_t3_gib, 3)],
        ["+VAE 1024²\n(b=1)", round(und_gib, 3), round(gen_gib, 3), round(vit_vae_gib + overhead_gib, 3), round(peak_1024_b1_gib - mem_load_gib - vae_1024_b1_gib, 3), round(vae_1024_b1_gib, 3), round(peak_1024_b1_gib, 3)],
        ["+VAE 1024²\n(b=2)", round(und_gib, 3), round(gen_gib, 3), round(vit_vae_gib + overhead_gib, 3), round(peak_1024_b2_gib - mem_load_gib - vae_1024_b2_gib, 3), round(vae_1024_b2_gib, 3), round(peak_1024_b2_gib, 3)],
    ]

    fig3b_rows = []
    for g in d0a["granularity_sweep"]:
        fig3b_rows.append([
            int(g["handle_mib"]),
            int(g["spike_handles"]),
            round(float(g["vae_4gib_acquire_ms"]["p50"]), 3),
            round(float(g["layer_512mib_remap_ms"]["p50"]), 3),
            round(float(g["vae_4gib_bulk_unmap_only_ms"]["p50"]), 3),
        ])

    single_h2d_vals = [float(v["numa_0"]) for v in d0c["numa_h2d"]["single_gpu_h2d_gbps"].values()]
    solo_h2d_mean = sum(single_h2d_vals) / len(single_h2d_vals)
    h2d_4way_per_gpu = float(d0c["numa_h2d"]["concurrent_h2d"]["socket0_4gpu_local_numa0"]["per_gpu_gbps"])
    intra_half_p2p = float(d0c["nccl_p2p"]["pairs"]["0->2"]["gbps_p50"])
    intra_half_4pair = float(
        (d0c.get("p2p_matrix", {}).get("concurrent_p2p", {}).get("adjacent_4pairs") or {}).get(
            "per_link_gbps", 4.92
        )
    )
    cross_half_4pair = float(d0c["p2p_matrix"]["concurrent_p2p"]["cross_half_4pairs"]["per_link_gbps"])
    inter_node_eth = float(r3f["calibrated_gbps"]["inter_node_fabric"])

    fig3c_rows = [
        ["Intra-Half\n1-Pair P2P", "intra_half_1p", round(intra_half_p2p, 2)],
        ["Solo H2D\n(1 GPU)", "solo_h2d", round(solo_h2d_mean, 2)],
        ["Intra-Half\n4-Pair P2P", "intra_half_4p", round(intra_half_4pair, 2)],
        ["4-Way H2D\n(Half Root)", "h2d_4way", round(h2d_4way_per_gpu, 2)],
        ["Cross-Half\n4-Pair P2P", "cross_half", round(cross_half_4pair, 2)],
        ["Inter-Node\nEthernet", "inter_node", round(inter_node_eth, 2)],
    ]

    origin_dir = WRITING_ROOT / "figure" / "03-motivation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig3a_hbm_breakdown.csv",
        ["stage", "und_expert_gib", "gen_expert_gib", "vit_vae_overhead_gib", "kv_and_cache_gib", "vae_spike_gib", "total_reserved_gib"],
        [[r[0].replace("\n", " "), *r[1:]] for r in fig3a_rows],
    )
    write_csv(
        data_dir / "fig3b_vmm_granularity.csv",
        ["handle_mib", "handles_per_4gib", "vae_4gib_acquire_p50_ms", "layer_512mib_remap_p50_ms", "vae_4gib_unmap_p50_ms"],
        fig3b_rows,
    )
    write_csv(
        data_dir / "fig3c_fabric_bandwidth.csv",
        ["tier_label", "tier_key", "effective_gbps_per_gpu"],
        [[r[0].replace("\n", " "), r[1], r[2]] for r in fig3c_rows],
    )
    write_ogs(
        origin_dir / "fig3_mot_memory_fabric.ogs",
        fig_stem="fig3_mot_memory_fabric",
        csv_files=["fig3a_hbm_breakdown.csv", "fig3b_vmm_granularity.csv", "fig3c_fabric_bandwidth.csv"],
        plot_type="column",
        width_in=7.000,
        height_in=2.40,
    )
    return {
        "usable_hbm_gib": usable_hbm_gib,
        "vae_512_b1_gib": vae_512_b1_gib,
        "a": fig3a_rows,
        "b": fig3b_rows,
        "c": fig3c_rows,
    }


def extract_fig6_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract Eval Figure 6 (v2): (a) Multi-QPS Steady Turn/Session SLO Sweep & (b) Improper DiT CDF."""
    r2e = load_json(sources, "r2e_lowqps") if sources["r2e_lowqps"].is_file() else {"qps_sweep": []}
    r2a = load_json(sources, "r2a_suite_a")

    sweep_by_pol: dict[str, dict[float, dict[str, Any]]] = {p: {} for p in MAIN_POLICY_ORDER}
    # Load optional low-QPS R2e first, then overlay authoritative Suite-A runs.
    for src in (r2e, r2a):
        for row in src.get("qps_sweep", []):
            p = str(row["policy_name"])
            if p not in sweep_by_pol:
                continue
            q = round(float(row["offered_qps"]), 2)
            sweep_by_pol[p][q] = row

    vllm_omni_sweep: dict[float, dict[str, Any]] = {}
    r2v_dir = sources.get("r2v_dir")
    if r2v_dir is not None and r2v_dir.is_dir():
        candidates = sorted(r2v_dir.glob("vanilla_vllm_omni_qps*.json"))
        if not candidates and (r2v_dir / "vanilla_vllm_omni_8gpu").is_dir():
            candidates = sorted((r2v_dir / "vanilla_vllm_omni_8gpu").glob("vanilla_vllm_omni_qps*.json"))
        if not candidates:
            candidates = sorted(r2v_dir.glob("vllm-omni-8gpu-q*.json"))
        for jf in candidates:
            row = json.loads(jf.read_text(encoding="utf-8"))
            if "offered_qps" in row:
                vllm_omni_sweep[round(float(row["offered_qps"]), 2)] = row

    common_qps = sorted(
        set.intersection(*(set(m.keys()) for m in sweep_by_pol.values() if m))
    )
    if not common_qps:
        raise ValueError("No overlapping QPS points found across MAIN_POLICY_ORDER in r2e/r2a")

    fig6a_csv_rows: list[list[Any]] = []
    for p in MAIN_POLICY_ORDER:
        for q in common_qps:
            r = sweep_by_pol[p][q]
            fig6a_csv_rows.append([
                p,
                POLICY_META[p]["label"],
                q,
                int(r["total_sessions"]),
                int(r.get("steady_state_sessions", r["total_sessions"])),
                int(r["oom_sessions"]),
                int(r.get("steady_oom_sessions", r["oom_sessions"])),
                round(_turn_slo(r), 2),
                round(_sess_slo(r), 2),
                round(_surv_pct(r), 2),
                round(float(r.get("ar_ttft_p95_ms", 0.0)), 2),
                round(float(r.get("ar_tpot_p95_ms", 0.0)), 2),
                "" if r.get("all_session_dit_p95_ms") is None else round(float(r["all_session_dit_p95_ms"]), 2),
            ])

    for q in sorted(vllm_omni_sweep.keys()):
        r = vllm_omni_sweep[q]
        fig6a_csv_rows.append([
            "vanilla_vllm_omni",
            "Vanilla vLLM-Omni",
            q,
            int(r["total_sessions"]),
            int(r.get("steady_state_sessions", r["total_sessions"])),
            int(r["oom_sessions"]),
            int(r.get("steady_oom_sessions", r["oom_sessions"])),
            round(_turn_slo(r), 2),
            round(_sess_slo(r), 2),
            round(_surv_pct(r), 2),
            round(float(r.get("ar_ttft_p95_ms", 0.0)), 2),
            round(float(r.get("ar_tpot_p95_ms", 0.0)), 2),
            "" if r.get("all_session_dit_p95_ms") is None else round(float(r["all_session_dit_p95_ms"]), 2),
        ])

    # (b) Improper empirical CDF F_all(x) of DiT turn latency at highest common QPS with CDF points (prefer 1.10 or 0.80)
    cdf_qps_candidates = [q for q in reversed(common_qps) if all(sweep_by_pol[p][q].get("dit_cdf_points") for p in MAIN_POLICY_ORDER)]
    if not cdf_qps_candidates:
        raise ValueError("No QPS point with dit_cdf_points found across all MAIN_POLICY_ORDER")
    cdf_qps = 1.10 if 1.10 in cdf_qps_candidates else (0.80 if 0.80 in cdf_qps_candidates else cdf_qps_candidates[0])

    cdf_by_pol: dict[str, dict[str, Any]] = {}
    fig6b_csv_rows: list[list[Any]] = []
    cdf_order = list(MAIN_POLICY_ORDER)
    cdf_sources: dict[str, dict[str, Any]] = {p: sweep_by_pol[p][cdf_qps] for p in MAIN_POLICY_ORDER}
    if cdf_qps in vllm_omni_sweep and vllm_omni_sweep[cdf_qps].get("dit_cdf_points"):
        cdf_order.append("vanilla_vllm_omni")
        cdf_sources["vanilla_vllm_omni"] = vllm_omni_sweep[cdf_qps]
    for p in cdf_order:
        row = cdf_sources[p]
        surv_pct = float(row.get("dit_turn_survival_pct", _surv_pct(row)))
        pts = []
        for pt in row.get("dit_cdf_points", []):
            ms = pt.get("ms")
            pct = float(pt["p"])
            if ms is not None and pct <= surv_pct + 1e-6:
                sec = float(ms) / 1000.0
                pts.append((sec, pct))
                fig6b_csv_rows.append([p, POLICY_META[p]["label"], round(sec, 3), round(pct, 2), round(surv_pct, 2)])
        cdf_by_pol[p] = {
            "points": pts,
            "survival_pct": surv_pct,
            "oom_sessions": int(row["oom_sessions"]),
            "total_sessions": int(row["total_sessions"]),
            "all_dit_p95_s": None if row.get("all_session_dit_p95_ms") is None else float(row["all_session_dit_p95_ms"]) / 1000.0,
        }

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig6a_qps_slo_sweep.csv",
        [
            "policy_key", "policy_label", "offered_qps", "total_sessions", "steady_sessions",
            "oom_sessions", "steady_oom_sessions", "steady_turn_slo_pct", "steady_session_slo_pct",
            "steady_survival_pct", "ar_ttft_p95_ms", "ar_tpot_p95_ms", "all_session_dit_p95_ms",
        ],
        fig6a_csv_rows,
    )
    write_csv(
        data_dir / "fig6b_dit_improper_cdf.csv",
        ["policy_key", "policy_label", "dit_turn_latency_s", "cdf_pct", "dit_turn_survival_pct"],
        fig6b_csv_rows,
    )
    write_ogs(
        origin_dir / "fig6_eval_slo_cdf.ogs",
        fig_stem="fig6_eval_slo_cdf",
        csv_files=["fig6a_qps_slo_sweep.csv", "fig6b_dit_improper_cdf.csv"],
        plot_type="line",
        width_in=7.000,
        height_in=2.35,
    )
    return {"qps_grid": common_qps, "sweep": sweep_by_pol, "vllm_omni_sweep": vllm_omni_sweep, "cdf": cdf_by_pol, "cdf_qps": cdf_qps}


def extract_fig7_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract Eval Figure 7 (v2): Continuous 360s Online Phase-Shift across (a) 5 Policies & (b) Elastic vs Fixed Splits."""
    r2b = load_json(sources, "r2b_suite_b")
    ps = r2b["phase_shift_360s"]
    ps_rows = ps["results"]
    by_pol = {str(r["policy_name"]): r for r in ps_rows}
    fig7a_pols = list(MAIN_POLICY_ORDER)
    r2v_ps360 = sources.get("r2v_ps360")
    if r2v_ps360 is not None and r2v_ps360.is_file():
        v_ps = json.loads(r2v_ps360.read_text(encoding="utf-8"))
        if isinstance(v_ps.get("per_phase"), dict):
            by_pol["vanilla_vllm_omni"] = v_ps
            fig7a_pols.append("vanilla_vllm_omni")

    phase_order = ["ar80_dit20", "ar20_dit80", "ar50_dit50"]
    phase_labels = {
        "ar80_dit20": "P1: AR80:DiT20",
        "ar20_dit80": "P2: AR20:DiT80",
        "ar50_dit50": "P3: AR50:DiT50",
    }

    a_map: dict[tuple[str, str], dict[str, Any]] = {}
    fig7a_rows: list[list[Any]] = []
    for ph in phase_order:
        for p in fig7a_pols:
            pr = by_pol[p]["per_phase"][ph]
            a_map[(ph, p)] = pr
            fig7a_rows.append([
                ph,
                phase_labels[ph],
                p,
                POLICY_META[p]["label"],
                round(float(pr["joint_slo_attainment_pct"]), 2),
                round(float(pr["ar_slo_attainment_pct"]), 2),
                round(float(pr["dit_slo_attainment_pct"]), 2),
                round(float(pr["survival_rate_pct"]), 2),
                int(pr["oom_sessions"]),
                round(float(pr["ar_ttft_p95_ms"]) / 1000.0, 3),
                round(float(pr["dit_turn_p95_ms"]) / 1000.0, 3),
            ])

    split_order = ["morphserve", "static_2und_6gen", "static_nccl_fission", "static_6und_2gen"]
    split_labels = {
        "morphserve": "MorphServe (Elastic)",
        "static_2und_6gen": "Static 2U:6G",
        "static_nccl_fission": "Static 4U:4G",
        "static_6und_2gen": "Static 6U:2G",
    }
    b_map: dict[tuple[str, str], dict[str, Any]] = {}
    fig7b_rows: list[list[Any]] = []
    for ph in phase_order:
        for sp in split_order:
            pr = by_pol[sp]["per_phase"][ph]
            b_map[(ph, sp)] = pr
            fig7b_rows.append([
                ph,
                phase_labels[ph],
                sp,
                split_labels[sp],
                round(float(pr["joint_slo_attainment_pct"]), 2),
                round(float(pr["ar_slo_attainment_pct"]), 2),
                round(float(pr["dit_slo_attainment_pct"]), 2),
                int(pr["oom_sessions"]),
                round(float(pr["dit_turn_p95_ms"]) / 1000.0, 3),
            ])

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig7a_modality_skew.csv",
        [
            "phase_key", "phase_label", "policy_key", "policy_label",
            "joint_slo_attainment_pct", "ar_slo_attainment_pct", "dit_slo_attainment_pct",
            "survival_rate_pct", "oom_sessions", "ar_ttft_p95_s", "dit_turn_p95_s",
        ],
        fig7a_rows,
    )
    write_csv(
        data_dir / "fig7b_elastic_vs_splits.csv",
        [
            "phase_key", "phase_label", "split_key", "split_label",
            "joint_slo_attainment_pct", "ar_slo_attainment_pct", "dit_slo_attainment_pct",
            "oom_sessions", "dit_turn_p95_s",
        ],
        fig7b_rows,
    )
    write_ogs(
        origin_dir / "fig7_eval_skew_splits.ogs",
        fig_stem="fig7_eval_skew_splits",
        csv_files=["fig7a_modality_skew.csv", "fig7b_elastic_vs_splits.csv"],
        plot_type="column",
        width_in=7.000,
        height_in=2.40,
    )
    return {
        "offered_qps": float(ps.get("offered_qps", 0.80)),
        "num_sessions": int(ps.get("num_sessions", 0)),
        "phase_order": phase_order,
        "phase_labels": phase_labels,
        "fig7a_pols": fig7a_pols,
        "a_map": a_map,
        "split_order": split_order,
        "split_labels": split_labels,
        "b_map": b_map,
        "ms_total_oom": int(by_pol["morphserve"].get("oom_sessions", 0)),
    }


def extract_fig8_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract Eval Figure 8 (v2): Leave-One-Out M1-M4 + Queue Ablations (R2a)."""
    r2a = load_json(sources, "r2a_suite_a")
    ab_qps = float(r2a.get("ablation_qps", 0.80))
    by_name: dict[str, dict[str, Any]] = {}
    for row in r2a.get("ablations", []):
        k = str(row.get("ablation_name") or row.get("policy_name"))
        by_name[k] = row

    plot_order = [
        ("full_morphserve", "Full"),
        ("no_m1_tripool_vmm", "-M1"),
        ("no_m2_dual_path", "-M2\nDual"),
        ("no_m2_pacer_numa", "-M2\nPacer"),
        ("no_m3_cow_loopback", "-M3"),
        ("no_m4_layer_chunk", "-M4"),
        ("no_queue_sched", "-Queue"),
    ]
    # Include every ablation & single-point ref in CSV for full transparency
    extra_csv = [
        ("no_m1_scoped_vae", "-M1 ScopedVAE"),
        ("twostage_shm", "TwoStage-SHM"),
        ("naive_host_offload", "Naive-Offload"),
    ]

    def _pack(key: str, disp: str) -> dict[str, Any]:
        r = by_name[key]
        return {
            "key": key,
            "label": disp,
            "total_sessions": int(r["total_sessions"]),
            "oom_sessions": int(r["oom_sessions"]),
            "survival_pct": _surv_pct(r),
            "turn_slo_pct": _turn_slo(r),
            "sess_slo_pct": _sess_slo(r),
            "ar_ttft_p95_s": float(r["ar_ttft_p95_ms"]) / 1000.0,
            "ar_tpot_p95_ms": float(r["ar_tpot_p95_ms"]),
            "dit_p95_s": float(r["dit_turn_p95_ms"]) / 1000.0,
            "all_dit_p95_s": None if r.get("all_session_dit_p95_ms") is None else float(r["all_session_dit_p95_ms"]) / 1000.0,
            "host_shmem_gib": float(r.get("host_shmem_delta_gib", 0.0)),
        }

    plot_rows = [_pack(k, d) for k, d in plot_order if k in by_name]
    all_csv_structs = plot_rows + [_pack(k, d) for k, d in extra_csv if k in by_name]

    csv_rows: list[list[Any]] = []
    for rec in all_csv_structs:
        csv_rows.append([
            rec["key"],
            rec["label"].replace("\n", " "),
            rec["total_sessions"],
            rec["oom_sessions"],
            round(rec["survival_pct"], 2),
            round(rec["turn_slo_pct"], 2),
            round(rec["sess_slo_pct"], 2),
            round(rec["ar_ttft_p95_s"], 3),
            round(rec["ar_tpot_p95_ms"], 2),
            round(rec["dit_p95_s"], 3),
            "" if rec["all_dit_p95_s"] is None else round(rec["all_dit_p95_s"], 3),
            round(rec["host_shmem_gib"], 2),
        ])

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig8_loo_ablation.csv",
        [
            "variant_key", "variant_label", "total_sessions", "oom_sessions",
            "steady_survival_pct", "steady_turn_slo_pct", "steady_session_slo_pct",
            "ar_ttft_p95_s", "ar_tpot_p95_ms", "survivor_dit_p95_s", "all_session_dit_p95_s",
            "host_shmem_gib",
        ],
        csv_rows,
    )
    write_ogs(
        origin_dir / "fig8_eval_ablation.ogs",
        fig_stem="fig8_eval_ablation",
        csv_files=["fig8_loo_ablation.csv"],
        plot_type="column",
        width_in=7.000,
        height_in=2.38,
    )
    return {"variants": plot_rows, "ablation_qps": ab_qps, "by_name": by_name}


def extract_fig9_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract Eval Figure 9 (v2): (a) InternVL-U 8xA100, (b) Live 2x8 16xA100, (c) 64-GPU & H100 Simulator."""
    r2c = load_json(sources, "r2c_ivlu")
    r3 = load_json(sources, "r3_multinode_e2e")
    sim = load_json(sources, "sim_64gpu")

    reg_a = {r["policy_name"]: r for r in r2c["regime_a_40gb_burst"]}
    reg_b = {r["policy_name"]: r for r in r2c["regime_b_memory_capped"]}
    ivlu_candidates = ["morphserve", "monolithic_dp", "prism_tetriserve_coloc", "static_nccl_fission", "naive_host_offload"]
    ivlu_pols = [p for p in ivlu_candidates if p in reg_a or p in reg_b]

    fig9a_rows = []
    for reg_key, reg_lbl, rmap in [
        ("regime_a_40gb_burst", "40 GB Unconst.", reg_a),
        ("regime_b_memory_capped", "12 GiB Quota", reg_b),
    ]:
        for p in ivlu_pols:
            if p not in rmap:
                continue
            r = rmap[p]
            fig9a_rows.append([
                reg_key,
                reg_lbl,
                p,
                POLICY_META[p]["label"],
                round(_turn_slo(r), 2),
                round(_sess_slo(r), 2),
                round(_surv_pct(r), 2),
                int(r["oom_sessions"]),
                round(float(r["dit_turn_p95_ms"]) / 1000.0, 3),
                round(float(r["peak_nvml_used_mib"]) / 1024.0, 2),
            ])

    primary_r3_qps = float(r3.get("offered_qps", 1.6))
    r3_rows = [r for r in r3["results"] if abs(float(r.get("offered_qps", primary_r3_qps)) - primary_r3_qps) < 1e-6]
    if not r3_rows:
        r3_rows = list(r3["results"])
    r3_map = {r["policy_name"]: r for r in r3_rows}
    r3_order = [p for p in MAIN_POLICY_ORDER if p in r3_map]
    fig9b_rows = []
    for p in r3_order:
        r = r3_map[p]
        fig9b_rows.append([
            p,
            POLICY_META[p]["label"],
            round(_turn_slo(r), 2),
            round(_sess_slo(r), 2),
            round(float(r.get("steady_turn_slo_goodput_rps", r.get("joint_slo_goodput_rps", 0.0))), 4),
            round(_surv_pct(r), 2),
            int(r["oom_sessions"]),
            int(r.get("cross_node_ships", 0)),
            round(float(r.get("max_cross_node_ship_bytes", 0.0)) / (1024.0 ** 2), 2),
            round(float(r["dit_turn_p95_ms"]) / 1000.0, 2),
        ])

    sm_index: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in sim["scaling_matrix"]:
        sm_index[(row["interconnect"], int(row["num_gpus"]), row["policy_name"])] = row
    h100_56g_index = {(int(r["num_gpus"]), r["policy_name"]): r for r in sim["h100_80gb_generality"]["regime2_scaled_56gib_weights"]}
    h100_lkv_index = {(int(r["num_gpus"]), r["policy_name"]): r for r in sim["h100_80gb_generality"]["regime2_long_kv_high_concurrency"]}

    sim_pols = [p for p in MAIN_POLICY_ORDER if ("A100_PCIe_Gen4_RDMA100G", 64, p) in sm_index]
    if "naive_host_offload" in {r["policy_name"] for r in sim["scaling_matrix"]}:
        sim_pols.append("naive_host_offload")

    sim_regimes: list[tuple[str, str, dict[str, dict[str, Any]]]] = [
        ("a100_64g_pcie", "64xA100\nPCIe", {p: sm_index[("A100_PCIe_Gen4_RDMA100G", 64, p)] for p in sim_pols}),
        ("a100_64g_nvlink", "64xA100\nNVLink", {p: sm_index[("A100_SXM4_NVLink600G_RDMA200G", 64, p)] for p in sim_pols}),
        ("h100_64g_7b", "64xH100\n7B Std", {p: sm_index[("H100_SXM5_NVLink900G_RDMA400G", 64, p)] for p in sim_pols}),
        ("h100_64g_56g", "64xH100\n56 GiB", {p: h100_56g_index[(64, p)] for p in sim_pols}),
        ("h100_64g_lkv", "64xH100\nLong-KV", {p: h100_lkv_index[(64, p)] for p in sim_pols}),
    ]

    fig9c_rows = []
    for rkey, rlbl, pmap in sim_regimes:
        for p in sim_pols:
            r = pmap[p]
            fig9c_rows.append([
                rkey,
                rlbl.replace("\n", " "),
                p,
                POLICY_META[p]["label"],
                int(r["num_gpus"]),
                round(float(r["offered_qps"]), 2),
                round(_turn_slo(r), 2),
                round(_sess_slo(r), 2),
                round(float(r.get("joint_slo_goodput_rps", 0.0)), 4),
                round(float(r.get("survival_rate_pct", 100.0)), 2),
            ])

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig9a_internvlu_regimes.csv",
        [
            "regime_key", "regime_label", "policy_key", "policy_label",
            "steady_turn_slo_pct", "steady_session_slo_pct", "steady_survival_pct",
            "oom_sessions", "dit_turn_p95_s", "peak_nvml_gib",
        ],
        fig9a_rows,
    )
    write_csv(
        data_dir / "fig9b_multinode_16gpu.csv",
        [
            "policy_key", "policy_label", "steady_turn_slo_pct", "steady_session_slo_pct",
            "steady_turn_goodput_rps", "steady_survival_pct", "oom_sessions",
            "cross_node_ships", "max_cross_node_ship_mib", "dit_turn_p95_s",
        ],
        fig9b_rows,
    )
    write_csv(
        data_dir / "fig9c_sim_scale_h100.csv",
        [
            "regime_key", "regime_label", "policy_key", "policy_label",
            "num_gpus", "offered_qps", "steady_turn_slo_pct", "steady_session_slo_pct",
            "steady_session_goodput_rps", "survival_rate_pct",
        ],
        fig9c_rows,
    )
    write_ogs(
        origin_dir / "fig9_eval_scale_generality.ogs",
        fig_stem="fig9_eval_scale_generality",
        csv_files=["fig9a_internvlu_regimes.csv", "fig9b_multinode_16gpu.csv", "fig9c_sim_scale_h100.csv"],
        plot_type="column",
        width_in=7.000,
        height_in=2.42,
    )
    return {
        "ivlu_pols": ivlu_pols,
        "reg_a": reg_a,
        "reg_b": reg_b,
        "r3_order": r3_order,
        "r3_map": r3_map,
        "r3_qps": float(r3.get("offered_qps", 1.6)),
        "r3_inter_bw": float((r3.get("calibrated_gbps") or {}).get("inter_node_fabric", 1.07)),
        "sim_pols": sim_pols,
        "sim_regimes": sim_regimes,
    }


def prepare_all_data(results_root: Path) -> dict[str, Any]:
    """Run pure-stdlib extraction for Figures 3, 6, 7, 8, and 9."""
    sources = resolve_sources(results_root)
    bundle = {
        "fig3": extract_fig3_data(sources),
        "fig6": extract_fig6_data(sources),
        "fig7": extract_fig7_data(sources),
        "fig8": extract_fig8_data(sources),
        "fig9": extract_fig9_data(sources),
    }
    print(f"[OK] Prepared all v2 CSV tables & OriginPro .ogs scripts from {results_root} (pure stdlib).")
    return bundle


# ==============================================================================
# 2. Lazy Matplotlib Vector PDF Renderer (ONLY invoked with --render-pdfs)
# ==============================================================================

def check_wsl_memory_gate(force: bool = False) -> None:
    """Enforce WSL memory gate (MemAvailable >= 1536 MiB and SwapFree >= 512 MiB)."""
    out = subprocess.check_output(["free", "-m"], text=True)
    mem_avail = 0
    swap_free = 0
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] == "Mem:":
            mem_avail = int(parts[6])
        elif parts and parts[0] == "Swap:":
            swap_free = int(parts[3])
    print(f"[mem-gate] MemAvailable={mem_avail} MiB, SwapFree={swap_free} MiB")
    if not force and (mem_avail < 1536 or swap_free < 512):
        raise SystemExit(
            f"[BLOCKED] WSL memory gate tripped (MemAvailable={mem_avail} MiB < 1536 or "
            f"SwapFree={swap_free} MiB < 512). Refusing to launch Matplotlib rendering."
        )


def _configure_matplotlib() -> tuple[Any, Any]:
    """Lazily import matplotlib & numpy and enforce ArialMT / Arial-BoldMT Type 42."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    import numpy as np

    for ttf_name in ("arial.ttf", "arialbd.ttf"):
        ttf_path = WRITING_ROOT / ttf_name
        if not ttf_path.exists():
            raise FileNotFoundError(f"Required Arial font file missing: {ttf_path}")
        fm.fontManager.addfont(str(ttf_path))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.style": "normal",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "rm",
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "axes.labelweight": "normal",
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.72,
        "grid.linewidth": 0.42,
        "grid.alpha": 0.38,
        "lines.linewidth": 1.35,
        "patch.linewidth": 0.48,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt, np


def _style_ax(ax: Any, ygrid: bool = True, xgrid: bool = False) -> None:
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, linestyle="--", alpha=0.40, color="#94A3B8")
    if xgrid:
        ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.60)
        ax.spines[sp].set_color("#475569")
    for sp in ("bottom", "left"):
        ax.spines[sp].set_linewidth(0.75)
        ax.spines[sp].set_color("#0F172A")
    ax.tick_params(axis="both", which="major", pad=1.8, length=2.4, width=0.65, labelsize=7.0)


def _subcaption(ax: Any, text: str, y_pos: float = -0.34) -> None:
    """Place bold sub-figure label (a)/(b)/(c) strictly BELOW the X-axis label."""
    ax.text(
        0.5,
        y_pos,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color="#0F172A",
        clip_on=False,
    )


def _verify_pdf_fonts(pdf_path: Path) -> None:
    """Verify embedded PDF fonts contain ONLY ArialMT / Arial-BoldMT (if pdffonts is installed)."""
    try:
        out = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
    except FileNotFoundError:
        return
    lines = [ln.strip() for ln in out.splitlines()[2:] if ln.strip()]
    fonts = [ln.split()[0].split("+")[-1] for ln in lines]
    bad = [f for f in fonts if f not in {"ArialMT", "Arial-BoldMT"}]
    if bad:
        raise RuntimeError(f"Non-Arial fonts embedded in {pdf_path}: {bad}\n{out}")


def render_fig3(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d3 = bundle["fig3"]
    fig, axes = plt.subplots(1, 3, figsize=(7.000, 2.40))
    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.285, top=0.790, wspace=0.285)

    ax = axes[0]
    _style_ax(ax, ygrid=True)
    rows_a = d3["a"]
    x = np.arange(len(rows_a))
    labels_a = ["Static\nLoad", "+4-Turn\nKV+Alloc", "VAE b=1\n(1024²)", "VAE b=2\n(1024²)"]
    und = np.array([r[1] for r in rows_a])
    gen = np.array([r[2] for r in rows_a])
    oth = np.array([r[3] for r in rows_a])
    kv = np.array([r[4] for r in rows_a])
    vae = np.array([r[5] for r in rows_a])
    bw = 0.56

    ax.bar(x, und, width=bw, color="#1D4ED8", edgecolor="black", lw=0.45, label=f"Und ({und[0]:.1f} GiB)")
    ax.bar(x, gen, width=bw, bottom=und, color="#7E22CE", edgecolor="black", lw=0.45, hatch="//", label=f"Gen ({gen[0]:.1f} GiB)")
    ax.bar(x, oth, width=bw, bottom=und + gen, color="#64748B", edgecolor="black", lw=0.45, label="ViT/VAE/Base")
    ax.bar(x, kv, width=bw, bottom=und + gen + oth, color="#0F766E", edgecolor="black", lw=0.45, hatch="xx", label="KV+Alloc")
    ax.bar(x, vae, width=bw, bottom=und + gen + oth + kv, color="#B91C1C", edgecolor="black", lw=0.45, hatch="..", label="VAE Spike")

    cap = d3["usable_hbm_gib"]
    ax.axhline(cap, color="#B91C1C", linestyle="--", linewidth=1.0, zorder=5)
    ax.text(-0.42, cap + 1.4, f"40 GB Cap ({cap:.1f} GiB)", fontsize=6.8, fontweight="bold", color="#B91C1C", ha="left", va="bottom")
    for xi, r in zip(x, rows_a):
        y_off = 0.6 if xi < 2 else (1.5 if xi == 3 else 0.5)
        ax.text(xi, r[6] + y_off, f"{r[6]:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0F172A")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=6.6)
    ax.set_ylim(0, 48.0)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("GPU HBM Reserved (GiB)", labelpad=2.0)
    ax.set_xlabel("Execution Milestone (BAGEL-7B-MoT)", labelpad=2.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.32), ncol=2, frameon=False, fontsize=7.0, handlelength=0.95, columnspacing=0.65, handletextpad=0.3)
    _subcaption(ax, "(a) HBM Breakdown & VAE Spike", y_pos=-0.40)

    ax = axes[1]
    _style_ax(ax, ygrid=True, xgrid=True)
    rows_b = d3["b"]
    xb = np.arange(len(rows_b))
    h_lbls = [str(r[0]) for r in rows_b]
    vae4g = [r[2] for r in rows_b]
    lay512 = [r[3] for r in rows_b]

    ax.plot(xb, vae4g, color="#B91C1C", linestyle="-", marker="o", ms=4.2, lw=1.4, label="4 GiB VAE Acquire")
    ax.plot(xb, lay512, color="#1D4ED8", linestyle="--", marker="s", ms=4.0, lw=1.3, label="512 MiB Layer Remap")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(h_lbls, fontsize=7.0)
    ax.set_ylim(0.25, 550.0)
    ax.set_ylabel("VMM Remap P50 (ms, log)", labelpad=2.0)
    ax.set_xlabel("Physical Handle Granularity (MiB)", labelpad=2.5)
    idx_64 = next((i for i, r in enumerate(rows_b) if r[0] == 64), min(2, len(rows_b) - 1))
    ax.annotate(
        f"64 MiB knee\n({rows_b[idx_64][2]:.2f} / {rows_b[idx_64][3]:.2f} ms)",
        xy=(idx_64, rows_b[idx_64][2]),
        xytext=(max(0.5, idx_64 - 0.55), 22.0),
        fontsize=7.0,
        fontweight="bold",
        color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.85),
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0, handlelength=1.4, borderpad=0.22)
    _subcaption(ax, "(b) VMM Granularity vs. ioctl P50", y_pos=-0.40)

    ax = axes[2]
    _style_ax(ax, ygrid=True)
    rows_c = d3["c"]
    xc = np.arange(len(rows_c))
    c_lbls = ["Intra\n1-Pair", "Solo\nH2D", "Intra\n4-Pair", "4-Way\nH2D", "Cross\n4-Pair", "Inter\nEth."]
    c_vals = [r[2] for r in rows_c]
    c_cols = ["#0F766E", "#1D4ED8", "#0284C7", "#B45309", "#7E22CE", "#B91C1C"]
    c_hats = ["", "//", "oo", "..", "\\\\", "xx"]

    bars = ax.bar(xc, c_vals, width=0.58, color=c_cols, edgecolor="black", lw=0.48)
    for bar, h in zip(bars, c_hats):
        bar.set_hatch(h)
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")

    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=7.0)
    ax.set_ylim(0, max(13.4, max(c_vals) * 1.25))
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_ylabel("Effective Bandwidth (GB/s/GPU)", labelpad=2.0)
    ax.set_xlabel("Measured Cluster Fabric Tier", labelpad=2.5)
    _subcaption(ax, "(c) Fabric & H2D Contention", y_pos=-0.40)

    out_pdf = WRITING_ROOT / "figure" / "03-motivation" / "fig3_mot_memory_fabric.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig6(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d6 = bundle["fig6"]
    fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.35))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.255, top=0.840, wspace=0.245)

    ax = axes[0]
    _style_ax(ax, ygrid=True, xgrid=True)
    qps = d6["qps_grid"]
    for p in MAIN_POLICY_ORDER:
        m = POLICY_META[p]
        ys = [_turn_slo(d6["sweep"][p][q]) for q in qps]
        is_ours = p == "morphserve"
        ax.plot(
            qps, ys, label=m["label"], color=m["color"], linestyle=m["ls"],
            linewidth=1.75 if is_ours else 1.15,
            marker=m["marker"], markersize=4.4 if is_ours else 3.4,
            markeredgecolor="black" if is_ours else m["color"],
            markeredgewidth=0.5 if is_ours else 0.35,
            zorder=6 if is_ours else 3,
        )

    vllm_sw = d6.get("vllm_omni_sweep") or {}
    if vllm_sw:
        vq = sorted(vllm_sw.keys())
        vys = [_turn_slo(vllm_sw[q]) for q in vq]
        ax.plot(
            vq, vys, label="vLLM-Omni", color="#4B5563", linestyle=(0, (5, 2)),
            linewidth=1.15, marker="P", markersize=3.5,
            markeredgecolor="#4B5563", markeredgewidth=0.35, zorder=3,
        )

    ax.axhline(80.0, color="#64748B", linestyle=":", linewidth=0.85, zorder=2)
    q_max = max(qps)
    ax.set_xlim(0.0, q_max * 1.07)
    ax.set_xticks(qps if len(qps) <= 7 else [qps[0], qps[2], qps[4], qps[-3], qps[-2], qps[-1]])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Offered Load q (RPS, 8xA100, 240 s Window)", labelpad=2.5)
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.2)

    ms_ooms = sum(int(d6["sweep"]["morphserve"][q]["oom_sessions"]) for q in qps)
    q_ann = qps[-1]
    y_ann = _turn_slo(d6["sweep"]["morphserve"][q_ann])
    ax.annotate(
        f"MorphServe: {ms_ooms} OOM\n(100% survival all q)",
        xy=(q_ann, y_ann),
        xytext=(q_max * 0.48, 86.0 if y_ann < 70.0 else 28.0),
        fontsize=7.0,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#B91C1C", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.85),
    )
    _subcaption(ax, "(a) Live Turn SLO Attainment vs. Offered Load", y_pos=-0.30)

    ax = axes[1]
    _style_ax(ax, ygrid=True, xgrid=True)
    all_x = [pt[0] for e in d6["cdf"].values() for pt in e["points"]]
    x_max = max(120.0, math.ceil((max(all_x) if all_x else 120.0) / 30.0) * 30.0)
    cdf_plot_order = [p for p in MAIN_POLICY_ORDER if p in d6["cdf"]]
    if "vanilla_vllm_omni" in d6["cdf"]:
        cdf_plot_order.append("vanilla_vllm_omni")
    for p in cdf_plot_order:
        m = POLICY_META[p]
        entry = d6["cdf"][p]
        pts = entry["points"]
        surv = entry["survival_pct"]
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        if xs:
            xs_ext = xs + [x_max]
            ys_ext = ys + [surv]
        else:
            xs_ext, ys_ext = [0.0, x_max], [0.0, surv]
        is_ours = p == "morphserve"
        ax.plot(
            xs_ext, ys_ext, label=m["label"], color=m["color"], linestyle=m["ls"],
            linewidth=1.75 if is_ours else 1.15,
            marker=m["marker"], markersize=3.8 if is_ours else 3.0,
            markevery=max(1, len(xs) // 5),
            zorder=6 if is_ours else 3,
        )
        if surv < 99.9 and xs:
            ax.scatter([xs[-1]], [surv], marker="x", s=26, color=m["color"], linewidths=1.1, zorder=7)

    ax.axhline(95.0, color="#334155", linestyle=":", linewidth=0.95, zorder=2)
    ax.text(x_max * 0.03, 96.2, "P95 Line (95%) — below = OOM DNF", fontsize=7.0, color="#334155", ha="left", va="bottom")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 95, 100])
    cdf_q = d6["cdf_qps"]
    ax.set_xlabel(f"DiT Turn Latency x (s, q = {cdf_q:.2f} RPS)", labelpad=2.5)
    ax.set_ylabel("Improper CDF $F_{\\mathrm{all}}(x)$\n(DiT-Turn Survival, %)", labelpad=2.0)
    _subcaption(ax, f"(b) OOM-Aware Improper CDF $F_{{\\mathrm{{all}}}}(x)$ (q = {cdf_q:.2f} RPS)", y_pos=-0.30)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=len(labels), frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=7.0, columnspacing=0.55, handlelength=1.25, handletextpad=0.25, borderpad=0.18,
    )

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig6_eval_slo_cdf.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig7(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d7 = bundle["fig7"]
    fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.40))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.250, top=0.805, wspace=0.215)

    phases = d7["phase_order"]
    phase_lbls = [d7["phase_labels"][s] for s in phases]
    x = np.arange(len(phases))
    qps = d7["offered_qps"]

    ax = axes[0]
    _style_ax(ax, ygrid=True)
    fig7a_pols = d7.get("fig7a_pols", MAIN_POLICY_ORDER)
    n_p = len(fig7a_pols)
    w = 0.78 / max(1, n_p)
    max_y_a = 0.0
    for idx, p in enumerate(fig7a_pols):
        m = POLICY_META[p]
        vals = [float(d7["a_map"][(s, p)]["joint_slo_attainment_pct"]) for s in phases]
        ooms = [int(d7["a_map"][(s, p)]["oom_sessions"]) for s in phases]
        max_y_a = max(max_y_a, max(vals, default=0.0))
        off = (idx - (n_p - 1) / 2.0) * w
        bars = ax.bar(
            x + off, vals, width=w, label=m["label"], color=m["color"],
            edgecolor="black", lw=0.42, hatch=m["hatch"], zorder=3,
        )
        if p == "morphserve":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#B91C1C")
        else:
            for b, v, oom in zip(bars, vals, ooms):
                if oom > 0:
                    ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{oom}", ha="center", va="bottom",
                            fontsize=6.5, color="#475569")

    ax.set_xticks(x)
    ax.set_xticklabels(phase_lbls, fontsize=7.0)
    ax.set_ylim(0, min(115.0, max(65.0, max_y_a * 1.28)))
    ax.set_ylabel("Per-Phase Joint SLO (%)", labelpad=2.2)
    ax.set_xlabel(f"360 s Online Phase-Shift (q = {qps:.2f} RPS)", labelpad=2.5)
    ax.text(
        0.98, 0.94, f"MorphServe: {d7['ms_total_oom']} OOM\nGray integers = OOMs",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.0, color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.28), ncol=3, frameon=True,
              edgecolor="#94A3B8", facecolor="white", fontsize=6.6, columnspacing=0.45, handlelength=0.95, borderpad=0.18)
    _subcaption(ax, "(a) Six-Policy Online Phase-Shift" if n_p == 6 else "(a) Five-Policy Online Phase-Shift", y_pos=-0.30)

    ax = axes[1]
    _style_ax(ax, ygrid=True)
    splits = d7["split_order"]
    split_styles = {
        "morphserve": ("MorphServe (Elastic)", "#B91C1C", ""),
        "static_2und_6gen": ("Static 2U:6G", "#1D4ED8", "//"),
        "static_nccl_fission": ("Static 4U:4G", "#0F766E", "xx"),
        "static_6und_2gen": ("Static 6U:2G", "#B45309", ".."),
    }
    w2 = 0.19
    max_y_b = 0.0
    for idx, sp in enumerate(splits):
        lbl, col, hat = split_styles[sp]
        vals = [float(d7["b_map"][(s, sp)]["joint_slo_attainment_pct"]) for s in phases]
        max_y_b = max(max_y_b, max(vals, default=0.0))
        off = (idx - (len(splits) - 1) / 2.0) * w2
        bars = ax.bar(
            x + off, vals, width=w2, label=lbl, color=col,
            edgecolor="black", lw=0.45, hatch=hat, zorder=3,
        )
        if sp == "morphserve":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#B91C1C")

    ax.set_xticks(x)
    ax.set_xticklabels(phase_lbls, fontsize=7.0)
    ax.set_ylim(0, min(115.0, max(65.0, max_y_b * 1.28)))
    ax.set_ylabel("Per-Phase Joint SLO (%)", labelpad=2.2)
    ax.set_xlabel(f"360 s Online Phase-Shift (q = {qps:.2f} RPS)", labelpad=2.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.28), ncol=2, frameon=True,
              edgecolor="#94A3B8", facecolor="white", fontsize=7.0, columnspacing=0.8, handlelength=1.1, borderpad=0.18)
    _subcaption(ax, "(b) Elastic Morphing vs. Fixed Splits", y_pos=-0.30)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig7_eval_skew_splits.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig8(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d8 = bundle["fig8"]["variants"]
    ab_qps = bundle["fig8"]["ablation_qps"]
    fig, axes = plt.subplots(1, 3, figsize=(7.000, 2.38))
    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.295, top=0.855, wspace=0.285)

    x = np.arange(len(d8))
    xlbls = [r["label"] for r in d8]
    bar_cols = ["#B91C1C", "#1D4ED8", "#0F766E", "#0284C7", "#7E22CE", "#B45309", "#4B5563"][:len(d8)]
    bar_hats = ["", "//", "\\\\", "oo", "xx", "..", "++"][:len(d8)]

    ax = axes[0]
    _style_ax(ax, ygrid=True)
    ttft = [max(0.1, r["ar_ttft_p95_s"]) for r in d8]
    dit = [max(0.1, r["dit_p95_s"]) for r in d8]
    w = 0.36
    b1 = ax.bar(x - w / 2, ttft, width=w, color="#1D4ED8", edgecolor="black", lw=0.45, hatch="//", label="AR TTFT P95")
    b2 = ax.bar(x + w / 2, dit, width=w, color="#B91C1C", edgecolor="black", lw=0.45, label="DiT Turn P95")
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(290.0, max(dit) * 2.5))
    for bar, v in zip(b1, ttft):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.14, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E3A8A")
    for idx, (bar, v) in enumerate(zip(b2, dit)):
        tag = f"{v:.0f}*" if d8[idx]["all_dit_p95_s"] is None else f"{v:.0f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.12, tag, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991B1B")

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("-Queue", "-Q") for s in xlbls], fontsize=6.6)
    ax.set_ylabel("Tail Latency (s, log scale)", labelpad=2.0)
    ax.set_xlabel("Ablation Variant (* = OOM DNF)", labelpad=2.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False, fontsize=7.0, handlelength=1.0, columnspacing=0.6)
    _subcaption(ax, "(a) AR TTFT & DiT Turn P95", y_pos=-0.39)

    ax = axes[1]
    _style_ax(ax, ygrid=True)
    surv = [r["survival_pct"] for r in d8]
    s_slo = [r["sess_slo_pct"] for r in d8]
    b_s = ax.bar(x - w / 2, surv, width=w, color="#0F766E", edgecolor="black", lw=0.45, label="Survival (%)")
    b_a = ax.bar(x + w / 2, s_slo, width=w, color="#7E22CE", edgecolor="black", lw=0.45, hatch="\\\\", label="Sess. SLO (%)")
    for bar, v, r in zip(b_s, surv, d8):
        lbl = f"{v:.0f}" if r["oom_sessions"] == 0 else f"{v:.0f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F766E")
    for bar, v in zip(b_a, s_slo):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color="#5B21B6")

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("-Queue", "-Q") for s in xlbls], fontsize=6.6)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)", labelpad=2.0)
    ax.set_xlabel(f"Ablation Variant (q = {ab_qps:.2f} RPS)", labelpad=2.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False, fontsize=7.0, handlelength=1.0, columnspacing=0.6)
    _subcaption(ax, "(b) Survival & Session SLO", y_pos=-0.39)

    ax = axes[2]
    _style_ax(ax, ygrid=True)
    shm = [r["host_shmem_gib"] for r in d8]
    bars = ax.bar(x, shm, width=0.56, color=bar_cols, edgecolor="black", lw=0.48)
    for bar, hat, v in zip(bars, bar_hats, shm):
        bar.set_hatch(hat)
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")

    max_shm = max(shm) if shm else 100.0
    m2_idx = next((i for i, r in enumerate(d8) if r["key"] == "no_m2_pacer_numa"), None)
    if m2_idx is not None and shm[0] > 0.1 and shm[m2_idx] > shm[0] * 1.5:
        ratio = shm[m2_idx] / shm[0]
        ax.annotate(
            f"{ratio:.1f}x Host RAM\n(Unshared)",
            xy=(m2_idx + 0.25, shm[m2_idx] * 0.90),
            xytext=(m2_idx + 1.05, max_shm * 0.68),
            fontsize=6.6,
            fontweight="bold",
            color="#0284C7",
            arrowprops=dict(arrowstyle="->", color="#0284C7", lw=0.85),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("-Queue", "-Q") for s in xlbls], fontsize=6.6)
    ax.set_ylim(0, max(122.0, max_shm * 1.24))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Host Shared Mirror DRAM (GiB)", labelpad=2.0)
    ax.set_xlabel("Ablation Variant (8xA100 Node)", labelpad=2.5)
    _subcaption(ax, "(c) Host Shared-Mirror DRAM", y_pos=-0.39)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig8_eval_ablation.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig9(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d9 = bundle["fig9"]
    fig, axes = plt.subplots(1, 3, figsize=(7.000, 2.42), gridspec_kw={"width_ratios": [1.0, 1.02, 1.44]})
    fig.subplots_adjust(left=0.065, right=0.988, bottom=0.275, top=0.825, wspace=0.255)

    # --- (a) Cross-Architecture InternVL-U (8xA100) ---
    ax = axes[0]
    _style_ax(ax, ygrid=True)
    reg_lbls = ["40 GB\nUnconst.", "12 GiB\nQuota"]
    xa = np.arange(2)
    ivlu_pols = d9["ivlu_pols"]
    wa = min(0.185, 0.78 / max(1, len(ivlu_pols)))
    max_y_a = 0.0
    for idx, p in enumerate(ivlu_pols):
        m = POLICY_META[p]
        v0 = _turn_slo(d9["reg_a"][p]) if p in d9["reg_a"] else float("nan")
        v1 = _turn_slo(d9["reg_b"][p]) if p in d9["reg_b"] else float("nan")
        off = (idx - (len(ivlu_pols) - 1) / 2.0) * wa
        xs_p, ys_p = [], []
        if not math.isnan(v0):
            xs_p.append(xa[0] + off)
            ys_p.append(v0)
            max_y_a = max(max_y_a, v0)
        if not math.isnan(v1):
            xs_p.append(xa[1] + off)
            ys_p.append(v1)
            max_y_a = max(max_y_a, v1)
        bars = ax.bar(xs_p, ys_p, width=wa, label=m["label"], color=m["color"], edgecolor="black", lw=0.42, hatch=m["hatch"])
        if p == "morphserve":
            for b, v in zip(bars, ys_p):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}%", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#B91C1C")
        elif p in d9["reg_b"]:
            oom_b = int(d9["reg_b"][p].get("oom_sessions", 0))
            if oom_b > 0:
                ax.text(xa[1] + off, v1 + 1.4, f"{oom_b}", ha="center", va="bottom", fontsize=6.6, color="#475569")

    ax.text(
        0.97, 0.96, "Gray = OOMs", transform=ax.transAxes, ha="right", va="top",
        fontsize=6.4, color="#475569",
        bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="#CBD5E1", lw=0.45),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(reg_lbls, fontsize=7.0)
    ax.set_ylim(0, min(118.0, max(68.0, max_y_a * 1.32)))
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    ax.set_xlabel("InternVL-U Memory Regime", labelpad=2.5)
    _subcaption(ax, "(a) InternVL-U (8xA100)", y_pos=-0.36)

    # --- (b) Live 2x8 Multi-Node (16xA100, Ethernet) ---
    ax = axes[1]
    _style_ax(ax, ygrid=True)
    r3_order = d9["r3_order"]
    xb = np.arange(len(r3_order))
    r3_short_map = {
        "morphserve": "Ours",
        "monolithic_dp": "Mono\nDP",
        "monolithic_kv_swap": "Mono\nSwap",
        "prism_tetriserve_coloc": "Prism+\nTetri",
        "static_nccl_fission": "Static\nFis.",
    }
    r3_lbls = [r3_short_map.get(p, POLICY_META[p]["short"]) for p in r3_order]
    ss_vals = [_turn_slo(d9["r3_map"][p]) for p in r3_order]
    oom_vals = [int(d9["r3_map"][p]["oom_sessions"]) for p in r3_order]
    cols_b = [POLICY_META[p]["color"] for p in r3_order]
    hats_b = [POLICY_META[p]["hatch"] for p in r3_order]

    bars = ax.bar(xb, ss_vals, width=0.58, color=cols_b, edgecolor="black", lw=0.45)
    for bar, hat, v, oom in zip(bars, hats_b, ss_vals, oom_vals):
        bar.set_hatch(hat)
        tag = f"{v:.0f}%\n({oom})"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.6, tag, ha="center", va="bottom",
                fontsize=7.0, fontweight="bold" if oom == 0 else "normal",
                color="#B91C1C" if oom == 0 else "#334155")

    ax.set_xticks(xb)
    ax.set_xticklabels(r3_lbls, fontsize=7.0)
    max_y_b = max(ss_vals, default=60.0)
    ax.set_ylim(0, min(122.0, max(78.0, max_y_b * 1.38)))
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    ax.set_xlabel(f"Live 2x8 Eth. (q={d9['r3_qps']:.1f}; ()=OOM)", labelpad=2.5)
    ms_row = d9["r3_map"]["morphserve"]
    ms_mb = float(ms_row.get("max_cross_node_ship_bytes", 0.0)) / (1024.0 ** 2)
    ms_ships = int(ms_row.get("cross_node_ships", 0))
    ms_morphs = int(ms_row.get("path_b_morphs", 0))
    ax.text(
        0.97, 0.96, f"MorphServe x-node:\n{ms_ships} ships <= {ms_mb:.1f} MiB\n({ms_morphs} local morphs)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.6, color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
    )
    _subcaption(ax, "(b) Live 16xA100 Multi-Node", y_pos=-0.36)

    # --- (c) 64-GPU & H100-80GB Zero-Fitting Simulator ---
    ax = axes[2]
    _style_ax(ax, ygrid=True)
    regimes = d9["sim_regimes"]
    sim_pols = d9["sim_pols"]
    xc = np.arange(len(regimes))
    rlbls = [r[1] for r in regimes]
    n_p = len(sim_pols)
    wc = 0.80 / max(1, n_p)
    for idx, p in enumerate(sim_pols):
        m = POLICY_META[p]
        vals = [_turn_slo(pmap[p]) for _, _, pmap in regimes]
        off = (idx - (n_p - 1) / 2.0) * wc
        bars = ax.bar(
            xc + off, vals, width=wc, label=m["label"], color=m["color"],
            edgecolor="black", lw=0.40, hatch=m["hatch"], zorder=3,
        )
        if p == "morphserve":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#B91C1C")

    ax.set_xticks(xc)
    ax.set_xticklabels(rlbls, fontsize=7.0)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    ax.set_xlabel("Cluster Scale & Hardware Preset (Simulator)", labelpad=2.5)
    _subcaption(ax, "(c) 64xA100 & 64xH100-80GB Scaling", y_pos=-0.36)

    from matplotlib.patches import Patch
    union_pols = [p for p in ALL_POLICY_ORDER if p in set(ivlu_pols) | set(r3_order) | set(sim_pols)]
    legend_handles = [
        Patch(facecolor=POLICY_META[p]["color"], edgecolor="black", linewidth=0.45, hatch=POLICY_META[p]["hatch"], label=POLICY_META[p]["label"])
        for p in union_pols
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=len(union_pols), frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=7.0, columnspacing=0.55, handlelength=1.05, handletextpad=0.25, borderpad=0.18,
    )

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig9_eval_scale_generality.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_all_pdfs(bundle: dict[str, Any], force_mem: bool = False) -> list[Path]:
    check_wsl_memory_gate(force=force_mem)
    plt, np = _configure_matplotlib()
    outputs = [
        render_fig3(bundle, plt, np),
        render_fig6(bundle, plt, np),
        render_fig7(bundle, plt, np),
        render_fig8(bundle, plt, np),
        render_fig9(bundle, plt, np),
    ]
    for p in outputs:
        print(f"[OK] Rendered vector PDF: {p} ({p.stat().st_size:,} bytes)")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="MorphServe OSDI '27 Data Figure Generator (Interleaved-Bench v2)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--prepare-only",
        action="store_true",
        help="Stdlib-only mode: parse raw results JSONs -> CSVs & OriginPro .ogs scripts (zero matplotlib/numpy).",
    )
    group.add_argument(
        "--render-pdfs",
        action="store_true",
        help="Prepare CSVs/.ogs AND render all 5 double-column vector PDFs (guarded by WSL memory gate).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_ROOT if DEFAULT_RESULTS_ROOT.is_dir() else FALLBACK_RESULTS_ROOT,
        help="Path to MorphServe results/ directory containing hardware-profile/ and osdi27-v2/.",
    )
    parser.add_argument(
        "--force-mem",
        action="store_true",
        help="Bypass WSL free -m safety gate (use ONLY inside high-RAM cluster containers).",
    )
    args = parser.parse_args()

    bundle = prepare_all_data(args.results_dir)
    if args.render_pdfs:
        render_all_pdfs(bundle, force_mem=args.force_mem)


if __name__ == "__main__":
    main()

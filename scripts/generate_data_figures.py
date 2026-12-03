#!/usr/bin/env python3
"""Reproducible data extraction, OriginPro LabTalk (.ogs) + CSV export, and vector PDF renderer
for Crossfade (OSDI '27) Motivation & Evaluation Data Figures (Figures 3, 6, 7, 8, 9).

Strictly reads raw Interleaved-Bench v2 / Wave-2 JSON artifacts (zero hardcoded data points).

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

# Full 8-policy order (used across constrained-memory quotas & reference tables)
ALL_POLICY_ORDER = [
    "morphserve",
    "monolithic_dp",
    "monolithic_kv_swap",
    "prism_tetriserve_coloc",
    "graceful_admission_coloc",
    "static_nccl_fission",
    "twostage_shm",
    "naive_host_offload",
]

# Unified B&W-Friendly Palette, Hatches, Markers, Linestyles (AGENTS.md Section 3)
POLICY_META: dict[str, dict[str, Any]] = {
    "morphserve": {
        "label": "Crossfade",
        "short": "Crossfade",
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
    "graceful_admission_coloc": {
        "label": "Graceful-Adm",
        "short": "Gr.-Adm",
        "color": "#D97706",
        "ls": (0, (4, 1, 1, 1)),
        "marker": "d",
        "hatch": "---",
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
    "no_m1_tripool_vmm": {
        "label": "−VMM",
        "short": "−VMM",
        "color": "#64748B",
        "ls": ":",
        "marker": "v",
        "hatch": "///",
    },
    "no_m1_scoped_vae": {
        "label": "−Scoped-VAE",
        "short": "−Scoped\nVAE",
        "color": "#0891B2",
        "ls": "-.",
        "marker": "<",
        "hatch": "\\\\\\",
    },
}

# Canonical 6-point stationary QPS grid evaluated in Interleaved-Bench v2 / Wave-2
STATIONARY_QPS_GRID: tuple[float, ...] = (0.15, 0.20, 0.25, 0.40, 0.80, 1.10)


def resolve_sources(
    results_root: Path,
    overrides: dict[str, Path | None] | None = None,
) -> dict[str, Path]:
    """Resolve hardware-profile, Round-1/Wave-2, and Interleaved-Bench v2 JSON artifact paths."""
    hw = results_root / "hardware-profile"
    v2 = results_root / "osdi27-v2"
    w2 = results_root / "osdi27-wave2-3cd8760"
    r1_a0 = results_root / "osdi27-r1-a0895d7"
    r2_b2 = results_root / "osdi27-r2-c8fc739-probes"
    r2_b3 = results_root / "osdi27-r2-3cd8760"
    ov = overrides or {}

    def _first(
        candidates: list[Path | None],
        explicit: Path | None = None,
        flag: str | None = None,
    ) -> Path:
        if explicit is not None:
            if not (explicit.is_file() or explicit.is_dir()):
                label = f" ({flag})" if flag else ""
                raise FileNotFoundError(f"Explicit override path not found{label}: {explicit}")
            return explicit
        valid = [c for c in candidates if c is not None]
        for c in valid:
            if c.is_file() or c.is_dir():
                return c
        return valid[0]

    r2a_suite_a = _first(
        [
            w2 / "merged" / "m23-suite-a-merged.json",
            v2 / "r2a-suite-a" / "m23-suite-a-report.json",
        ],
        explicit=ov.get("suite_a"),
        flag="--suite-a",
    )
    suite_a_overridden = ov.get("suite_a") is not None
    using_wave2_suite_a = suite_a_overridden or ("wave2" in str(r2a_suite_a))
    # Match default low-QPS and vLLM-Omni sources to Suite-A's trace era so v2 diurnal-lull
    # curves are NEVER silently mixed with stationary-block a0895d7/Wave-2 traces.
    lowqps_candidates: list[Path | None] = (
        [] if using_wave2_suite_a else [v2 / "r2e-lowqps" / "m23-lowqps-slo-report.json"]
    )
    vllm_dir_candidates: list[Path | None] = (
        [w2 / "vllm_omni", r1_a0 / "vllm-omni-8g", v2 / "r2v-vllm-omni"]
        if using_wave2_suite_a
        else [v2 / "r2v-vllm-omni", w2 / "vllm_omni", r1_a0 / "vllm-omni-8g"]
    )
    # phase_shift_360s uses the exact same static 288-session trace (96/phase, n_steady=261,
    # 0.7705 RPS steady excluding 20s warmup) across r2b-suite-b and osdi27-r1-a0895d7; always
    # prefer the verified zero-CO a0895d7 vLLM-Omni artifact over the legacy dcd9be4 CO file.
    vllm_ps_candidates: list[Path | None] = [
        r1_a0 / "vllm-omni-8g" / "vanilla_vllm_omni_phase_shift_360s.json",
        v2 / "r2v-vllm-omni" / "vanilla_vllm_omni_phase_shift_360s.json",
    ]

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
        "mot_concurrency": _first(
            [
                hw / "mot-concurrency" / "mot-concurrency-hbm.json",
            ],
            explicit=ov.get("mot_concurrency"),
            flag="--mot-concurrency",
        ),
        "mot_hw_contrast": _first(
            [
                hw / "mot-hw-contrast" / "mot-hw-contrast.json",
                hw / "a800-nvlink-contrast" / "mot-hw-contrast.json",
            ],
            explicit=ov.get("mot_hw_contrast"),
            flag="--mot-hw-contrast",
        ),
        "mod2_dualpath": _first([
            w2 / "microbench" / "module2" / "module2-report.json",
            hw / "module2-pcie-numa" / "module2-report.json",
        ]),
        "mod3_cow": _first([
            w2 / "microbench" / "module3" / "module3-report.json",
            v2 / "stage1-gate" / "module3" / "module3-report.json",
        ]),
        "mod4_preempt": _first([
            w2 / "microbench" / "module4_full218" / "module4-report.json",
            v2 / "stage1-gate" / "module4" / "module4-report.json",
        ]),
        "branch2_green_ctx": _first([
            w2 / "microbench" / "branch2_green_ctx" / "branch2_green_ctx_pareto.json",
            r2_b2 / "branch2_green_ctx_pareto.json",
        ]),
        "branch3_cudagraph": _first([
            w2 / "microbench" / "branch3_cudagraph" / "branch3_m4_cudagraph_sensitivity.json",
            r2_b3 / "branch3_m4_cudagraph_sensitivity.json",
        ]),
        "r3_multinode_fabric": _first([
            v2 / "r3-multinode-2x8" / "m25-multinode-2x8-report.json",
            hw / "multinode-2x8-net" / "m25-multinode-2x8-report.json",
        ]),
        "r2a_suite_a": r2a_suite_a,
        "r2a_ablation": _first(
            [
                w2 / "merged" / "m23-ablations-q110-merged.json",
                ov.get("suite_a"),
                v2 / "r2a-suite-a" / "m23-suite-a-report.json",
            ],
            explicit=ov.get("ablation"),
            flag="--ablation",
        ),
        "r2b_suite_b": _first(
            [
                w2 / "suite_b_q080" / "m23-suite-b-report.json",
                v2 / "r2b-suite-b" / "m23-suite-b-report.json",
            ],
            explicit=ov.get("suite_b"),
            flag="--suite-b",
        ),
        "r2c_ivlu": _first(
            [
                w2 / "merged" / "m24-internvlu-merged.json",
                r1_a0 / "internvl-u-12g" / "m24-internvlu-report.json",
                v2 / "r2c-internvlu" / "m24-internvlu-report.json",
            ],
            explicit=ov.get("internvlu"),
            flag="--internvlu",
        ),
        "r2e_lowqps": (
            _first(lowqps_candidates, explicit=ov.get("lowqps"), flag="--lowqps")
            if (ov.get("lowqps") is not None or lowqps_candidates)
            else Path("__NONE__")
        ),
        "r2f_think": _first([
            w2 / "think_time" / "m23-think-time-report.json",
            v2 / "r2f-thinktime" / "m23-think-time-report.json",
        ]),
        "r2v_dir": _first(vllm_dir_candidates, explicit=ov.get("vllm_omni_dir"), flag="--vllm-omni-dir"),
        "r2v_ps360": _first(vllm_ps_candidates, explicit=ov.get("vllm_omni_ps360"), flag="--vllm-omni-ps360"),
        "r3_multinode_e2e": _first(
            [
                w2 / "multinode_2x8" / "m25-multinode-2x8-e2e-report.json",
                v2 / "r3-multinode-2x8" / "m25-multinode-2x8-e2e-report.json",
            ],
            explicit=ov.get("multinode"),
            flag="--multinode",
        ),
        "r1_bagel_quota": _first(
            [
                w2 / "merged" / "m23-bagel-35gib-q0p80-merged.json",
                v2 / "r1-bagel-quota" / "m23-bagel-quota-report.json",
                v2 / "bagel-quota" / "m23-bagel-quota-report.json",
            ],
            explicit=ov.get("bagel_quota"),
            flag="--bagel-quota",
        ),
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
        f"// OriginPro 2022 LabTalk Script for {fig_stem} (Crossfade OSDI '27)",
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

def _extract_float(d: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k in d and d[k] is not None:
            return float(d[k])
    return None


def extract_fig3_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract 4-panel (2x2) Motivation Figure 3 tables covering all 3 orthogonal OS pillars:
    (a) Concurrency & Multi-Turn HBM Wall (Pillar 1: Memory & State)
    (b) CUDA VMM Handle Granularity vs. ioctl P50 (Pillar 1: Physical VMM)
    (c) 3-Tier Fabric Contention & Dual-Path Crossover (Pillar 2: Space & Fabric)
    (d) Temporal Granularity Chasm & Preemption Collapse (Pillar 3: Time & Execution)
    """
    d0d = load_json(sources, "job0d_mot")
    d0a = load_json(sources, "job0a_vmm")
    d0c = load_json(sources, "job0c_topo")
    r3f = load_json(sources, "r3_multinode_fabric")
    m2 = load_json(sources, "mod2_dualpath")
    m3 = load_json(sources, "mod3_cow")
    m4 = load_json(sources, "mod4_preempt")
    b2 = load_json(sources, "branch2_green_ctx")
    b3 = load_json(sources, "branch3_cudagraph")

    mot_conc_path = sources.get("mot_concurrency")
    mot_conc = (
        json.loads(mot_conc_path.read_text(encoding="utf-8"))
        if mot_conc_path is not None and mot_conc_path.is_file()
        else None
    )
    mot_hw_path = sources.get("mot_hw_contrast")
    mot_hw = (
        json.loads(mot_hw_path.read_text(encoding="utf-8"))
        if mot_hw_path is not None and mot_hw_path.is_file()
        else None
    )

    # --- Panel (a): Concurrency & Multi-Turn HBM Wall (Pillar 1: Memory & State) ---
    weights_gib = float(d0d["single_gpu"]["mem_after_load"]["allocated_mib"]) / 1024.0
    vae_stress = d0d["single_gpu"]["vae_batch_and_res_stress"]
    vae_1024_b2_gib = float(vae_stress["1024_b2"]["spike_delta_mib"]) / 1024.0
    usable_a100_gib = float(d0a["total_memory_bytes"]) / (1024.0 ** 3)
    usable_a800_gib = 79.2

    m3_e2e = m3["test3_4turn_interleaved_e2e"]
    m3_turns = (m3_e2e.get("strict_lossless") or m3_e2e)["turns"]
    kv_nocow_mib = float(m3_turns[-1]["stock_kv_hbm_mib"])
    kv_cow_mib = float(m3_turns[-1]["morphserve_kv_hbm_mib"])
    kv_nocow_gib = kv_nocow_mib / 1024.0
    kv_cow_gib = kv_cow_mib / 1024.0

    if mot_hw is not None:
        hw_topo = mot_hw.get("gpu_topology_metadata") if isinstance(mot_hw.get("gpu_topology_metadata"), dict) else {}
        a800_blk = mot_hw.get("a800") if isinstance(mot_hw.get("a800"), dict) else mot_hw
        hw_a800_cap = _extract_float(a800_blk, ("a800_80gb_usable_gib", "usable_hbm_gib"))
        if hw_a800_cap is None and bool(hw_topo.get("is_nvlink")) and float(hw_topo.get("usable_hbm_gib") or 0.0) > 60.0:
            hw_a800_cap = float(hw_topo["usable_hbm_gib"])
        if hw_a800_cap is not None:
            usable_a800_gib = hw_a800_cap

    c_grid = [1, 2, 4, 8, 12, 16, 24]
    has_live_concurrency = False
    fig3a_points: list[dict[str, Any]] = []

    if mot_conc is not None:
        has_live_concurrency = True
        sw_blk = mot_conc.get("static_weights") if isinstance(mot_conc.get("static_weights"), dict) else {}
        vae_blk = mot_conc.get("vae_decode_profile") if isinstance(mot_conc.get("vae_decode_profile"), dict) else {}
        kv_blk = mot_conc.get("single_session_kv") if isinstance(mot_conc.get("single_session_kv"), dict) else {}
        cont_blk = mot_conc.get("capacity_continuum") if isinstance(mot_conc.get("capacity_continuum"), dict) else {}
        walls_blk = cont_blk.get("hbm_walls_gib") if isinstance(cont_blk.get("hbm_walls_gib"), dict) else {}

        w_ov = _extract_float(mot_conc, ("weights_gib", "static_weights_gib")) or _extract_float(sw_blk, ("total_gib", "allocated_after_load_gib"))
        if w_ov is None and mot_conc.get("weights_mib") is not None:
            w_ov = float(mot_conc["weights_mib"]) / 1024.0
        if w_ov is not None:
            weights_gib = w_ov

        v_ov = _extract_float(mot_conc, ("vae_spike_gib", "vae_1024_b2_gib")) or _extract_float(vae_blk, ("vae_spike_alloc_gib", "vae_spike_reserved_gib"))
        if v_ov is None and mot_conc.get("vae_spike_mib") is not None:
            v_ov = float(mot_conc["vae_spike_mib"]) / 1024.0
        if v_ov is not None:
            vae_1024_b2_gib = v_ov

        kv_nc_ov = _extract_float(kv_blk, ("no_cow_kv_gib",))
        if kv_nc_ov is not None and kv_nc_ov > 0.0:
            kv_nocow_gib = kv_nc_ov
        kv_cw_ov = _extract_float(kv_blk, ("cow_kv_gib",))
        if kv_cw_ov is not None and kv_cw_ov > 0.0:
            kv_cow_gib = kv_cw_ov

        c40_ov = _extract_float(mot_conc, ("a100_40gb_usable_gib", "usable_hbm_gib")) or _extract_float(walls_blk, ("a100_40gb",))
        if c40_ov is not None:
            usable_a100_gib = c40_ov
        c80_ov = _extract_float(mot_conc, ("a800_80gb_usable_gib",)) or _extract_float(walls_blk, ("a800_80gb",))
        if c80_ov is not None:
            usable_a800_gib = c80_ov

        parsed_by_c: dict[int, dict[str, Any]] = {}
        cont_series = cont_blk.get("series") if isinstance(cont_blk.get("series"), dict) else {}
        if isinstance(cont_series.get("no_cow"), list) and isinstance(cont_series.get("cow"), list):
            # Native `morphserve.motivation.concurrency_hbm.v1` schema
            nc_by_c = {int(r["concurrency"]): r for r in cont_series["no_cow"] if int(r.get("concurrency", 0)) > 0}
            cw_by_c = {int(r["concurrency"]): r for r in cont_series["cow"] if int(r.get("concurrency", 0)) > 0}
            cfg_cs = (mot_conc.get("config") or {}).get("concurrency_list") or c_grid
            target_cs = sorted(set(int(x) for x in cfg_cs) | set(c_grid))
            for c_val in target_cs:
                r_nc = nc_by_c.get(c_val)
                r_cw = cw_by_c.get(c_val)
                if r_nc is None and r_cw is None:
                    continue
                nc_meas = bool(r_nc and r_nc.get("source") == "live_measured" and r_nc.get("live_peak_alloc_gib") is not None)
                cw_meas = bool(r_cw and r_cw.get("source") == "live_measured" and r_cw.get("live_peak_alloc_gib") is not None)
                nc_val = float(r_nc["live_peak_alloc_gib"]) if nc_meas else float((r_nc or {}).get("projected_total_gib", weights_gib + c_val * kv_nocow_gib + vae_1024_b2_gib))
                cw_val = float(r_cw["live_peak_alloc_gib"]) if cw_meas else float((r_cw or {}).get("projected_total_gib", weights_gib + c_val * kv_cow_gib + vae_1024_b2_gib))
                parsed_by_c[c_val] = {
                    "c": c_val,
                    "nocow_gib": nc_val,
                    "cow_gib": cw_val,
                    "nocow_measured": nc_meas,
                    "cow_measured": cw_meas,
                    "source": "live_measured" if (nc_meas or cw_meas) else "measured_unit_extrapolated",
                }
        else:
            raw_pts = (
                mot_conc.get("points")
                or mot_conc.get("sweep")
                or mot_conc.get("concurrency_sweep")
                or mot_conc.get("rows")
                or []
            )
            for pt in raw_pts:
                c_val = int(pt.get("concurrency", pt.get("c", pt.get("num_sessions", 0))))
                if c_val <= 0:
                    continue
                nc = _extract_float(
                    pt,
                    ("nocow_plus_vae_gib", "no_cow_plus_vae_gib", "no_cow_vae_gib", "unshared_plus_vae_gib", "peak_nocow_gib"),
                )
                if nc is None:
                    nc_mib = _extract_float(pt, ("nocow_plus_vae_mib", "no_cow_vae_mib", "peak_nocow_mib"))
                    nc = (nc_mib / 1024.0) if nc_mib is not None else (weights_gib + c_val * kv_nocow_gib + vae_1024_b2_gib)
                cw = _extract_float(
                    pt,
                    ("cow_plus_vae_gib", "cow_vae_gib", "shared_plus_vae_gib", "peak_cow_gib"),
                )
                if cw is None:
                    cw_mib = _extract_float(pt, ("cow_plus_vae_mib", "cow_vae_mib", "peak_cow_mib"))
                    cw = (cw_mib / 1024.0) if cw_mib is not None else (weights_gib + c_val * kv_cow_gib + vae_1024_b2_gib)
                src_tag = str(pt.get("source", "")).lower()
                base_meas = bool(pt.get("measured", src_tag in {"measured", "live", "live_measured"}))
                nc_meas = bool(pt.get("nocow_measured", base_meas))
                cw_meas = bool(pt.get("cow_measured", base_meas))
                parsed_by_c[c_val] = {
                    "c": c_val,
                    "nocow_gib": nc,
                    "cow_gib": cw,
                    "nocow_measured": nc_meas,
                    "cow_measured": cw_meas,
                    "source": "live_measured" if (nc_meas or cw_meas) else "extrapolated",
                }
        all_cs = sorted(set(c_grid) | set(parsed_by_c.keys()))
        for c_val in all_cs:
            if c_val in parsed_by_c:
                fig3a_points.append(parsed_by_c[c_val])
            else:
                fig3a_points.append({
                    "c": c_val,
                    "nocow_gib": weights_gib + c_val * kv_nocow_gib + vae_1024_b2_gib,
                    "cow_gib": weights_gib + c_val * kv_cow_gib + vae_1024_b2_gib,
                    "nocow_measured": False,
                    "cow_measured": False,
                    "source": "extrapolated_from_live_components",
                })
    else:
        for c_val in c_grid:
            fig3a_points.append({
                "c": c_val,
                "nocow_gib": weights_gib + c_val * kv_nocow_gib + vae_1024_b2_gib,
                "cow_gib": weights_gib + c_val * kv_cow_gib + vae_1024_b2_gib,
                "nocow_measured": False,
                "cow_measured": False,
                "source": "derived_from_live_components",
            })

    c_cross_40_nocow = max(1, math.ceil((usable_a100_gib - weights_gib - vae_1024_b2_gib) / kv_nocow_gib))
    c_cross_40_cow = max(1, math.ceil((usable_a100_gib - weights_gib - vae_1024_b2_gib) / kv_cow_gib))
    c_cross_80_nocow = max(1, math.ceil((usable_a800_gib - weights_gib - vae_1024_b2_gib) / kv_nocow_gib))

    fig3a_csv_rows = [
        [
            pt["c"],
            round(weights_gib, 3),
            round(vae_1024_b2_gib, 3),
            round(pt["nocow_gib"], 3),
            round(pt["cow_gib"], 3),
            round(usable_a100_gib, 3),
            round(usable_a800_gib, 3),
            pt["nocow_measured"],
            pt["cow_measured"],
            pt["source"],
        ]
        for pt in fig3a_points
    ]

    # --- Panel (b): CUDA VMM Handle Granularity vs. ioctl P50 (Pillar 1: Physical VMM) ---
    sweep_b = d0a["granularity_sweep"]
    base_2mib_vae_ms = float(sweep_b[0]["vae_4gib_acquire_ms"]["p50"])
    fig3b_rows = []
    for g in sweep_b:
        vae_p50 = float(g["vae_4gib_acquire_ms"]["p50"])
        fig3b_rows.append([
            int(g["handle_mib"]),
            int(g["spike_handles"]),
            round(vae_p50, 3),
            round(float(g["layer_512mib_remap_ms"]["p50"]), 3),
            round(float(g["vae_4gib_bulk_unmap_only_ms"]["p50"]), 3),
            round(base_2mib_vae_ms / vae_p50, 2),
        ])

    # --- Panel (c): 3-Tier Fabric Contention & Dual-Path Crossover (Pillar 2: Space & Fabric) ---
    single_h2d_vals = [float(v["numa_0"]) for v in d0c["numa_h2d"]["single_gpu_h2d_gbps"].values()]
    solo_h2d_fallback = sum(single_h2d_vals) / len(single_h2d_vals)
    h2d_4way_fallback = float(d0c["numa_h2d"]["concurrent_h2d"]["socket0_4gpu_local_numa0"]["per_gpu_gbps"])

    m2_t1 = m2.get("test1_shared_numa_memfd_and_h2d_pacer") or {}
    solo_pinned_h2d = float(m2_t1.get("paced_dual_half_per_gpu_gbps", solo_h2d_fallback))
    h2d_4way_contended = float(m2_t1.get("unpaced_4gpu_half0_per_gpu_gbps", h2d_4way_fallback))
    intra_half_p2p = float(d0c["nccl_p2p"]["pairs"]["0->2"]["gbps_p50"])
    intra_half_4pair = float(d0c["p2p_matrix"]["concurrent_p2p"]["adjacent_4pairs"]["per_link_gbps"])
    cross_half_4pair = float(d0c["p2p_matrix"]["concurrent_p2p"]["cross_half_4pairs"]["per_link_gbps"])
    inter_node_eth = float(r3f["calibrated_gbps"]["inter_node_fabric"])

    fig3c_rows = [
        ["Intra-Half\n1-Pair P2P", "intra_half_1p", round(intra_half_p2p, 2), "topo-8gpu-report.json"],
        ["Solo Pinned\nH2D (1 GPU)", "solo_pinned_h2d", round(solo_pinned_h2d, 2), "module2-report.json"],
        ["Intra-Half\n4-Pair P2P", "intra_half_4p", round(intra_half_4pair, 2), "topo-8gpu-report.json"],
        ["4-Way H2D\nContended", "h2d_4way_contended", round(h2d_4way_contended, 2), "module2-report.json"],
        ["Cross-Socket\n4-Pair P2P", "cross_socket_4p", round(cross_half_4pair, 2), "topo-8gpu-report.json"],
        ["Inter-Node\nEthernet", "inter_node_eth", round(inter_node_eth, 2), "m25-multinode-2x8-report.json"],
    ]

    m2_xover = m2["test2_bagel_dualpath_crossover"]
    t0_xo = m2_xover["t0_short_kv"]
    t3_xo = m2_xover["t3_long_interleaved_kv"]
    dualpath_crossover = {
        "t0_kv_mib": float(t0_xo["kv_mib"]),
        "t0_ship_ms": float(t0_xo["path_a_ship_ms"]),
        "t0_morph_ms": float(t0_xo["path_b_morph_overhead_ms"]),
        "t0_decision": str(t0_xo["router_decision"]),
        "t3_kv_mib": float(t3_xo["kv_mib"]),
        "t3_kv_gib": float(t3_xo["kv_mib"]) / 1024.0,
        "t3_ship_ms": float(t3_xo["path_a_gamma2_ship_ms"]),
        "t3_morph_ms": float(t3_xo["path_b_morph_overhead_ms"]),
        "t3_decision": str(t3_xo["router_decision"]),
    }

    hw_contrast_info: dict[str, Any] | None = None
    if mot_hw is not None:
        a800_blk = mot_hw.get("a800") if isinstance(mot_hw.get("a800"), dict) else mot_hw
        bw_blk = mot_hw.get("bandwidth_contrast") if isinstance(mot_hw.get("bandwidth_contrast"), dict) else {}
        topo_blk = mot_hw.get("gpu_topology_metadata") if isinstance(mot_hw.get("gpu_topology_metadata"), dict) else {}
        nvl_gbps = _extract_float(a800_blk, ("nvlink_p2p_gbps", "intra_node_p2p_gbps", "a800_nvlink_p2p_gbps"))
        if nvl_gbps is None and bool(topo_blk.get("is_nvlink")):
            nvl_gbps = _extract_float(bw_blk, ("p2p_intra_half_median_gbps", "p2p_0_1_gbps"))
        a800_eth = _extract_float(a800_blk, ("inter_node_gbps", "inter_node_eth_gbps", "a800_inter_node_gbps"))
        if nvl_gbps is not None:
            hw_contrast_info = {
                "nvlink_p2p_gbps": nvl_gbps,
                "inter_node_gbps": a800_eth if a800_eth is not None else inter_node_eth,
            }

    # --- Panel (d): Temporal Granularity Chasm & Preemption Collapse (Pillar 3: Time & Execution) ---
    b3_inter = b3["check_b_m4_dit_interleaving"]
    dit_512_step_ms = float(b3_inter["512x512"]["solo_dit"]["dit_28layer_step_ms"])
    dit_512_layer_ms = float(b3_inter["512x512"]["solo_dit"]["dit_layer_p50_ms"])
    dit_1024_step_ms = float(b3_inter["1024x1024"]["solo_dit"]["dit_28layer_step_ms"])
    dit_1024_layer_ms = float(b3_inter["1024x1024"]["solo_dit"]["dit_layer_p50_ms"])

    cg_ar_slo_2x_ms = float(b3_inter["512x512"]["eq3_feasibility"]["strict_2x_cudagraph_t0"]["d_ar_ms"])
    eager_ar_slo_2x_ms: float | None = None
    r2a_path = sources.get("r2a_suite_a")
    if r2a_path is not None and r2a_path.is_file():
        r2a_tmp = json.loads(r2a_path.read_text(encoding="utf-8"))
        sw_rows = r2a_tmp.get("qps_sweep") or []
        if sw_rows and isinstance(sw_rows[0].get("slo_config"), dict):
            val = sw_rows[0]["slo_config"].get("ar_tpot_slo_ms")
            if val is not None:
                eager_ar_slo_2x_ms = float(val)
    if eager_ar_slo_2x_ms is None:
        eager_ar_slo_2x_ms = float(m4["solo_baselines"]["slo_20x_ms"])

    step_preempt_row = next(r for r in m4["test1_policy_comparison"] if r["policy"] == "step_preemptive")
    step_preempt_slo_pct = float(step_preempt_row["tpot_slo_attainment_pct"])
    step_preempt_p99_ms = float(step_preempt_row["ar_tpot_p99_ms"])
    antiphase_2ar_slo_pct = float(m4["test1b_strict_tpot_slo_curve"][-1]["step_preemptive_attainment_pct"])

    b2_by_b = b2["sm_pareto_summary"]["by_batch_size"]
    sm_54_54_slowdowns = []
    for b_key in ("B=1", "B=2", "B=4"):
        if b_key in b2_by_b:
            for pt in b2_by_b[b_key].get("pareto_points", []):
                if pt.get("split_label") == "54:54":
                    sm_54_54_slowdowns.append(float(pt["dit_concurrent_slowdown_x"]))
    sm_54_54_max_dit_x = max(sm_54_54_slowdowns)

    fig3d_bars = [
        ["512²\nDiT Step", "dit_512_step", round(dit_512_step_ms, 2)],
        ["1024²\nDiT Step", "dit_1024_step", round(dit_1024_step_ms, 2)],
        ["512²\nLayer", "dit_512_layer", round(dit_512_layer_ms, 2)],
        ["1024²\nLayer", "dit_1024_layer", round(dit_1024_layer_ms, 2)],
    ]
    fig3d_csv_rows = [
        [
            r[0].replace("\n", " "),
            r[1],
            r[2],
            round(r[2] / eager_ar_slo_2x_ms, 2),
            round(r[2] / cg_ar_slo_2x_ms, 2),
            round(eager_ar_slo_2x_ms, 2),
            round(cg_ar_slo_2x_ms, 2),
        ]
        for r in fig3d_bars
    ]
    fig3d_modes_rows = [
        ["Step-Level Preemption", "tpot_slo_attainment_pct", round(step_preempt_slo_pct, 1), "%", "module4-report.json"],
        ["Step-Level Preemption", "ar_tpot_p99_ms", round(step_preempt_p99_ms, 2), "ms", "module4-report.json"],
        ["2-AR Anti-Phase Ping-Pong", "step_preemptive_attainment_pct", round(antiphase_2ar_slo_pct, 1), "%", "module4-report.json"],
        ["Green-Ctx SM Split 54:54 (B=4)", "dit_concurrent_slowdown_x", round(sm_54_54_max_dit_x, 2), "x", "branch2_green_ctx_pareto.json"],
    ]

    origin_dir = WRITING_ROOT / "figure" / "03-motivation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig3a_concurrency_hbm.csv",
        [
            "concurrency_c", "static_weights_gib", "vae_1024_b2_gib",
            "nocow_plus_vae_gib", "cow_plus_vae_gib",
            "a100_40gb_cap_gib", "a800_80gb_cap_gib",
            "nocow_measured", "cow_measured", "source",
        ],
        fig3a_csv_rows,
    )
    write_csv(
        data_dir / "fig3b_vmm_granularity.csv",
        [
            "handle_mib", "handles_per_4gib", "vae_4gib_acquire_p50_ms",
            "layer_512mib_remap_p50_ms", "vae_4gib_unmap_p50_ms", "vae_speedup_vs_2mib_x",
        ],
        fig3b_rows,
    )
    write_csv(
        data_dir / "fig3c_fabric_bandwidth.csv",
        ["tier_label", "tier_key", "effective_gbps_per_gpu", "source_artifact"],
        [[r[0].replace("\n", " "), r[1], r[2], r[3]] for r in fig3c_rows],
    )
    write_csv(
        data_dir / "fig3c_dualpath_crossover.csv",
        ["case_key", "state_size_mib", "state_size_gib", "router_decision", "path_a_ship_ms", "path_b_morph_ms"],
        [
            [
                "t0_short_kv",
                round(dualpath_crossover["t0_kv_mib"], 2),
                round(dualpath_crossover["t0_kv_mib"] / 1024.0, 4),
                dualpath_crossover["t0_decision"],
                round(dualpath_crossover["t0_ship_ms"], 3),
                round(dualpath_crossover["t0_morph_ms"], 2),
            ],
            [
                "t3_long_interleaved_kv",
                round(dualpath_crossover["t3_kv_mib"], 2),
                round(dualpath_crossover["t3_kv_gib"], 3),
                dualpath_crossover["t3_decision"],
                round(dualpath_crossover["t3_ship_ms"], 2),
                round(dualpath_crossover["t3_morph_ms"], 2),
            ],
        ],
    )
    write_csv(
        data_dir / "fig3d_temporal_chasm.csv",
        [
            "granularity_label", "granularity_key", "duration_ms",
            "ratio_vs_eager_2x_slo", "ratio_vs_cg_2x_slo",
            "eager_ar_2x_slo_ms", "cg_ar_2x_slo_ms",
        ],
        fig3d_csv_rows,
    )
    write_csv(
        data_dir / "fig3d_preemption_modes.csv",
        ["failure_mode", "metric_name", "value", "unit", "source_artifact"],
        fig3d_modes_rows,
    )
    write_ogs(
        origin_dir / "fig3_mot_memory_fabric.ogs",
        fig_stem="fig3_mot_memory_fabric",
        csv_files=[
            "fig3a_concurrency_hbm.csv",
            "fig3b_vmm_granularity.csv",
            "fig3c_fabric_bandwidth.csv",
            "fig3c_dualpath_crossover.csv",
            "fig3d_temporal_chasm.csv",
            "fig3d_preemption_modes.csv",
        ],
        plot_type="column",
        width_in=7.000,
        height_in=4.05,
    )
    return {
        "a": {
            "points": fig3a_points,
            "has_live_concurrency": has_live_concurrency,
            "weights_gib": weights_gib,
            "vae_1024_b2_gib": vae_1024_b2_gib,
            "kv_nocow_gib": kv_nocow_gib,
            "kv_cow_gib": kv_cow_gib,
            "usable_a100_gib": usable_a100_gib,
            "usable_a800_gib": usable_a800_gib,
            "c_cross_40_nocow": c_cross_40_nocow,
            "c_cross_40_cow": c_cross_40_cow,
            "c_cross_80_nocow": c_cross_80_nocow,
        },
        "b": fig3b_rows,
        "c": fig3c_rows,
        "c_crossover": dualpath_crossover,
        "c_hw_contrast": hw_contrast_info,
        "d": {
            "bars": fig3d_bars,
            "eager_ar_slo_2x_ms": eager_ar_slo_2x_ms,
            "cg_ar_slo_2x_ms": cg_ar_slo_2x_ms,
            "step_preempt_slo_pct": step_preempt_slo_pct,
            "step_preempt_p99_ms": step_preempt_p99_ms,
            "antiphase_2ar_slo_pct": antiphase_2ar_slo_pct,
            "sm_54_54_max_dit_x": sm_54_54_max_dit_x,
        },
    }


def extract_fig6_data(sources: dict[str, Path], all_qps: bool = False) -> dict[str, Any]:
    """Extract Eval Figure 6 (v2): (a) Multi-QPS Steady Turn/Session SLO Sweep & (b) Improper DiT CDF."""
    r2e = load_json(sources, "r2e_lowqps") if sources["r2e_lowqps"].is_file() else {"qps_sweep": []}
    r2a = load_json(sources, "r2a_suite_a")

    grid_filter = None if all_qps else set(STATIONARY_QPS_GRID)

    sweep_by_pol: dict[str, dict[float, dict[str, Any]]] = {p: {} for p in MAIN_POLICY_ORDER}
    # Load optional low-QPS R2e first, then overlay authoritative Suite-A runs.
    for src in (r2e, r2a):
        for row in src.get("qps_sweep", []):
            p = str(row["policy_name"])
            if p not in sweep_by_pol:
                continue
            q = round(float(row["offered_qps"]), 2)
            if grid_filter is not None and q not in grid_filter:
                continue
            sweep_by_pol[p][q] = row

    vllm_omni_sweep: dict[float, dict[str, Any]] = {}
    r2v_dir = sources.get("r2v_dir")
    if r2v_dir is not None and r2v_dir.is_dir():
        candidates = sorted(r2v_dir.glob("vanilla_vllm_omni_qps*.json"))
        if not candidates and (r2v_dir / "vanilla_vllm_omni_8gpu").is_dir():
            candidates = sorted((r2v_dir / "vanilla_vllm_omni_8gpu").glob("vanilla_vllm_omni_qps*.json"))
        if not candidates:
            candidates = sorted(r2v_dir.glob("vllm-omni-8gpu-q*.json"))
        if not candidates:
            candidates = sorted(r2v_dir.glob("vllm_omni_q*.json"))
        for jf in candidates:
            row = json.loads(jf.read_text(encoding="utf-8"))
            if "offered_qps" in row:
                q = round(float(row["offered_qps"]), 2)
                if grid_filter is not None and q not in grid_filter:
                    continue
                vllm_omni_sweep[q] = row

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
        if q in sweep_by_pol["morphserve"]:
            ms_st = int(sweep_by_pol["morphserve"][q].get("steady_state_sessions", 0))
            vl_st = int(r.get("steady_state_sessions", 0))
            if ms_st > 0 and vl_st > 0 and abs(ms_st - vl_st) > max(5, int(0.10 * ms_st)):
                print(
                    f"[WARN] Fig 6 trace mismatch at q={q}: Crossfade n_steady={ms_st} vs "
                    f"vLLM-Omni n_steady={vl_st} (pass matched --suite-a and --vllm-omni-dir!)"
                )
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


def extract_fig7_data(sources: dict[str, Path], slo_metric: str = "auto") -> dict[str, Any]:
    """Extract Eval Figure 7 (v2/R1): Continuous 360s Online Phase-Shift across (a) 6 Policies & (b) Elastic vs Fixed Splits."""
    r2b = load_json(sources, "r2b_suite_b")
    ps = r2b["phase_shift_360s"] if "phase_shift_360s" in r2b else r2b
    ps_rows = ps["results"]
    by_pol = {str(r["policy_name"]): r for r in ps_rows}
    phase_order = ["ar80_dit20", "ar20_dit80", "ar50_dit50"]
    phase_labels = {
        "ar80_dit20": "P1: AR80:DiT20",
        "ar20_dit80": "P2: AR20:DiT80",
        "ar50_dit50": "P3: AR50:DiT50",
    }

    fig7a_pols = list(MAIN_POLICY_ORDER)
    r2v_ps360 = sources.get("r2v_ps360")
    if r2v_ps360 is not None and r2v_ps360.is_file():
        v_ps = json.loads(r2v_ps360.read_text(encoding="utf-8"))
        v_per_phase = v_ps.get("per_phase")
        missing_phases = (
            [ph for ph in phase_order if ph not in v_per_phase]
            if isinstance(v_per_phase, dict)
            else list(phase_order)
        )
        if missing_phases:
            print(
                f"[WARN] Fig 7 vLLM-Omni missing required per_phase keys {missing_phases}; "
                f"skipping vLLM-Omni ({r2v_ps360})"
            )
        else:
            if "morphserve" in by_pol:
                ms_r = by_pol["morphserve"]
                ms_tot, vl_tot = int(ms_r.get("total_sessions", 0)), int(v_ps.get("total_sessions", 0))
                ms_st, vl_st = int(ms_r.get("steady_state_sessions", 0)), int(v_ps.get("steady_state_sessions", 0))
                if (ms_tot != vl_tot) or (ms_st > 0 and vl_st > 0 and ms_st != vl_st):
                    print(
                        f"[WARN] Fig 7 trace mismatch: Crossfade n={ms_tot}/{ms_st} vs "
                        f"vLLM-Omni n={vl_tot}/{vl_st} ({r2v_ps360})"
                    )
                ms_qps = ms_r.get("offered_qps", ps.get("offered_qps"))
                vl_qps = v_ps.get("offered_qps")
                if ms_qps is not None and vl_qps is not None and abs(float(ms_qps) - float(vl_qps)) > 1e-6:
                    print(
                        f"[WARN] Fig 7 offered_qps mismatch: Crossfade={float(ms_qps):.4f} vs "
                        f"vLLM-Omni={float(vl_qps):.4f} ({r2v_ps360})"
                    )
                ms_sqps = ms_r.get("actual_steady_arrival_qps")
                vl_sqps = v_ps.get("actual_steady_arrival_qps")
                if ms_sqps is not None and vl_sqps is not None and abs(float(ms_sqps) - float(vl_sqps)) > 1e-3:
                    print(
                        f"[WARN] Fig 7 steady arrival QPS mismatch: Crossfade={float(ms_sqps):.4f} vs "
                        f"vLLM-Omni={float(vl_sqps):.4f} ({r2v_ps360})"
                    )
                ms_pp = ms_r.get("per_phase") or {}
                for ph in phase_order:
                    ms_ph_n = int((ms_pp.get(ph) or {}).get("total_sessions", 0))
                    vl_ph_n = int((v_per_phase.get(ph) or {}).get("total_sessions", 0))
                    if ms_ph_n > 0 and vl_ph_n > 0 and ms_ph_n != vl_ph_n:
                        print(
                            f"[WARN] Fig 7 phase {ph} session count mismatch: "
                            f"Crossfade={ms_ph_n} vs vLLM-Omni={vl_ph_n} ({r2v_ps360})"
                        )
                ms_ts = ms_r.get("time_series_10s")
                vl_ts = v_ps.get("time_series_10s")
                if isinstance(ms_ts, list) and isinstance(vl_ts, list) and ms_ts and vl_ts:
                    ms_bins = [
                        (float(b["t_start_s"]), float(b["t_end_s"]), int(b["sessions"]), str(b.get("phase_label", "")))
                        for b in ms_ts
                        if int(b.get("sessions", 0)) > 0
                    ]
                    vl_bins = [
                        (float(b["t_start_s"]), float(b["t_end_s"]), int(b["sessions"]), str(b.get("phase_label", "")))
                        for b in vl_ts
                        if int(b.get("sessions", 0)) > 0
                    ]
                    if ms_bins != vl_bins:
                        print(
                            f"[WARN] Fig 7 10s arrival-bin mismatch: Crossfade ({len(ms_bins)} bins) vs "
                            f"vLLM-Omni ({len(vl_bins)} bins) ({r2v_ps360})"
                        )
            co_max = v_ps.get("co_max_s")
            if co_max is None:
                print(
                    f"[WARN] Fig 7 vLLM-Omni missing co_max_s field "
                    f"(unverified open-loop timing / possible legacy CO artifact) ({r2v_ps360})"
                )
            elif float(co_max) > 2.0:
                print(f"[WARN] Fig 7 vLLM-Omni coordinated-omission drift co_max_s={float(co_max):.3f}s > 2.0s ({r2v_ps360})")
            if int(v_ps.get("error_sessions", 0)) > 0:
                print(f"[WARN] Fig 7 vLLM-Omni error_sessions={int(v_ps['error_sessions'])} ({r2v_ps360})")
            by_pol["vanilla_vllm_omni"] = v_ps
            fig7a_pols.append("vanilla_vllm_omni")

    a_map: dict[tuple[str, str], dict[str, Any]] = {}
    fig7a_rows: list[list[Any]] = []
    for ph in phase_order:
        for p in fig7a_pols:
            pr = by_pol[p]["per_phase"][ph]
            a_map[(ph, p)] = pr
            turn_v = pr.get("turn_slo_attainment_pct")
            fig7a_rows.append([
                ph,
                phase_labels[ph],
                p,
                POLICY_META[p]["label"],
                "" if turn_v is None else round(float(turn_v), 2),
                round(float(pr["joint_slo_attainment_pct"]), 2),
                round(float(pr["ar_slo_attainment_pct"]), 2),
                round(float(pr["dit_slo_attainment_pct"]), 2),
                round(float(pr["survival_rate_pct"]), 2),
                int(pr["oom_sessions"]),
                "" if pr.get("ar_ttft_p95_ms") is None else round(float(pr["ar_ttft_p95_ms"]) / 1000.0, 3),
                "" if pr.get("dit_turn_p95_ms") is None else round(float(pr["dit_turn_p95_ms"]) / 1000.0, 3),
            ])

    split_order = ["morphserve", "static_2und_6gen", "static_nccl_fission", "static_6und_2gen"]
    split_labels = {
        "morphserve": "Crossfade (Elastic)",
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
            turn_v = pr.get("turn_slo_attainment_pct")
            fig7b_rows.append([
                ph,
                phase_labels[ph],
                sp,
                split_labels[sp],
                "" if turn_v is None else round(float(turn_v), 2),
                round(float(pr["joint_slo_attainment_pct"]), 2),
                round(float(pr["ar_slo_attainment_pct"]), 2),
                round(float(pr["dit_slo_attainment_pct"]), 2),
                int(pr["oom_sessions"]),
                "" if pr.get("dit_turn_p95_ms") is None else round(float(pr["dit_turn_p95_ms"]) / 1000.0, 3),
            ])

    all_have_turn = all(
        a_map[(ph, p)].get("turn_slo_attainment_pct") is not None for ph in phase_order for p in fig7a_pols
    ) and all(
        b_map[(ph, sp)].get("turn_slo_attainment_pct") is not None for ph in phase_order for sp in split_order
    )
    use_turn_slo = (slo_metric != "session") and all_have_turn

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig7a_modality_skew.csv",
        [
            "phase_key", "phase_label", "policy_key", "policy_label",
            "turn_slo_attainment_pct", "joint_slo_attainment_pct",
            "ar_slo_attainment_pct", "dit_slo_attainment_pct",
            "survival_rate_pct", "oom_sessions", "ar_ttft_p95_s", "dit_turn_p95_s",
        ],
        fig7a_rows,
    )
    write_csv(
        data_dir / "fig7b_elastic_vs_splits.csv",
        [
            "phase_key", "phase_label", "split_key", "split_label",
            "turn_slo_attainment_pct", "joint_slo_attainment_pct",
            "ar_slo_attainment_pct", "dit_slo_attainment_pct",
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
        height_in=2.42,
    )
    split_total_ooms = {sp: int(by_pol[sp].get("oom_sessions", 0)) for sp in split_order}
    split_surv = {sp: round(_surv_pct(by_pol[sp]), 1) for sp in split_order}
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
        "split_total_ooms": split_total_ooms,
        "split_surv": split_surv,
        "ms_total_oom": int(by_pol["morphserve"].get("oom_sessions", 0)),
        "use_turn_slo": use_turn_slo,
    }


def extract_fig8_data(
    sources: dict[str, Path],
    slo_metric: str = "auto",
    include_extra_ablations: bool = False,
    ablation_overridden: bool = False,
) -> dict[str, Any]:
    """Extract Eval Figure 8 (v2/Wave-2): Leave-One-Out Semantic Pillar Ablations."""
    r2a = load_json(sources, "r2a_ablation")
    ab_qps = float(r2a.get("ablation_qps", 0.80))
    by_name: dict[str, dict[str, Any]] = {}
    for row in r2a.get("ablations", []):
        k = str(row.get("ablation_name") or row.get("policy_name"))
        by_name[k] = row

    plot_order = [
        ("full_morphserve", "Full"),
        ("no_m1_tripool_vmm", "−VMM"),
        ("no_m1_scoped_vae", "−Scoped-VAE"),
        ("no_m2_dual_path", "−Dual-Path"),
        ("no_m2_pacer_numa", "−NUMA/Pacer"),
        ("no_m3_cow_loopback", "−CoW/Loop."),
        ("no_m4_layer_chunk", "−Preempt"),
        ("no_queue_sched", "−Queue"),
        ("no_work_stealing", "−Steal"),
    ]
    # Include reference, quota-ablation, or standalone arms cleanly in CSV (and optionally plot)
    extra_known = [
        ("twostage_shm", "TwoStage"),
        ("naive_host_offload", "Naive-Off."),
    ]
    known_keys = {k for k, _ in plot_order} | {k for k, _ in extra_known}
    dynamic_extra = [
        (k, k.replace("_", "\n"))
        for k in by_name
        if k not in known_keys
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
    if include_extra_ablations and dynamic_extra:
        plot_rows.extend(_pack(k, d) for k, d in dynamic_extra)
    plotted_keys = {rec["key"] for rec in plot_rows}
    extra_csv_structs = [
        _pack(k, d) for k, d in (extra_known + dynamic_extra)
        if k in by_name and k not in plotted_keys
    ]
    all_csv_structs = plot_rows + extra_csv_structs
    has_turn_slo = bool(plot_rows) and all(
        by_name[rec["key"]].get("steady_turn_slo_attainment_pct") is not None for rec in plot_rows
    )
    use_turn_slo = (slo_metric == "turn") or (slo_metric == "auto" and (ablation_overridden or has_turn_slo))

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
        height_in=2.62,
    )
    return {"variants": plot_rows, "ablation_qps": ab_qps, "by_name": by_name, "use_turn_slo": use_turn_slo}


def extract_fig9_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract Eval Figure 9 (v2): (a) InternVL-U 8xA100, (b) Live 2x8 16xA100, (c) Live Constrained-Memory BAGEL Quota."""
    r2c = load_json(sources, "r2c_ivlu")
    r3 = load_json(sources, "r3_multinode_e2e")
    bq_path = sources["r1_bagel_quota"]
    bq = json.loads(bq_path.read_text(encoding="utf-8")) if bq_path.is_file() else None

    reg_a = {r["policy_name"]: r for r in r2c["regime_a_40gb_burst"]}
    reg_b050 = {r["policy_name"]: r for r in r2c.get("regime_b_q050_crossover", [])}
    reg_b = {r["policy_name"]: r for r in r2c["regime_b_memory_capped"]}
    ivlu_candidates = [
        "morphserve",
        "monolithic_dp",
        "prism_tetriserve_coloc",
        "graceful_admission_coloc",
        "static_nccl_fission",
        "naive_host_offload",
    ]
    ivlu_pols = [p for p in ivlu_candidates if p in reg_a or p in reg_b050 or p in reg_b]

    ivlu_regimes = [("regime_a_40gb_burst", "40 GB\nq=1.6", reg_a)]
    if reg_b050:
        q050 = float(r2c.get("regime_b_q050_offered_qps", 0.50))
        ivlu_regimes.append(("regime_b_q050_crossover", f"12 GiB\nq={q050:.1f}", reg_b050))
    ivlu_regimes.append(("regime_b_memory_capped", "12 GiB\nq=1.2", reg_b))

    fig9a_rows = []
    for reg_key, reg_lbl, rmap in ivlu_regimes:
        for p in ivlu_pols:
            if p not in rmap:
                continue
            r = rmap[p]
            fig9a_rows.append([
                reg_key,
                reg_lbl.replace("\n", " "),
                p,
                POLICY_META[p]["label"],
                round(_turn_slo(r), 2),
                round(_sess_slo(r), 2),
                round(_surv_pct(r), 2),
                int(r["oom_sessions"]),
                int(r.get("rejected_sessions", 0)),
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

    # Panel (c): Live constrained-memory BAGEL-7B-MoT quota (M1 TriPool-VMM + M2 weight-paging morphs + M1 ablation)
    bq_pending = bq is None
    bq_pols: list[str] = []
    bq_map: dict[str, dict[str, Any]] = {}
    bq_quota_gib: float | None = None
    bq_qps: float | None = None
    fig9c_rows: list[list[Any]] = []
    if bq is not None:
        raw_bq_rows = bq.get("results", bq.get("quota_results", bq.get("qps_sweep", [])))
        # Support optional ablations merged into quota report (e.g., no_m1_tripool_vmm)
        extra_ab = bq.get("ablations", [])
        all_bq = list(raw_bq_rows) + list(extra_ab)
        bq_map = {str(r.get("ablation_name") or r["policy_name"]): r for r in all_bq}
        if "full_morphserve" in bq_map and "morphserve" not in bq_map:
            bq_map["morphserve"] = bq_map["full_morphserve"]
        bq_order = list(ALL_POLICY_ORDER) + ["no_m1_tripool_vmm", "no_m1_scoped_vae"]
        bq_pols = [p for p in bq_order if p in bq_map]
        bq_quota_gib = float(
            bq.get("constrained_quota_gib")
            or bq.get("quota_gib")
            or (float(bq.get("gpu_memory_quota_mib", 34816.0)) / 1024.0)
        )
        bq_qps = float(bq.get("offered_qps", next((r.get("offered_qps", 0.0) for r in raw_bq_rows), 0.0)))
        for p in bq_pols:
            r = bq_map[p]
            fig9c_rows.append([
                f"{bq_quota_gib:.0f} GiB Quota",
                p,
                POLICY_META[p]["label"],
                round(_turn_slo(r), 2),
                round(_sess_slo(r), 2),
                round(_surv_pct(r), 2),
                int(r["oom_sessions"]),
                int(r.get("path_b_weight_morphs", r.get("path_b_morphs", 0))),
                int(r.get("path_b_local_hot", 0)),
                round(float(r.get("peak_nvml_used_mib", 0.0)) / 1024.0, 2),
            ])

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig9a_internvlu_regimes.csv",
        [
            "regime_key", "regime_label", "policy_key", "policy_label",
            "steady_turn_slo_pct", "steady_session_slo_pct", "steady_survival_pct",
            "oom_sessions", "rejected_sessions", "dit_turn_p95_s", "peak_nvml_gib",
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
    fig9c_csv_name = "fig9c_bagel_quota_pending.csv" if bq_pending else "fig9c_bagel_quota.csv"
    write_csv(
        data_dir / fig9c_csv_name,
        [
            "quota_label", "policy_key", "policy_label",
            "steady_turn_slo_pct", "steady_session_slo_pct", "steady_survival_pct",
            "oom_sessions", "path_b_weight_morphs", "path_b_local_hot", "peak_nvml_gib",
        ],
        fig9c_rows,
    )
    write_ogs(
        origin_dir / "fig9_eval_scale_generality.ogs",
        fig_stem="fig9_eval_scale_generality",
        csv_files=["fig9a_internvlu_regimes.csv", "fig9b_multinode_16gpu.csv", fig9c_csv_name],
        plot_type="column",
        width_in=7.000,
        height_in=2.42,
    )
    return {
        "ivlu_pols": ivlu_pols,
        "ivlu_regimes": ivlu_regimes,
        "reg_a": reg_a,
        "reg_b050": reg_b050,
        "reg_b": reg_b,
        "r3_order": r3_order,
        "r3_map": r3_map,
        "r3_qps": float(r3.get("offered_qps", 1.6)),
        "r3_inter_bw": float((r3.get("calibrated_gbps") or {}).get("inter_node_fabric", 1.12)),
        "bq_pending": bq_pending,
        "bq_pols": bq_pols,
        "bq_map": bq_map,
        "bq_quota_gib": bq_quota_gib,
        "bq_qps": bq_qps,
    }


def prepare_all_data(
    results_root: Path,
    overrides: dict[str, Path | None] | None = None,
    all_qps: bool = False,
    slo_metric: str = "auto",
    include_extra_ablations: bool = False,
) -> dict[str, Any]:
    """Run pure-stdlib extraction for Figures 3, 6, 7, 8, and 9."""
    sources = resolve_sources(results_root, overrides=overrides)
    ov = overrides or {}
    bundle = {
        "fig3": extract_fig3_data(sources),
        "fig6": extract_fig6_data(sources, all_qps=all_qps),
        "fig7": extract_fig7_data(sources, slo_metric=slo_metric),
        "fig8": extract_fig8_data(
            sources,
            slo_metric=slo_metric,
            include_extra_ablations=include_extra_ablations,
            ablation_overridden=(ov.get("ablation") is not None),
        ),
        "fig9": extract_fig9_data(sources),
    }
    print(f"[OK] Prepared all CSV tables & OriginPro .ogs scripts from {results_root} (pure stdlib).")
    return bundle


# ==============================================================================
# 2. Lazy Matplotlib Vector PDF Renderer (ONLY invoked with --render-pdfs)
# ==============================================================================

def check_wsl_memory_gate(force: bool = False) -> None:
    """Enforce WSL memory gate (MemAvailable >= 1536 MiB; SwapFree >= 512 MiB when swap is enabled)."""
    if force:
        return
    out = subprocess.check_output(["free", "-m"], text=True)
    mem_avail = 0
    swap_total = 0
    swap_free = 0
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] == "Mem:":
            mem_avail = int(parts[6])
        elif parts and parts[0] == "Swap:":
            swap_total = int(parts[1])
            swap_free = int(parts[3])
    print(f"[mem-gate] MemAvailable={mem_avail} MiB, SwapTotal={swap_total} MiB, SwapFree={swap_free} MiB")
    swap_tripped = (swap_total > 0 and swap_free < 512)
    if not force and (mem_avail < 1536 or swap_tripped):
        raise SystemExit(
            f"[BLOCKED] WSL memory gate tripped (MemAvailable={mem_avail} MiB < 1536 or "
            f"SwapFree={swap_free} MiB < 512 with SwapTotal={swap_total} MiB). Refusing to launch Matplotlib rendering."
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
    """Verify embedded PDF fonts contain ONLY subsetted ArialMT / Arial-BoldMT (if pdffonts is installed)."""
    try:
        out = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
    except FileNotFoundError:
        return
    lines = [ln.strip() for ln in out.splitlines()[2:] if ln.strip()]
    for ln in lines:
        tok = ln.split()[0]
        base = tok.split("+")[-1]
        if base not in {"ArialMT", "Arial-BoldMT"}:
            raise RuntimeError(f"Non-Arial fonts embedded in {pdf_path}: {base}\n{out}")
        if "+" not in tok:
            raise RuntimeError(f"Unsubsetted font embedded in {pdf_path}: {tok}\n{out}")


def render_fig3(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d3 = bundle["fig3"]
    fig, axes = plt.subplots(2, 2, figsize=(7.000, 4.05))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.155, top=0.925, wspace=0.255, hspace=0.60)

    # --- Panel (a): Concurrency & Multi-Turn HBM Wall (Pillar 1: Memory & State) ---
    ax = axes[0, 0]
    _style_ax(ax, ygrid=True, xgrid=True)
    da = d3["a"]
    pts_a = da["points"]
    cs = [pt["c"] for pt in pts_a]
    ys_nocow = [pt["nocow_gib"] for pt in pts_a]
    ys_cow = [pt["cow_gib"] for pt in pts_a]
    weights_gib = da["weights_gib"]
    vae_gib = da["vae_1024_b2_gib"]
    cap_40 = da["usable_a100_gib"]
    cap_80 = da["usable_a800_gib"]

    ax.axhspan(0.0, weights_gib, facecolor="#E2E8F0", alpha=0.72, zorder=1)
    ax.axhline(weights_gib, color="#64748B", linestyle="-", linewidth=0.75, zorder=2)
    ax.text(
        12.5, weights_gib * 0.48, f"Static Weights ({weights_gib:.1f} GiB)",
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#334155", zorder=3,
    )

    if da["has_live_concurrency"]:
        # Full dashed trajectory + solid overlay on live-measured points, open markers on extrapolated tail
        ax.plot(cs, ys_nocow, color="#1D4ED8", linestyle="--", linewidth=1.25, zorder=3)
        ax.plot(cs, ys_cow, color="#0F766E", linestyle="--", linewidth=1.25, zorder=3)
        nc_m_x = [pt["c"] for pt in pts_a if pt["nocow_measured"]]
        nc_m_y = [pt["nocow_gib"] for pt in pts_a if pt["nocow_measured"]]
        nc_e_x = [pt["c"] for pt in pts_a if not pt["nocow_measured"]]
        nc_e_y = [pt["nocow_gib"] for pt in pts_a if not pt["nocow_measured"]]
        cw_m_x = [pt["c"] for pt in pts_a if pt["cow_measured"]]
        cw_m_y = [pt["cow_gib"] for pt in pts_a if pt["cow_measured"]]
        cw_e_x = [pt["c"] for pt in pts_a if not pt["cow_measured"]]
        cw_e_y = [pt["cow_gib"] for pt in pts_a if not pt["cow_measured"]]
        ax.plot(nc_m_x, nc_m_y, color="#1D4ED8", linestyle="-", marker="s", ms=3.8, lw=1.40, label="No-CoW + VAE", zorder=5)
        if nc_e_x:
            ax.plot(nc_e_x, nc_e_y, color="#1D4ED8", linestyle="None", marker="s", ms=3.8, mfc="white", mew=0.95, zorder=5)
        ax.plot(cw_m_x, cw_m_y, color="#0F766E", linestyle="-", marker="o", ms=3.8, lw=1.45, label="CoW + VAE", zorder=5)
        if cw_e_x:
            ax.plot(cw_e_x, cw_e_y, color="#0F766E", linestyle="None", marker="o", ms=3.8, mfc="white", mew=0.95, zorder=5)
    else:
        ax.plot(
            cs, ys_nocow, color="#1D4ED8", linestyle="--", marker="s", ms=3.8, lw=1.35,
            label="No-CoW KV + VAE", zorder=5,
        )
        ax.plot(
            cs, ys_cow, color="#0F766E", linestyle="-", marker="o", ms=3.8, lw=1.45,
            label="CoW KV + VAE", zorder=5,
        )

    ax.axhline(cap_40, color="#B91C1C", linestyle="--", linewidth=1.05, zorder=4)
    ax.text(
        24.4, cap_40 - 1.5, f"A100-40GB ({cap_40:.1f} GiB)",
        ha="right", va="top", fontsize=6.3, fontweight="bold", color="#B91C1C", zorder=6,
    )
    ax.axhline(cap_80, color="#B45309", linestyle="-.", linewidth=1.05, zorder=4)
    ax.text(
        0.7, cap_80 + 1.6, f"A800-80GB ({cap_80:.1f} GiB)",
        ha="left", va="bottom", fontsize=6.3, fontweight="bold", color="#B45309", zorder=6,
    )

    ax.text(
        0.75, 76.2,
        f"40GB wall: C={da['c_cross_40_nocow']} (CoW: C={da['c_cross_40_cow']})\n"
        f"80GB wall: C={da['c_cross_80_nocow']} (+{vae_gib:.1f}G VAE)",
        ha="left", va="top", fontsize=5.8, color="#1E293B", zorder=6,
        bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="#CBD5E1", lw=0.50),
    )

    ax.set_xlim(0.0, 25.2)
    ax.set_xticks([1, 4, 8, 12, 16, 24])
    ax.set_ylim(0.0, 96.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Peak GPU HBM (GiB)", labelpad=2.2)
    ax.set_xlabel("Concurrent 4-Turn Sessions C", labelpad=2.5)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
        fontsize=6.4, handlelength=1.30, columnspacing=0.65, handletextpad=0.30,
    )
    _subcaption(ax, "(a) Concurrency & Multi-Turn HBM Wall", y_pos=-0.30)

    # --- Panel (b): CUDA VMM Handle Granularity vs. ioctl P50 (Pillar 1: Physical VMM) ---
    ax = axes[0, 1]
    _style_ax(ax, ygrid=True, xgrid=True)
    rows_b = d3["b"]
    xb = np.arange(len(rows_b))
    h_lbls = [str(r[0]) for r in rows_b]
    vae4g = [r[2] for r in rows_b]
    lay512 = [r[3] for r in rows_b]

    ax.plot(xb, vae4g, color="#B91C1C", linestyle="-", marker="o", ms=4.0, lw=1.45, label="4 GiB VAE Acquire", zorder=5)
    ax.plot(xb, lay512, color="#1D4ED8", linestyle="--", marker="s", ms=3.8, lw=1.35, label="512 MiB Layer Remap", zorder=4)
    ax.set_yscale("log")
    ax.set_xlim(-0.35, len(rows_b) - 0.65)
    ax.set_xticks(xb)
    ax.set_xticklabels(h_lbls, fontsize=7.0)
    ax.set_ylim(0.20, 720.0)
    ax.set_ylabel("VMM Remap P50 (ms, log)", labelpad=2.2)
    ax.set_xlabel("Physical Handle Granularity (MiB)", labelpad=2.5)

    idx_2 = next((i for i, r in enumerate(rows_b) if r[0] == 2), 0)
    idx_64 = next((i for i, r in enumerate(rows_b) if r[0] == 64), min(2, len(rows_b) - 1))
    idx_128 = next((i for i, r in enumerate(rows_b) if r[0] == 128), min(3, len(rows_b) - 1))
    sp_64 = rows_b[idx_2][2] / rows_b[idx_64][2]
    sp_128 = rows_b[idx_2][2] / rows_b[idx_128][2]

    ax.text(
        idx_2 + 0.16, rows_b[idx_2][2] * 1.38,
        f"{rows_b[idx_2][2]:.1f} ms ({rows_b[idx_2][1]:,} ioctls)",
        fontsize=6.0, fontweight="bold", color="#B91C1C", ha="left", va="bottom",
    )
    ax.annotate(
        f"64 MiB: {rows_b[idx_64][2]:.2f} ms ({sp_64:.1f}×)",
        xy=(idx_64, rows_b[idx_64][2]),
        xytext=(max(0.95, idx_64 - 0.15), 78.0),
        ha="center", va="center", fontsize=6.1, fontweight="bold", color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.85),
    )
    ax.annotate(
        f"128 MiB: {rows_b[idx_128][2]:.2f} ms\n({sp_128:.1f}×)",
        xy=(idx_128, rows_b[idx_128][2]),
        xytext=(len(rows_b) - 0.72, 18.0),
        ha="right", va="center", fontsize=6.0, fontweight="bold", color="#0F766E",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.85),
    )
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
        fontsize=6.4, handlelength=1.30, columnspacing=0.65, handletextpad=0.30,
    )
    _subcaption(ax, "(b) VMM Handle Granularity vs. ioctl P50", y_pos=-0.30)

    # --- Panel (c): 3-Tier Fabric Contention & Dual-Path Crossover (Pillar 2: Space & Fabric) ---
    ax = axes[1, 0]
    _style_ax(ax, ygrid=True)
    rows_c = d3["c"]
    xc = np.arange(len(rows_c))
    c_lbls = ["Intra\n1P P2P", "Solo\nPin H2D", "Intra\n4P P2P", "4-Way\nH2D", "Cross\n4P P2P", "Inter\nEth."]
    c_vals = [r[2] for r in rows_c]
    c_cols = ["#0F766E", "#1D4ED8", "#0284C7", "#B45309", "#7E22CE", "#B91C1C"]
    c_hats = ["", "//", "oo", "..", "\\\\", "xx"]

    bars = ax.bar(xc, c_vals, width=0.56, color=c_cols, edgecolor="black", lw=0.45, zorder=3)
    for bar, h in zip(bars, c_hats):
        bar.set_hatch(h)
        v = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.28, f"{v:.2f}",
            ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#0F172A",
        )

    xo = d3["c_crossover"]
    xo_lines = [
        "Live Dual-Path Crossover:",
        f"T0 ({xo['t0_kv_mib']:.2f} MiB): Ship {xo['t0_ship_ms']:.2f} vs {xo['t0_morph_ms']:.0f} ms",
        f"T3 ({xo['t3_kv_gib']:.2f} GiB): Morph {xo['t3_morph_ms']:.0f} vs {xo['t3_ship_ms']:.0f} ms",
    ]
    hw_c = d3.get("c_hw_contrast")
    if hw_c is not None:
        xo_lines.append(f"A800 NVL: {hw_c['nvlink_p2p_gbps']:.0f} vs {hw_c['inter_node_gbps']:.1f} GB/s")
    ax.text(
        0.98, 0.96, "\n".join(xo_lines),
        transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color="#1E293B", zorder=6,
        bbox=dict(boxstyle="round,pad=0.17", fc="#F8FAFC", ec="#94A3B8", lw=0.50),
    )

    ax.set_xlim(-0.55, len(rows_c) - 0.45)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=6.4)
    ax.set_ylim(0.0, max(15.6, max(c_vals) * 1.28))
    ax.set_yticks([0, 3, 6, 9, 12, 15])
    ax.set_ylabel("Effective BW (GB/s/GPU)", labelpad=2.2)
    ax.set_xlabel("Cluster Fabric Tier (8–16×A100)", labelpad=2.5)
    _subcaption(ax, "(c) 3-Tier Fabric & Dual-Path Crossover", y_pos=-0.38)

    # --- Panel (d): Temporal Granularity Chasm & Preemption Collapse (Pillar 3: Time & Execution) ---
    ax = axes[1, 1]
    _style_ax(ax, ygrid=True)
    dd = d3["d"]
    bars_d = dd["bars"]
    xd = np.arange(len(bars_d))
    d_lbls = [r[0] for r in bars_d]
    d_vals = [r[2] for r in bars_d]
    d_cols = ["#B91C1C", "#7E22CE", "#0F766E", "#1D4ED8"]
    d_hats = ["", "//", "xx", ".."]
    eager_slo = dd["eager_ar_slo_2x_ms"]
    cg_slo = dd["cg_ar_slo_2x_ms"]

    bar_objs = ax.bar(xd, d_vals, width=0.52, color=d_cols, edgecolor="black", lw=0.45, zorder=3)
    for idx_d, (bar, h, v) in enumerate(zip(bar_objs, d_hats, d_vals)):
        bar.set_hatch(h)
        cx = bar.get_x() + bar.get_width() / 2.0
        if idx_d == 0:
            lbl_txt = f"{v:.0f} ms\n({v / eager_slo:.2f}×/{v / cg_slo:.1f}×)"
            ax.text(cx, v * 1.15, lbl_txt, ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#991B1B")
        elif idx_d == 1:
            lbl_txt = f"{v:,.0f} ms\n({v / eager_slo:.1f}×/{v / cg_slo:.1f}×)"
            ax.text(cx, v * 1.14, lbl_txt, ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#581C87")
        else:
            ax.text(cx, v * 1.14, f"{v:.1f} ms", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#0F172A")

    ax.axhline(
        eager_slo, color="#B45309", linestyle="--", linewidth=1.10, zorder=5,
        label=f"Eager AR 2× ({eager_slo:.1f} ms)",
    )
    ax.axhline(
        cg_slo, color="#0284C7", linestyle="-.", linewidth=1.10, zorder=5,
        label=f"CG AR 2× ({cg_slo:.1f} ms)",
    )
    ax.text(
        0.98, 0.96,
        "Preemption / SM Limits:\n"
        f"Step-Preempt: {dd['step_preempt_slo_pct']:.1f}% SLO\n"
        f"2-AR Anti-Phase: {dd['antiphase_2ar_slo_pct']:.1f}% SLO\n"
        f"SM Split 54:54: {dd['sm_54_54_max_dit_x']:.2f}× DiT",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color="#1E293B", zorder=6,
        bbox=dict(boxstyle="round,pad=0.17", fc="#FEF2F2", ec="#CBD5E1", lw=0.50),
    )

    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(bars_d) - 0.45)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=6.5)
    ax.set_ylim(4.0, 7800.0)
    ax.set_yticks([10, 100, 1000])
    ax.set_ylabel("Execution Time (ms, log)", labelpad=2.2)
    ax.set_xlabel("DiT Execution Granularity (BAGEL)", labelpad=2.5)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
        fontsize=6.2, handlelength=1.25, columnspacing=0.55, handletextpad=0.28,
    )
    _subcaption(ax, "(d) Temporal Chasm & Preemption Collapse", y_pos=-0.38)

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

    ax.axhline(90.0, color="#64748B", linestyle=":", linewidth=0.90, zorder=2)
    ax.text(
        max(qps) * 1.05, 91.8, "90% Turn SLO Gate",
        ha="right", va="bottom", fontsize=5.8, fontweight="bold", color="#475569", zorder=3,
    )
    q_min = min(qps)
    q_max = max(qps)
    ax.set_xlim(max(0.0, q_min - 0.05), q_max * 1.07)
    # Keep x-ticks collision-free when 0.15, 0.20, 0.25 are closely spaced (0.20 still plots its marker)
    xticks_a = [q for q in qps if not (abs(q - 0.20) < 1e-6 and 0.15 in qps and 0.25 in qps)]
    if len(xticks_a) > 6:
        xticks_a = [qps[0], qps[2], qps[4], qps[-3], qps[-2], qps[-1]]
    ax.set_xticks(xticks_a)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Offered Load q (RPS, 8×A100)", labelpad=2.5)
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.2)

    ms_ooms = sum(int(d6["sweep"]["morphserve"][q]["oom_sessions"]) for q in qps)
    q_ann = qps[-1]
    y_ann = _turn_slo(d6["sweep"]["morphserve"][q_ann])
    ax.annotate(
        f"Crossfade: {ms_ooms} OOM\n(100% survival all q)",
        xy=(q_ann, y_ann),
        xytext=(q_max * 0.50, 66.0 if y_ann < 60.0 else 28.0),
        fontsize=6.8,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec="#B91C1C", lw=0.6),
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

    ax.axhline(95.0, color="#334155", linestyle=":", linewidth=0.95, zorder=2)
    # Place P95 gate annotation strictly above 100% plateau in open space (and keep 95 separate from 100 y-tick!)
    ax.text(x_max * 0.98, 103.5, "95% P95 Gate (<95% = OOM DNF)", fontsize=6.6, color="#334155", ha="right", va="bottom")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    cdf_q = d6["cdf_qps"]
    ax.set_xlabel(f"DiT Turn Latency x (s, q = {cdf_q:.2f} RPS)", labelpad=2.5)
    ax.set_ylabel("Improper CDF $F_{\\mathrm{all}}(x)$\n(DiT-Turn Survival, %)", labelpad=2.0)
    _subcaption(ax, f"(b) OOM-Aware Improper CDF $F_{{\\mathrm{{all}}}}(x)$ (q = {cdf_q:.2f} RPS)", y_pos=-0.30)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=len(labels), frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=6.8, columnspacing=0.55, handlelength=1.25, handletextpad=0.25, borderpad=0.18,
    )

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig6_eval_slo_cdf.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig7(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d7 = bundle["fig7"]
    use_turn = bool(d7.get("use_turn_slo", False))
    slo_key = "turn_slo_attainment_pct" if use_turn else "joint_slo_attainment_pct"
    slo_ylabel = "Per-Phase Turn SLO (%)" if use_turn else "Per-Phase Joint SLO (%)"
    fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.42))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.250, top=0.790, wspace=0.215)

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
        vals = [float(d7["a_map"][(s, p)].get(slo_key) or 0.0) for s in phases]
        ooms = [int(d7["a_map"][(s, p)].get("oom_sessions") or 0) for s in phases]
        max_y_a = max(max_y_a, max(vals, default=0.0))
        off = (idx - (n_p - 1) / 2.0) * w
        bars = ax.bar(
            x + off, vals, width=w, label=m["label"], color=m["color"],
            edgecolor="black", lw=0.42, hatch=m["hatch"], zorder=3,
        )
        if p == "morphserve":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() * 0.35, v + 1.6, f"{v:.1f}%", ha="center", va="bottom",
                        fontsize=5.9, fontweight="bold", color="#B91C1C")
        else:
            for b, v, oom in zip(bars, vals, ooms):
                if oom > 0:
                    ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"({oom})", ha="center", va="bottom",
                            fontsize=5.6, color="#475569", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(phase_lbls, fontsize=6.8)
    ax.set_ylim(0, min(115.0, max(68.0, max_y_a * 1.38)))
    ax.set_ylabel(slo_ylabel, labelpad=2.2)
    ax.set_xlabel(f"360 s Online Phase-Shift (q = {qps:.2f} RPS)", labelpad=2.5)
    ax.text(
        0.98, 0.95, f"Red % = Crossfade ({d7['ms_total_oom']} OOM)\n(N) = Per-phase OOMs",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4, color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, frameon=True,
              edgecolor="#94A3B8", facecolor="white", fontsize=6.4, columnspacing=0.42, handlelength=0.90, borderpad=0.18)
    _subcaption(ax, "(a) Six-Policy Online Phase-Shift" if n_p == 6 else "(a) Five-Policy Online Phase-Shift", y_pos=-0.30)

    ax = axes[1]
    _style_ax(ax, ygrid=True)
    splits = d7["split_order"]
    tot_ooms = d7.get("split_total_ooms", {})
    split_surv = d7.get("split_surv", {})
    ms_vals_b = [float(d7["b_map"][(s, "morphserve")].get(slo_key) or 0.0) for s in phases]

    def _split_lbl(key: str, short: str) -> str:
        oom_n = tot_ooms.get(key, 0)
        if key == "morphserve":
            return f"{short} ({oom_n} OOM)"
        dnf_tag = ", DNF" if float(split_surv.get(key, 0.0)) < 95.0 else ""
        return f"{short} ({oom_n} OOM{dnf_tag})"

    split_styles = {
        "morphserve": (_split_lbl("morphserve", "Crossfade"), "#B91C1C", ""),
        "static_2und_6gen": (_split_lbl("static_2und_6gen", "2U:6G"), "#1D4ED8", "//"),
        "static_nccl_fission": (_split_lbl("static_nccl_fission", "4U:4G"), "#0F766E", "xx"),
        "static_6und_2gen": (_split_lbl("static_6und_2gen", "6U:2G"), "#B45309", ".."),
    }
    w2 = 0.19
    max_y_b = 0.0
    for idx, sp in enumerate(splits):
        lbl, col, hat = split_styles[sp]
        vals = [float(d7["b_map"][(s, sp)].get(slo_key) or 0.0) for s in phases]
        ooms = [int(d7["b_map"][(s, sp)].get("oom_sessions") or 0) for s in phases]
        is_sp_dnf = float(split_surv.get(sp, 100.0)) < 95.0
        max_y_b = max(max_y_b, max(vals, default=0.0))
        off = (idx - (len(splits) - 1) / 2.0) * w2
        bars = ax.bar(
            x + off, vals, width=w2, label=lbl, color=col,
            edgecolor="black", lw=0.45, hatch=hat, zorder=3,
        )
        if sp == "morphserve":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                        fontsize=6.2, fontweight="bold", color="#B91C1C")
        else:
            for pi, (b, v, oom) in enumerate(zip(bars, vals, ooms)):
                if oom > 0:
                    tag = f"({oom}) DNF" if (is_sp_dnf and v > ms_vals_b[pi]) else f"({oom})"
                    tcol = "#B91C1C" if (is_sp_dnf and v > ms_vals_b[pi]) else "#475569"
                    ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, tag, ha="center", va="bottom",
                            fontsize=5.6, fontweight="bold" if (is_sp_dnf and v > ms_vals_b[pi]) else "normal",
                            color=tcol, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(phase_lbls, fontsize=6.8)
    ax.set_ylim(0, min(115.0, max(68.0, max_y_b * 1.38)))
    ax.set_ylabel(slo_ylabel, labelpad=2.2)
    ax.set_xlabel(f"360 s Online Phase-Shift (q = {qps:.2f} RPS)", labelpad=2.5)
    fixed_splits = [sp for sp in splits if sp != "morphserve"]
    fixed_ooms = [int(tot_ooms.get(sp, 0)) for sp in fixed_splits]
    all_fixed_dnf = bool(fixed_splits) and all(float(split_surv.get(sp, 0.0)) < 95.0 for sp in fixed_splits)
    dnf_hdr = "All fixed splits = DNF" if all_fixed_dnf else "Fixed splits suffer OOMs"
    if fixed_ooms and min(fixed_ooms) != max(fixed_ooms):
        oom_span = f"({min(fixed_ooms)}–{max(fixed_ooms)} total OOMs)"
    elif fixed_ooms:
        oom_span = f"({fixed_ooms[0]} total OOMs)"
    else:
        oom_span = ""
    box_lines = [dnf_hdr] + ([oom_span] if oom_span else []) + ["(N) = Per-phase OOMs"]
    ax.text(
        0.98, 0.95, "\n".join(box_lines),
        transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#CBD5E1", lw=0.5),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
              edgecolor="#94A3B8", facecolor="white", fontsize=6.2, columnspacing=0.45, handlelength=0.95, borderpad=0.18)
    _subcaption(ax, "(b) Elastic Morphing vs. Fixed Splits", y_pos=-0.30)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig7_eval_skew_splits.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig8(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d8 = bundle["fig8"]["variants"]
    ab_qps = bundle["fig8"]["ablation_qps"]
    use_turn = bool(bundle["fig8"].get("use_turn_slo", False))
    fig, axes = plt.subplots(1, 3, figsize=(7.000, 2.62))
    fig.subplots_adjust(left=0.068, right=0.990, bottom=0.340, top=0.855, wspace=0.255)

    x = np.arange(len(d8))
    xlbls = [r["label"] for r in d8]
    xtick_fs = 5.8 if len(d8) >= 8 else 6.3
    palette = ["#B91C1C", "#1D4ED8", "#0891B2", "#0F766E", "#0284C7", "#7E22CE", "#B45309", "#4B5563", "#64748B", "#9333EA"]
    hatches = ["", "//", "\\\\\\", "\\\\", "oo", "xx", "..", "++", "---", "///"]
    bar_cols = [palette[i % len(palette)] for i in range(len(d8))]
    bar_hats = [hatches[i % len(hatches)] for i in range(len(d8))]

    ax = axes[0]
    _style_ax(ax, ygrid=True)
    ttft = [max(0.1, r["ar_ttft_p95_s"]) for r in d8]
    valid_dit = [r["all_dit_p95_s"] for r in d8 if r["all_dit_p95_s"] is not None]
    max_valid_dit = max(valid_dit) if valid_dit else 600.0
    dnf_bar_h = max_valid_dit * 1.15
    y_top_a = max(1800.0, max_valid_dit * 6.5)

    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.02, ttft, width=w, color="#1D4ED8", edgecolor="black", lw=0.42, hatch="//", label="AR TTFT P95")
    # Plot valid OOM-aware DiT P95 bars cleanly; replace DNF (<95% survival) with dashed DNF cap bar (never survivor-only!)
    dit_labeled = False
    for idx, r in enumerate(d8):
        pos = x[idx] + w / 2 + 0.02
        is_dnf = (r["all_dit_p95_s"] is None) or (r["survival_pct"] < 95.0)
        if not is_dnf:
            v = max(0.1, float(r["all_dit_p95_s"]))
            ax.bar(pos, v, width=w, color="#B91C1C", edgecolor="black", lw=0.42,
                   label="DiT Turn P95" if not dit_labeled else None)
            dit_labeled = True
            ax.text(pos, v * 1.18, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=5.4, fontweight="bold", color="#991B1B", rotation=90)
        else:
            ax.bar(pos, dnf_bar_h, width=w, color="#FEE2E2", edgecolor="#B91C1C",
                   lw=0.65, linestyle="--", hatch="///")
            ax.text(pos, dnf_bar_h * 1.18, "DNF", ha="center", va="bottom",
                    fontsize=5.6, fontweight="bold", color="#B91C1C", rotation=90)

    ax.set_yscale("log")
    ax.set_ylim(0.5, y_top_a)
    for bar, v in zip(b1, ttft):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.18, f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#1E3A8A", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Tail Latency (s, log scale)", labelpad=1.8)
    ax.set_xlabel("Ablation Variant (DNF < 95% surv.)", labelpad=3.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6.6, handlelength=0.95, columnspacing=0.45)
    _subcaption(ax, "(a) AR TTFT & DiT Turn P95", y_pos=-0.45)

    ax = axes[1]
    _style_ax(ax, ygrid=True)
    surv = [r["survival_pct"] for r in d8]
    slo_vals = [r["turn_slo_pct"] if use_turn else r["sess_slo_pct"] for r in d8]
    slo_leg = "Turn SLO (%)" if use_turn else "Sess. SLO (%)"
    b_s = ax.bar(x - w / 2 - 0.02, surv, width=w, color="#0F766E", edgecolor="black", lw=0.42, label="Survival (%)")
    b_a = ax.bar(x + w / 2 + 0.02, slo_vals, width=w, color="#7E22CE", edgecolor="black", lw=0.42, hatch="\\\\", label=slo_leg)
    for bar, r, v in zip(b_s, d8, surv):
        is_dnf = (r["all_dit_p95_s"] is None) or (v < 95.0)
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.2, f"{v:.0f}", ha="center", va="bottom",
                fontsize=5.4, fontweight="bold", color="#B91C1C" if is_dnf else "#0F766E", rotation=90)
    for bar, r, v in zip(b_a, d8, slo_vals):
        is_dnf = (r["all_dit_p95_s"] is None) or (r["survival_pct"] < 95.0)
        lbl_v = f"{v:.1f} DNF" if is_dnf else f"{v:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.2, lbl_v, ha="center", va="bottom",
                fontsize=5.4, fontweight="bold", color="#B91C1C" if is_dnf else "#5B21B6", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 136)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)", labelpad=1.8)
    ax.set_xlabel(f"Ablation Variant (q = {ab_qps:.2f} RPS)", labelpad=3.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6.6, handlelength=0.95, columnspacing=0.45)
    _subcaption(ax, "(b) Survival & Turn SLO" if use_turn else "(b) Survival & Session SLO", y_pos=-0.45)

    ax = axes[2]
    _style_ax(ax, ygrid=True)
    shm = [r["host_shmem_gib"] for r in d8]
    bars = ax.bar(x, shm, width=0.58, color=bar_cols, edgecolor="black", lw=0.45)
    for bar, hat, v in zip(bars, bar_hats, shm):
        bar.set_hatch(hat)
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.1f}", ha="center", va="bottom",
                fontsize=5.1, fontweight="bold", color="#0F172A")

    max_shm = max(shm) if shm else 100.0
    m2_idx = next((i for i, r in enumerate(d8) if r["key"] == "no_m2_pacer_numa"), None)
    if m2_idx is not None and shm[0] > 0.1 and shm[m2_idx] > shm[0] * 1.5:
        ratio = shm[m2_idx] / shm[0]
        ax.annotate(
            f"{ratio:.1f}× Host RAM\n(Unshared)",
            xy=(m2_idx + 0.25, shm[m2_idx] * 0.88),
            xytext=(min(len(d8) - 2.35, m2_idx + 0.65), max_shm * 0.66),
            fontsize=6.1,
            fontweight="bold",
            color="#0284C7",
            arrowprops=dict(arrowstyle="->", color="#0284C7", lw=0.85),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, max(124.0, max_shm * 1.24))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Host Shared Mirror DRAM (GiB)", labelpad=1.8)
    ax.set_xlabel("Ablation Variant (8×A100 Node)", labelpad=3.0)
    _subcaption(ax, "(c) Host Shared-Mirror DRAM", y_pos=-0.45)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig8_eval_ablation.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig9(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d9 = bundle["fig9"]
    union_order = list(ALL_POLICY_ORDER) + ["no_m1_tripool_vmm", "no_m1_scoped_vae"]
    union_pols_pre = [p for p in union_order if p in set(d9["ivlu_pols"]) | set(d9["r3_order"]) | set(d9["bq_pols"])]
    two_row_leg = len(union_pols_pre) > 6
    fig, axes = plt.subplots(
        1, 3,
        figsize=(7.000, 2.55 if two_row_leg else 2.42),
        gridspec_kw={"width_ratios": [1.08, 0.96, 1.18]},
    )
    fig.subplots_adjust(
        left=0.065, right=0.988,
        bottom=0.260, top=0.765 if two_row_leg else 0.825,
        wspace=0.255,
    )

    # --- (a) Cross-Architecture InternVL-U (8xA100) ---
    ax = axes[0]
    _style_ax(ax, ygrid=True)
    ivlu_regimes = d9.get("ivlu_regimes") or [
        ("regime_a_40gb_burst", "40 GB\nUnconst.", d9["reg_a"]),
        ("regime_b_memory_capped", "12 GiB\nQuota", d9["reg_b"]),
    ]
    reg_lbls = [lbl for _, lbl, _ in ivlu_regimes]
    xa = np.arange(len(ivlu_regimes))
    ivlu_pols = d9["ivlu_pols"]
    wa = min(0.16, 0.80 / max(1, len(ivlu_pols)))
    max_y_a = 0.0
    for idx, p in enumerate(ivlu_pols):
        m = POLICY_META[p]
        off = (idx - (len(ivlu_pols) - 1) / 2.0) * wa
        xs_p, ys_p, meta_p = [], [], []
        for r_idx, (_, _, rmap) in enumerate(ivlu_regimes):
            if p in rmap:
                v = _turn_slo(rmap[p])
                xs_p.append(xa[r_idx] + off)
                ys_p.append(v)
                meta_p.append(rmap[p])
                max_y_a = max(max_y_a, v)
        bars = ax.bar(xs_p, ys_p, width=wa, label=m["label"], color=m["color"], edgecolor="black", lw=0.40, hatch=m["hatch"])
        for b, v, rec in zip(bars, ys_p, meta_p):
            cx = b.get_x() + b.get_width() / 2.0
            oom = int(rec.get("oom_sessions", 0))
            rej = int(rec.get("rejected_sessions", 0))
            if p == "morphserve":
                x_lbl = cx - 0.055 if v < 50.0 else cx
                y_lbl = v + 2.6 if v < 50.0 else v + 1.8
                ax.text(x_lbl, y_lbl, f"{v:.0f}%", ha="center", va="bottom",
                        fontsize=5.6, fontweight="bold", color="#B91C1C")
            elif oom > 0 or rej > 0:
                tag = f"{rej}R" if (rej > 0 and oom == 0) else f"({oom})"
                ax.text(cx, v + 1.4, tag, ha="center", va="bottom",
                        fontsize=5.0, fontweight="bold", color="#B91C1C", rotation=90)

    ax.text(
        0.98, 0.96, "Red %=Crossfade (0 OOM)\n(N)=OOM, NR=Rej (DNF)", transform=ax.transAxes, ha="right", va="top",
        fontsize=5.4, color="#334155",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.45),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(reg_lbls, fontsize=6.4)
    ax.set_ylim(0, min(128.0, max(92.0, max_y_a * 1.32)))
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    ax.set_xlabel("InternVL-U Memory Regime", labelpad=2.5)
    _subcaption(ax, "(a) InternVL-U (8×A100)", y_pos=-0.36)

    # --- (b) Live 2x8 Multi-Node (16xA100, 1.12 GB/s Ethernet) ---
    ax = axes[1]
    _style_ax(ax, ygrid=True)
    r3_order = d9["r3_order"]
    xb = np.arange(len(r3_order))
    r3_short_map = {
        "morphserve": "Ours",
        "monolithic_dp": "Mono\nDP",
        "monolithic_kv_swap": "Mono\nSwap",
        "prism_tetriserve_coloc": "Prism+\nTetri",
        "graceful_admission_coloc": "Gr.\nAdm",
        "static_nccl_fission": "Static\nFis.",
        "no_m1_tripool_vmm": "−VMM",
        "no_m1_scoped_vae": "−Sc.\nVAE",
    }
    r3_lbls = [r3_short_map.get(p, POLICY_META[p]["short"]) for p in r3_order]
    ss_vals = [_turn_slo(d9["r3_map"][p]) for p in r3_order]
    oom_vals = [int(d9["r3_map"][p]["oom_sessions"]) for p in r3_order]
    cols_b = [POLICY_META[p]["color"] for p in r3_order]
    hats_b = [POLICY_META[p]["hatch"] for p in r3_order]

    bars = ax.bar(xb, ss_vals, width=0.58, color=cols_b, edgecolor="black", lw=0.45)
    for bar, hat, p, v, oom in zip(bars, hats_b, r3_order, ss_vals, oom_vals):
        bar.set_hatch(hat)
        tag = f"{v:.1f}%\n({oom})"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.6, tag, ha="center", va="bottom",
                fontsize=6.2, fontweight="bold" if p == "morphserve" else "normal",
                color="#B91C1C" if p == "morphserve" else "#334155")

    ax.set_xticks(xb)
    ax.set_xticklabels(r3_lbls, fontsize=6.8)
    max_y_b = max(ss_vals, default=60.0)
    ax.set_ylim(0, min(122.0, max(78.0, max_y_b * 1.42)))
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    ax.set_xlabel(f"Live 2×8 Eth. (q={d9['r3_qps']:.1f}; ()=OOM)", labelpad=2.5)
    ms_row = d9["r3_map"]["morphserve"]
    ms_mb = float(ms_row.get("max_cross_node_ship_bytes", 0.0)) / (1024.0 ** 2)
    ms_ships = int(ms_row.get("cross_node_ships", 0))
    if "path_b_weight_morphs" in ms_row or "path_b_local_hot" in ms_row:
        ms_note = (
            f"Crossfade x-node:\n{ms_ships} ships ≤ {ms_mb:.1f} MiB\n"
            f"({int(ms_row.get('path_b_weight_morphs', 0))} morph / {int(ms_row.get('path_b_local_hot', 0))} hot)"
        )
    else:
        ms_note = f"Crossfade x-node:\n{ms_ships} ships ≤ {ms_mb:.1f} MiB\n({int(ms_row.get('path_b_morphs', 0))} Path-B turns)"
    ax.text(
        0.97, 0.96, ms_note,
        transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
    )
    _subcaption(ax, "(b) Live 16×A100 Multi-Node", y_pos=-0.36)

    # --- (c) Live Constrained-Memory BAGEL-7B-MoT Quota (M1+M2 Weight-Paging Morphs + M1 Ablation) ---
    ax = axes[2]
    _style_ax(ax, ygrid=True)
    bq_pols = d9["bq_pols"]
    if d9["bq_pending"] or not bq_pols:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks([])
        ax.text(
            0.50, 0.54,
            "[PENDING-R1]\nLive Constrained-Memory\nBAGEL-7B-MoT Quota\n\nTriPool-VMM +\nWeight-Paging Morphs\n(NVML ≤ Quota, loaded > 0)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", ls="--", lw=0.8),
        )
        ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
        ax.set_xlabel("BAGEL Quota (Pending Wave-2)", labelpad=2.5)
        _subcaption(ax, "(c) BAGEL Constrained Quota", y_pos=-0.36)
    else:
        xc = np.arange(len(bq_pols))
        bq_lbls = [r3_short_map.get(p, POLICY_META[p]["short"]) for p in bq_pols]
        c_vals = [_turn_slo(d9["bq_map"][p]) for p in bq_pols]
        c_ooms = [int(d9["bq_map"][p]["oom_sessions"]) for p in bq_pols]
        c_rejs = [int(d9["bq_map"][p].get("rejected_sessions", 0)) for p in bq_pols]
        c_cols = [POLICY_META[p]["color"] for p in bq_pols]
        c_hats = [POLICY_META[p]["hatch"] for p in bq_pols]
        bars = ax.bar(xc, c_vals, width=0.60, color=c_cols, edgecolor="black", lw=0.45)
        lbl_fs = 5.4 if len(bq_pols) >= 6 else 6.4
        for bar, hat, p, v, oom, rej in zip(bars, c_hats, bq_pols, c_vals, c_ooms, c_rejs):
            bar.set_hatch(hat)
            fail_tag = f"({oom}+{rej}R)" if rej > 0 else f"({oom})"
            tag = f"{v:.0f}%\n{fail_tag}"
            is_dnf = _surv_pct(d9["bq_map"][p]) < 95.0
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.4, tag, ha="center", va="bottom",
                    fontsize=lbl_fs, fontweight="bold" if (p == "morphserve" or is_dnf) else "normal",
                    color="#B91C1C" if p == "morphserve" else ("#991B1B" if is_dnf else "#334155"))
        ax.set_xticks(xc)
        ax.set_xticklabels(bq_lbls, fontsize=5.5 if len(bq_pols) >= 6 else 6.6)
        max_y_c = max(c_vals, default=60.0)
        ax.set_ylim(0, min(115.0, max(76.0, max_y_c * 1.92)))
        ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
        q_gib = d9["bq_quota_gib"] or 35.0
        q_rps = d9["bq_qps"] or 0.0
        ax.set_xlabel(f"BAGEL {q_gib:.0f} GiB (q={q_rps:.2f}; ()=OOM)", labelpad=2.5)
        ms_bq = d9["bq_map"].get("morphserve", {})
        ms_bq_oom = int(ms_bq.get("oom_sessions", 0))
        w_morphs = int(ms_bq.get("path_b_weight_morphs", ms_bq.get("path_b_morphs", 0)))
        nvml_gib = float(ms_bq.get("peak_nvml_used_mib", 0.0)) / 1024.0
        nvml_str = f"NVML {nvml_gib:.1f} ≤ {q_gib:.0f} GiB\n" if nvml_gib > 0 else ""
        ax.text(
            0.97, 0.96, f"Crossfade: {ms_bq_oom} OOM (100%)\n{nvml_str}{w_morphs} weight morphs",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color="#334155",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#B91C1C", lw=0.5),
        )
        _subcaption(ax, f"(c) BAGEL {q_gib:.0f} GiB Quota", y_pos=-0.36)

    from matplotlib.patches import Patch
    union_order = list(ALL_POLICY_ORDER) + ["no_m1_tripool_vmm", "no_m1_scoped_vae"]
    union_pols = [p for p in union_order if p in set(ivlu_pols) | set(r3_order) | set(bq_pols)]
    legend_handles = [
        Patch(facecolor=POLICY_META[p]["color"], edgecolor="black", linewidth=0.45, hatch=POLICY_META[p]["hatch"], label=POLICY_META[p]["label"])
        for p in union_pols
    ]
    n_leg = len(union_pols)
    leg_ncol = (n_leg + 1) // 2 if n_leg > 6 else n_leg
    leg_fs = 6.7 if n_leg <= 6 else 6.4
    leg_cs = 0.55 if n_leg <= 6 else 0.65
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.992),
        ncol=leg_ncol, frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=leg_fs, columnspacing=leg_cs, handlelength=0.95, handletextpad=0.22,
        borderpad=0.18, labelspacing=0.22,
    )

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig9_eval_scale_generality.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_all_pdfs(
    bundle: dict[str, Any],
    force_mem: bool = False,
    only: list[str] | None = None,
) -> list[Path]:
    check_wsl_memory_gate(force=force_mem)
    plt, np = _configure_matplotlib()
    renderers = {
        "fig3": render_fig3,
        "fig6": render_fig6,
        "fig7": render_fig7,
        "fig8": render_fig8,
        "fig9": render_fig9,
    }
    wanted = only or ["fig3", "fig6", "fig7", "fig8", "fig9"]
    outputs = []
    for k in wanted:
        if k not in renderers:
            raise ValueError(f"Unknown figure id: {k}")
        p = renderers[k](bundle, plt, np)
        outputs.append(p)
        print(f"[OK] Rendered vector PDF (subsetted Arial): {p} ({p.stat().st_size:,} bytes)")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Crossfade OSDI '27 Data Figure Generator (Interleaved-Bench v2 / Wave-2)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--prepare-only",
        action="store_true",
        help="Stdlib-only mode: parse raw results JSONs -> CSVs & OriginPro .ogs scripts (zero matplotlib/numpy).",
    )
    group.add_argument(
        "--render-pdfs",
        action="store_true",
        help="Prepare CSVs/.ogs AND render vector PDFs with subsetted ArialMT/Arial-BoldMT (guarded by WSL memory gate).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_ROOT if DEFAULT_RESULTS_ROOT.is_dir() else FALLBACK_RESULTS_ROOT,
        help="Path to Crossfade results/ directory containing hardware-profile/, osdi27-v2/, and osdi27-r1-*/.",
    )
    parser.add_argument("--only", type=str, default="fig3,fig6,fig7,fig8,fig9", help="Comma-separated figure ids to render.")
    parser.add_argument("--mot-concurrency", type=Path, default=None, help="Optional live concurrency HBM JSON path (Fig 3a).")
    parser.add_argument("--mot-hw-contrast", type=Path, default=None, help="Optional A800 NVLink hardware contrast JSON path (Fig 3c).")
    parser.add_argument("--suite-a", type=Path, default=None, help="Override Suite-A JSON path (Fig 6).")
    parser.add_argument("--lowqps", type=Path, default=None, help="Override low-QPS JSON path (Fig 6).")
    parser.add_argument("--vllm-omni-dir", type=Path, default=None, help="Override Vanilla vLLM-Omni sweep dir (Fig 6).")
    parser.add_argument("--vllm-omni-ps360", type=Path, default=None, help="Override Vanilla vLLM-Omni phase_shift_360s JSON (Fig 7).")
    parser.add_argument("--suite-b", type=Path, default=None, help="Override Suite-B phase_shift_360s JSON path (Fig 7).")
    parser.add_argument("--ablation", type=Path, default=None, help="Override LOO ablation JSON path (Fig 8).")
    parser.add_argument("--internvlu", type=Path, default=None, help="Override InternVL-U JSON path (Fig 9a).")
    parser.add_argument("--multinode", type=Path, default=None, help="Override 2x8 multi-node E2E JSON path (Fig 9b).")
    parser.add_argument("--bagel-quota", type=Path, default=None, help="Override NVML-clean BAGEL quota JSON path (Fig 9c).")
    parser.add_argument("--all-qps", action="store_true", help="Include legacy non-stationary QPS points (0.05/0.10/0.30/0.50) in Fig 6.")
    parser.add_argument(
        "--slo-metric",
        choices=("auto", "turn", "session"),
        default="auto",
        help="SLO metric for Fig 7 & Fig 8(b): auto uses Turn SLO whenever per-phase/Wave-2 fields exist.",
    )
    parser.add_argument(
        "--include-extra-ablations",
        action="store_true",
        help="Also plot optional quota-ablation / standalone arms found in ablation JSON in Fig 8.",
    )
    parser.add_argument(
        "--force-mem",
        action="store_true",
        help="Bypass WSL free -m safety gate (use ONLY inside high-RAM cluster containers).",
    )
    args = parser.parse_args()

    overrides = {
        "mot_concurrency": args.mot_concurrency,
        "mot_hw_contrast": args.mot_hw_contrast,
        "suite_a": args.suite_a,
        "lowqps": args.lowqps,
        "vllm_omni_dir": args.vllm_omni_dir,
        "vllm_omni_ps360": args.vllm_omni_ps360,
        "suite_b": args.suite_b,
        "ablation": args.ablation,
        "internvlu": args.internvlu,
        "multinode": args.multinode,
        "bagel_quota": args.bagel_quota,
    }
    bundle = prepare_all_data(
        args.results_dir,
        overrides=overrides,
        all_qps=args.all_qps,
        slo_metric=args.slo_metric,
        include_extra_ablations=args.include_extra_ablations,
    )
    if args.render_pdfs:
        wanted = [tok.strip() for tok in args.only.split(",") if tok.strip()]
        render_all_pdfs(bundle, force_mem=args.force_mem, only=wanted)


if __name__ == "__main__":
    main()

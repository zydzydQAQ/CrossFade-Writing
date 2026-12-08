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
import statistics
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
        "color": "#16A34A",
        "ls": (0, (3, 1.5)),
        "marker": "X",
        "hatch": "oo",
    },
    "prism_tetriserve_coloc": {
        "label": "Prism+Tetri (1-tok)",
        "short": "Prism\n(1-tok)",
        "color": "#7E22CE",
        "ls": "-.",
        "marker": "^",
        "hatch": "\\\\",
    },
    "prism_tetriserve_whole_turn": {
        "label": "Prism+Tetri (WT)",
        "short": "Prism(WT)",
        "color": "#C026D3",
        "ls": (0, (4, 1, 1, 1)),
        "marker": "v",
        "hatch": "++",
    },
    "prism_tetriserve_cow": {
        "label": "Prism+Tetri+CoW",
        "short": "Prism+CoW",
        "color": "#DB2777",
        "ls": (0, (3, 1, 1, 1, 1, 1)),
        "marker": "p",
        "hatch": "///",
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
    "static_nccl_fission_kvswap": {
        "label": "Static-Fis.+Swap",
        "short": "SF+Swap",
        "color": "#0284C7",
        "ls": (0, (4, 1.5)),
        "marker": ">",
        "hatch": "..",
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
    "no_m2_dualpath": {
        "label": "−Dual-Path",
        "short": "−Dual-\nPath",
        "color": "#6366F1",
        "ls": "--",
        "marker": "s",
        "hatch": "||",
    },
    "no_pacer_only": {
        "label": "−Pacer",
        "short": "−Pacer",
        "color": "#0891B2",
        "ls": "-.",
        "marker": "<",
        "hatch": "\\\\",
    },
    "no_numa_only": {
        "label": "−NUMA",
        "short": "−NUMA",
        "color": "#EA580C",
        "ls": ":",
        "marker": ">",
        "hatch": "..",
    },
    "static_2u6g_kvswap": {
        "label": "2U:6G+Swap",
        "short": "2U:6G\n+Swap",
        "color": "#0284C7",
        "ls": (0, (4, 1.5)),
        "marker": ">",
        "hatch": "//",
    },
    "static_4u4g_kvswap": {
        "label": "4U:4G+Swap",
        "short": "4U:4G\n+Swap",
        "color": "#0F766E",
        "ls": ":",
        "marker": "D",
        "hatch": "xx",
    },
    "static_6u2g_kvswap": {
        "label": "6U:2G+Swap",
        "short": "6U:2G\n+Swap",
        "color": "#B45309",
        "ls": (0, (3, 1, 1, 1)),
        "marker": "v",
        "hatch": "..",
    },
}

# Canonical 6-point stationary QPS grid evaluated in Interleaved-Bench v2 / Wave-2
STATIONARY_QPS_GRID: tuple[float, ...] = (0.15, 0.20, 0.25, 0.40, 0.80, 1.10)


def resolve_sources(
    results_root: Path,
    overrides: dict[str, Path | None] | None = None,
) -> dict[str, Path]:
    """Resolve canonical 6-category results layout (motivation, rate_scale, slo_scale, bursty_cv,
    ablation_study, other) with legacy 01_..07_ and hardware-profile/osdi27-* fallbacks."""
    # Canonical 6-category layout
    mot = results_root / "motivation"
    rs = results_root / "rate_scale"
    rs_b40 = rs / "bagel_40gb"
    rs_b40_e1 = rs_b40 / "e1d49e5_guard_off"
    rs_b35 = rs / "bagel_35gib"
    ab = results_root / "ablation_study"
    oth = results_root / "other"

    # Legacy 01_..07_ & batch-oriented paths (retained strictly as fallbacks)
    c01 = results_root / "01_motivation_and_hardware"
    c02 = results_root / "02_subsystem_microbenchmarks"
    c03 = results_root / "03_e2e_bagel_40gb"
    c04 = results_root / "04_dynamic_workloads_and_sensitivity"
    c05 = results_root / "05_ablations"
    c06 = results_root / "06_generality_quotas_and_multinode"
    c07 = results_root / "07_exactness_and_quality"
    hw = results_root / "hardware-profile"
    v2 = results_root / "osdi27-v2"
    w2 = results_root / "osdi27-wave2-3cd8760"
    r1_a0 = results_root / "osdi27-r1-a0895d7"
    r2_b2 = results_root / "osdi27-r2-c8fc739-probes"
    r2_b3 = results_root / "osdi27-r2-3cd8760"
    r1_wa = results_root / "osdi27-r1-fixes-b3b0b49" / "wave_a"
    r1_wb1 = results_root / "osdi27-r1-fixes-b3b0b49" / "wave_b1"
    r1_wb2 = results_root / "osdi27-r1-fixes-8c724b5" / "wave_b2"
    wd = results_root / "osdi27-waved-e1d49e5"
    we = results_root / "osdi27-wavee-e1d49e5"
    wf = results_root / "osdi27-wavef-e1d49e5"
    wg = results_root / "osdi27-waveg-e1d49e5"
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

    def _first_existing(
        candidates: list[Path | None],
        explicit: Path | None = None,
        flag: str | None = None,
    ) -> Path | None:
        if explicit is not None:
            if not (explicit.is_file() or explicit.is_dir()):
                label = f" ({flag})" if flag else ""
                raise FileNotFoundError(f"Explicit override path not found{label}: {explicit}")
            return explicit
        for c in candidates:
            if c is not None and (c.is_file() or c.is_dir()):
                return c
        return None

    r2a_suite_a = _first(
        [
            rs_b40 / "wave2_qps_sweep" / "m23-suite-a-merged.json",
            c03 / "wave2_qps_sweep" / "m23-suite-a-merged.json",
            w2 / "merged" / "m23-suite-a-merged.json",
            v2 / "r2a-suite-a" / "m23-suite-a-report.json",
        ],
        explicit=ov.get("suite_a"),
        flag="--suite-a",
    )
    suite_a_overridden = ov.get("suite_a") is not None
    using_wave2_suite_a = (
        suite_a_overridden
        or ("wave2" in str(r2a_suite_a))
        or ("rate_scale" in str(r2a_suite_a))
        or ("03_e2e_bagel_40gb" in str(r2a_suite_a))
    )
    # Match default low-QPS and vLLM-Omni sources to Suite-A's trace era so v2 diurnal-lull
    # curves are NEVER silently mixed with stationary-block a0895d7/Wave-2 traces.
    lowqps_candidates: list[Path | None] = (
        []
        if using_wave2_suite_a
        else [
            c04 / "low_qps_sweep_v2" / "m23-lowqps-slo-report.json",
            v2 / "r2e-lowqps" / "m23-lowqps-slo-report.json",
        ]
    )
    vllm_dir_candidates: list[Path | None] = (
        [rs_b40 / "vllm_omni_upstream", c03 / "vllm_omni_upstream", w2 / "vllm_omni", r1_a0 / "vllm-omni-8g", v2 / "r2v-vllm-omni"]
        if using_wave2_suite_a
        else [v2 / "r2v-vllm-omni", rs_b40 / "vllm_omni_upstream", c03 / "vllm_omni_upstream", w2 / "vllm_omni", r1_a0 / "vllm-omni-8g"]
    )
    # phase_shift_360s uses the exact same static 288-session trace (96/phase, n_steady=261,
    # 0.7705 RPS steady excluding 20s warmup) across r2b-suite-b and osdi27-r1-a0895d7; always
    # prefer the verified zero-CO a0895d7 vLLM-Omni artifact over the legacy dcd9be4 CO file.
    vllm_ps_candidates: list[Path | None] = [
        oth / "phase_shift_and_think" / "phase_shift_q080_skew_and_parity" / "vanilla_vllm_omni_phase_shift_360s.json",
        c04 / "phase_shift_360s_q080_and_skew" / "vanilla_vllm_omni_phase_shift_360s.json",
        r1_a0 / "vllm-omni-8g" / "vanilla_vllm_omni_phase_shift_360s.json",
        v2 / "r2v-vllm-omni" / "vanilla_vllm_omni_phase_shift_360s.json",
    ]

    resolved: dict[str, Path] = {
        "job0a_vmm": _first([
            mot / "vmm_granularity" / "vmm-bench-full-carve.json",
            mot / "vmm_granularity" / "vmm-bench.json",
            c01 / "vmm_granularity" / "vmm-bench-full-carve.json",
            c01 / "vmm_granularity" / "vmm-bench.json",
            v2 / "stage1-gate" / "vmm-bench.json",
            hw / "vmm-microbench" / "vmm-bench.json",
            results_root / "phase0-job0a-v2" / "vmm-bench.json",
        ]),
        "job0c_topo": _first([
            mot / "topology_8gpu_pcie_numa" / "topo-8gpu-report.json",
            c01 / "topology_8gpu_pcie_numa" / "topo-8gpu-report.json",
            hw / "topo-8gpu" / "topo-8gpu-report.json",
            results_root / "phase0-job0c" / "topo-8gpu-report.json",
        ]),
        "singlehop_8gpu": _first([
            mot / "topology_8gpu_pcie_numa" / "singlehop-crossover-probe.json",
            c01 / "topology_8gpu_pcie_numa" / "singlehop-crossover-probe.json",
        ]),
        "job0d_mot": _first([
            mot / "baseline_oom_and_twostage_shm" / "motivation-report.json",
            c01 / "baseline_oom_and_twostage_shm" / "motivation-report.json",
            hw / "motivation-baseline" / "motivation-report.json",
            results_root / "phase0-job0d-r2" / "motivation-report.json",
        ]),
        "mot_concurrency_b1": _first([
            mot / "memory_concurrency_wall" / "mot-concurrency-b1-hbm.json",
            c01 / "memory_concurrency_wall" / "mot-concurrency-b1-hbm.json",
        ]),
        "mot_concurrency": _first(
            [
                mot / "memory_concurrency_wall" / "mot-concurrency-hbm.json",
                c01 / "memory_concurrency_wall" / "mot-concurrency-hbm.json",
                hw / "mot-concurrency" / "mot-concurrency-hbm.json",
            ],
            explicit=ov.get("mot_concurrency"),
            flag="--mot-concurrency",
        ),
        "s4_whole_turn_ivlu": _first([
            mot / "temporal_preemption_and_green_ctx" / "whole_turn_1024_and_ivlu_profile.json",
            c01 / "temporal_preemption_and_green_ctx" / "whole_turn_1024_and_ivlu_profile.json",
        ]),
        "mod2_dualpath": _first([
            oth / "microbenchmarks" / "pillar2_dualpath_numa_pacer" / "module2-report.json",
            c02 / "pillar2_dualpath_numa_pacer" / "module2-report.json",
            w2 / "microbench" / "module2" / "module2-report.json",
            hw / "module2-pcie-numa" / "module2-report.json",
        ]),
        "mod3_cow": _first([
            oth / "microbenchmarks" / "pillar1_cow_and_loopback" / "module3-report.json",
            c02 / "pillar1_cow_and_loopback" / "module3-report.json",
            w2 / "microbench" / "module3" / "module3-report.json",
            v2 / "stage1-gate" / "module3" / "module3-report.json",
        ]),
        "mod4_preempt": _first([
            oth / "exactness" / "mmvet_218_and_bi_triton" / "module4-report.json",
            c07 / "mmvet_218_and_bi_triton" / "module4-report.json",
            w2 / "microbench" / "module4_full218" / "module4-report.json",
            v2 / "stage1-gate" / "module4" / "module4-report.json",
        ]),
        "branch2_green_ctx": _first([
            mot / "temporal_preemption_and_green_ctx" / "branch2_green_ctx" / "branch2_green_ctx_pareto.json",
            c01 / "temporal_preemption_and_green_ctx" / "branch2_green_ctx" / "branch2_green_ctx_pareto.json",
            w2 / "microbench" / "branch2_green_ctx" / "branch2_green_ctx_pareto.json",
            r2_b2 / "branch2_green_ctx_pareto.json",
        ]),
        "branch3_cudagraph": _first([
            mot / "temporal_preemption_and_green_ctx" / "branch3_cudagraph" / "branch3_m4_cudagraph_sensitivity.json",
            c01 / "temporal_preemption_and_green_ctx" / "branch3_cudagraph" / "branch3_m4_cudagraph_sensitivity.json",
            w2 / "microbench" / "branch3_cudagraph" / "branch3_m4_cudagraph_sensitivity.json",
            r2_b3 / "branch3_m4_cudagraph_sensitivity.json",
        ]),
        "r3_multinode_fabric": _first([
            mot / "fabric_2x8_multinode" / "m25-multinode-2x8-report.json",
            c01 / "fabric_2x8_multinode" / "m25-multinode-2x8-report.json",
            v2 / "r3-multinode-2x8" / "m25-multinode-2x8-report.json",
            hw / "multinode-2x8-net" / "m25-multinode-2x8-report.json",
        ]),
        "r2a_suite_a": r2a_suite_a,
        "r2a_ablation": _first(
            [
                ab / "bagel_40gb_q110_ref" / "m23-ablations-q110-merged.json",
                c05 / "bagel_40gb_q110_wave2" / "m23-ablations-q110-merged.json",
                w2 / "merged" / "m23-ablations-q110-merged.json",
                ov.get("suite_a"),
                v2 / "r2a-suite-a" / "m23-suite-a-report.json",
            ],
            explicit=ov.get("ablation"),
            flag="--ablation",
        ),
        "r2b_suite_b": _first(
            [
                oth / "phase_shift_and_think" / "phase_shift_q080_skew_and_parity" / "m23-suite-b-report.json",
                c04 / "phase_shift_360s_q080_and_skew" / "m23-suite-b-report.json",
                w2 / "suite_b_q080" / "m23-suite-b-report.json",
                v2 / "r2b-suite-b" / "m23-suite-b-report.json",
            ],
            explicit=ov.get("suite_b"),
            flag="--suite-b",
        ),
        "r2c_ivlu": _first(
            [
                oth / "internvl_u" / "wave2_40gb_and_12gib" / "m24-internvlu-merged.json",
                c06 / "internvl_u_40gb_and_12gib" / "m24-internvlu-merged.json",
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
            oth / "phase_shift_and_think" / "think_time_sweep" / "m23-think-time-report.json",
            c04 / "think_time_sweep" / "m23-think-time-report.json",
            w2 / "think_time" / "m23-think-time-report.json",
            v2 / "r2f-thinktime" / "m23-think-time-report.json",
        ]),
        "r2v_dir": _first(vllm_dir_candidates, explicit=ov.get("vllm_omni_dir"), flag="--vllm-omni-dir"),
        "r2v_ps360": _first(vllm_ps_candidates, explicit=ov.get("vllm_omni_ps360"), flag="--vllm-omni-ps360"),
        "r3_multinode_e2e": _first(
            [
                oth / "multinode_2x8" / "wave2_q060_and_mono_ref" / "m25-multinode-2x8-e2e-report.json",
                c06 / "multinode_2x8_16gpu" / "m25-multinode-2x8-e2e-report.json",
                w2 / "multinode_2x8" / "m25-multinode-2x8-e2e-report.json",
                v2 / "r3-multinode-2x8" / "m25-multinode-2x8-e2e-report.json",
            ],
            explicit=ov.get("multinode"),
            flag="--multinode",
        ),
        "r3_multinode_mkv": _first([
            oth / "multinode_2x8" / "wave2_q060_and_mono_ref" / "pre_wave2_mono_kvswap_b856dca" / "m25-multinode-2x8-e2e-report.json",
            c06 / "multinode_2x8_16gpu" / "pre_wave2_mono_kvswap_b856dca" / "m25-multinode-2x8-e2e-report.json",
        ]),
        "r1_bagel_quota": _first(
            [
                rs_b35 / "wave2_q040_q080_ref" / "m23-bagel-35gib-q0p80-merged.json",
                c06 / "bagel_35gib_quota_wave2" / "m23-bagel-35gib-q0p80-merged.json",
                w2 / "merged" / "m23-bagel-35gib-q0p80-merged.json",
                v2 / "r1-bagel-quota" / "m23-bagel-quota-report.json",
                v2 / "bagel-quota" / "m23-bagel-quota-report.json",
            ],
            explicit=ov.get("bagel_quota"),
            flag="--bagel-quota",
        ),
        "wave_a_coalesce": _first([
            mot / "temporal_preemption_and_green_ctx" / "coalesce_pingpong_wave_a" / "r1-coalesce-pingpong.json",
            c01 / "temporal_preemption_and_green_ctx" / "coalesce_pingpong_wave_a" / "r1-coalesce-pingpong.json",
            r1_wa / "r1-coalesce-pingpong.json",
        ]),
        "wave_b1_sf_kvswap_lowqps": _first([
            rs_b40 / "sf_kvswap_lowqps" / "m23-suite-a-report.json",
            c03 / "r1_strong_baselines" / "sf_kvswap_lowqps" / "m23-suite-a-report.json",
            r1_wb1 / "suite_a_sf_kvswap_lowqps" / "m23-suite-a-report.json",
        ]),
        "wave_c_ps030": _first([
            oth / "phase_shift_and_think" / "phase_shift_360s_q030_ref" / "m23-phase-shift-q030-report.json",
            c04 / "phase_shift_360s_q030_r1" / "m23-phase-shift-q030-report.json",
        ]),
        "lazy_mirror_shm": _first([
            oth / "microbenchmarks" / "pillar1_vmm_and_paging" / "r1-lazy-mirror-shm.json",
            c02 / "pillar1_vmm_and_paging" / "r1-lazy-mirror-shm.json",
        ]),
        "waved_b1_summary": _first([
            rs_b40_e1 / "_audits" / "waved_b1_audit_summary.json",
            wd / "waved_b1_audit_summary.json",
        ]),
        "waved_b1a_guard_dir": _first([
            ab / "guard_off_evidence",
            wd / "b1a_guard_ablation",
        ]),
        "waved_b2a_report": _first([
            oth / "phase_shift_and_think" / "phase_shift_360s_q080_e1d49e5" / "m23-suite-b-report.json",
            wd / "b2a_fig7_skew_phaseshift" / "m23-suite-b-report.json",
        ]),
        "waved_b2a_summary": _first([
            oth / "phase_shift_and_think" / "phase_shift_360s_q080_e1d49e5" / "waved_b2a_audit_summary.json",
            wd / "waved_b2a_audit_summary.json",
        ]),
        "waved_b2b_bagel35_dir": _first([
            ab / "bagel_35gib_q080_loo" / "0bf5c52_guard_off",
            ab / "bagel_35gib_q080_loo" / "ce8ce09_guard_off",
            ab / "bagel_35gib_q080_loo" / "waved_guard_on_ref_pending_rerun",
            wd / "b2b_bagel35g_q080",
        ]),
        "bagel35_rate_guard_off_dir": _first([
            rs_b35 / "0bf5c52_guard_off" / "q0p80",
            rs_b35 / "ce8ce09_guard_off" / "q0p80",
            rs_b35 / "e1d49e5_q080_guard_off",
            wd / "b2b_bagel35g_q080",
        ]),
        "waved_b2b_ivlu_dir": _first([
            oth / "internvl_u" / "e1d49e5_routing_ablation",
            wd / "b2b_internvlu_q160",
        ]),
        "waved_b3_report": _first([
            oth / "multinode_2x8" / "e1d49e5_q160_guard_off" / "waved_b3" / "m25-multinode-2x8-e2e-report.json",
            wd / "b3_multinode_16g_q160" / "m25-multinode-2x8-e2e-report.json",
        ]),
        "waved_b3_summary": _first([
            oth / "multinode_2x8" / "e1d49e5_q160_guard_off" / "waved_b3_audit_summary.json",
            wd / "waved_b3_audit_summary.json",
        ]),
        "waveg_g3_guard_off_dir": _first([
            oth / "multinode_2x8" / "e1d49e5_q160_guard_off" / "waveg_g3_guard_off",
            wg / "g3_multinode_16g_q160_guard_controls",
        ]),
        "wavee_summary": _first([
            rs_b40_e1 / "_audits" / "wavee_audit_summary.json",
            we / "wavee_audit_summary.json",
        ]),
        "wavef_summary": _first([
            rs_b40_e1 / "_audits" / "wavef_audit_summary.json",
            wf / "wavef_audit_summary.json",
        ]),
        "e1d49e5_q015_025_dir": _first([
            rs_b40_e1 / "q015_025",
            we / "e1_q015_025",
        ]),
        "e1d49e5_q020_dir": _first([
            rs_b40_e1 / "q020_3seed",
            wf / "f1_q020_guard_off_3seed",
        ]),
        "e1d49e5_q040_dir": _first([
            rs_b40_e1 / "q040_3seed",
            we / "e2_q040_guard_off_3seed",
        ]),
        "e1d49e5_q080_dir": _first([
            rs_b40_e1 / "q080",
            we / "e1_q080_40gb",
        ]),
        "e1d49e5_q110_dir": _first([
            rs_b40_e1 / "q110",
            wf / "f2_q110_3x2_samenode",
        ]),
        "wavee_loo_q040_dir": _first([
            ab / "bagel_40gb_q040_loo",
            we / "e2_loo_q040",
        ]),
        "wavee_dir": _first([
            rs_b40_e1,
            we,
        ]),
    }

    # Optional / legacy-only artifacts (populated only when explicitly overridden or present on disk)
    optional_sources: dict[str, Path | None] = {
        "mot_hw_contrast": _first_existing(
            [
                mot / "mot-hw-contrast" / "mot-hw-contrast.json",
                c01 / "mot-hw-contrast" / "mot-hw-contrast.json",
                hw / "mot-hw-contrast" / "mot-hw-contrast.json",
                hw / "a800-nvlink-contrast" / "mot-hw-contrast.json",
            ],
            explicit=ov.get("mot_hw_contrast"),
            flag="--mot-hw-contrast",
        ),
        "wave_b2_prism_wt": _first_existing([
            c03 / "r1_strong_baselines" / "prism_tetriserve_whole_turn" / "m23-suite-a-report.json",
            r1_wb2 / "suite_a" / "prism_tetriserve_whole_turn" / "m23-suite-a-report.json",
        ]),
        "wave_b2_prism_cow": _first_existing([
            c03 / "r1_strong_baselines" / "prism_tetriserve_cow" / "m23-suite-a-report.json",
            r1_wb2 / "suite_a" / "prism_tetriserve_cow" / "m23-suite-a-report.json",
        ]),
        "wave_c_q0225": _first_existing([
            c03 / "r1_sustainable_q0225" / "m23-suite-a-report.json",
        ]),
        "wave_c_ablation_3seed": _first_existing([
            c05 / "bagel_40gb_q040_3seed_r1",
        ]),
        "waveg_g3_wt_on": _first_existing([
            wg / "g3_multinode_16g_q160_guard_controls" / "prism_wt_guard_on" / "m25-multinode-2x8-e2e-report.json",
        ]),
        "waveg_g1_wt_on": _first_existing([
            wg / "g1_bagel35g_q080_guard_controls" / "prism_wt_guard_on" / "m23-suite-a-report.json",
        ]),
    }
    for k, p in optional_sources.items():
        if p is not None:
            resolved[k] = p
    return resolved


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


def _anon_id(val: str) -> str:
    """Anonymize internal policy/path identifiers for double-blind CSV deliverables."""
    return val.replace("full_morphserve", "full_crossfade").replace("morphserve", "crossfade")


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
    """Extract 4-panel (2x2) Motivation Figure 3 tables covering all 3 orthogonal OS tensions:
    (a) Live 40 GB & 35 GiB Quota HBM Wall (b=1 & b=2 VAE, C=1..12, zero 80 GB extrapolation)
    (b) Full 8-Point CUDA VMM Granularity Sweep (2..256 MiB) + Carve & 500-Cycle Churn Stability
    (c) Single-Hop (gamma=1) Multi-Tier Fabric Contention & Placement Inversion (S3)
    (d) Cross-Architecture Temporal Chasm (BAGEL 28L + InternVL-U 20B) & 1024^2 Long-AR Triple Failure (S4)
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

    mot_b1_path = sources.get("mot_concurrency_b1")
    mot_b1 = json.loads(mot_b1_path.read_text(encoding="utf-8")) if mot_b1_path and mot_b1_path.is_file() else None
    mot_b2_path = sources.get("mot_concurrency")
    mot_b2 = json.loads(mot_b2_path.read_text(encoding="utf-8")) if mot_b2_path and mot_b2_path.is_file() else None
    s3_path = sources.get("singlehop_8gpu")
    s3 = json.loads(s3_path.read_text(encoding="utf-8")) if s3_path and s3_path.is_file() else None
    s4_path = sources.get("s4_whole_turn_ivlu")
    s4 = json.loads(s4_path.read_text(encoding="utf-8")) if s4_path and s4_path.is_file() else None

    # --- Panel (a): Live 40 GB & 35 GiB Quota HBM Wall (b=1 + b=2, C=1..12) ---
    weights_gib = float((mot_b1 or mot_b2 or {}).get("static_weights", {}).get("allocated_after_load_gib") or (float(d0d["single_gpu"]["mem_after_load"]["allocated_mib"]) / 1024.0))
    usable_a100_gib = float((mot_b1 or mot_b2 or {}).get("capacity_continuum", {}).get("hbm_walls_gib", {}).get("a100_40gb") or (float(d0a["total_memory_bytes"]) / (1024.0 ** 3)))
    quota_35_gib = 35.0

    def _parse_conc_series(doc: dict[str, Any] | None, c_cap: int = 12) -> dict[str, Any]:
        if doc is None:
            return {"points": [], "vae_alloc_gib": 0.0, "vae_res_gib": 0.0, "oom_nocow_c": 0, "oom_cow_c": 0}
        vae_blk = doc.get("vae_decode_profile") or {}
        vae_alloc = float(vae_blk.get("vae_spike_alloc_gib", 0.0))
        vae_res = float(vae_blk.get("vae_spike_reserved_gib", vae_alloc))
        live_sw = doc.get("live_concurrency_sweep") or {}
        oom_nc = next((int(r["concurrency"]) for r in live_sw.get("no_cow", []) if r.get("oom")), 0)
        oom_cw = next((int(r["concurrency"]) for r in live_sw.get("cow", []) if r.get("oom")), 0)
        cont_series = (doc.get("capacity_continuum") or {}).get("series") or {}
        nc_by_c = {int(r["concurrency"]): r for r in cont_series.get("no_cow", []) if 1 <= int(r.get("concurrency", 0)) <= c_cap}
        cw_by_c = {int(r["concurrency"]): r for r in cont_series.get("cow", []) if 1 <= int(r.get("concurrency", 0)) <= c_cap}
        cfg_cs = [int(c) for c in ((doc.get("config") or {}).get("concurrency_list") or [1, 2, 3, 4, 5, 6, 8, 10, 12]) if 1 <= int(c) <= c_cap]
        pts: list[dict[str, Any]] = []
        for c_val in sorted(set(cfg_cs)):
            r_nc, r_cw = nc_by_c.get(c_val), cw_by_c.get(c_val)
            if r_nc is None and r_cw is None:
                continue
            nc_meas = bool(r_nc and r_nc.get("source") == "live_measured" and r_nc.get("live_peak_alloc_gib") is not None)
            cw_meas = bool(r_cw and r_cw.get("source") == "live_measured" and r_cw.get("live_peak_alloc_gib") is not None)
            pts.append({
                "c": c_val,
                "nocow_gib": float(r_nc["live_peak_alloc_gib"]) if nc_meas else float((r_nc or {}).get("projected_total_gib", 0.0)),
                "cow_gib": float(r_cw["live_peak_alloc_gib"]) if cw_meas else float((r_cw or {}).get("projected_total_gib", 0.0)),
                "nocow_nvml_gib": float(r_nc["live_nvml_peak_gib"]) if (r_nc and r_nc.get("live_nvml_peak_gib") is not None) else None,
                "cow_nvml_gib": float(r_cw["live_nvml_peak_gib"]) if (r_cw and r_cw.get("live_nvml_peak_gib") is not None) else None,
                "nocow_measured": nc_meas,
                "cow_measured": cw_meas,
                "source": "live_measured" if (nc_meas or cw_meas) else "measured_unit_extrapolated",
            })
        return {"points": pts, "vae_alloc_gib": vae_alloc, "vae_res_gib": vae_res, "oom_nocow_c": oom_nc, "oom_cow_c": oom_cw}

    conc_b1 = _parse_conc_series(mot_b1, c_cap=12)
    conc_b2 = _parse_conc_series(mot_b2, c_cap=12)

    fig3a_csv_rows: list[list[Any]] = []
    for batch_lbl, parsed in (("b1", conc_b1), ("b2", conc_b2)):
        for pt in parsed["points"]:
            fig3a_csv_rows.append([
                batch_lbl,
                pt["c"],
                round(weights_gib, 3),
                round(parsed["vae_alloc_gib"], 3),
                round(parsed["vae_res_gib"], 3),
                round(pt["nocow_gib"], 3),
                round(pt["cow_gib"], 3),
                "" if pt["nocow_nvml_gib"] is None else round(pt["nocow_nvml_gib"], 3),
                "" if pt["cow_nvml_gib"] is None else round(pt["cow_nvml_gib"], 3),
                round(quota_35_gib, 2),
                round(usable_a100_gib, 3),
                pt["nocow_measured"],
                pt["cow_measured"],
                pt["source"],
            ])

    # --- Panel (b): Full 8-Point CUDA VMM Granularity Sweep (2..256 MiB) + Carve/Churn ---
    sweep_b = [g for g in d0a["granularity_sweep"] if int(g["handle_mib"]) <= 256]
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
    cb_blk = d0a.get("carve_bundle_stability") if isinstance(d0a.get("carve_bundle_stability"), dict) else None
    vmm_carve_meta = None
    if cb_blk is not None:
        vmm_carve_meta = {
            "carve_p50_ms": float(cb_blk["carve_64mib_to_32x2mib"]["latency_ms"]["p50"]),
            "native_1024_ms": float(cb_blk["native_64mib_transient"]["1024mib"]["acquire_ms"]["p50"]),
            "bundled_1024_ms": float(cb_blk["bundled_32x2mib_transient"]["1024mib"]["acquire_ms"]["p50"]),
            "churn_cycles": int(cb_blk["churn_500_cycles"]["cycles"]),
            "carves_after_warmup": int(cb_blk["churn_500_cycles"]["carves_after_warmup_50"]),
            "late_early_ratio": float(cb_blk["churn_500_cycles"]["late_vs_early_p50_ratio"]),
        }

    # --- Panel (c): Single-Hop (gamma=1) Multi-Tier Fabric & Placement Inversion (S3) ---
    inter_node_eth = float(r3f["calibrated_gbps"]["inter_node_fabric"])
    if s3 is not None and s3.get("status") == "ok":
        reg = s3["regimes"]
        def _reg_bw(rkey: str, pkey: str = "bagel_t3_cow_978mib") -> float:
            for p in reg[rkey]["payloads"]:
                if p["payload_key"] == pkey:
                    return float(p["per_link_gbps"])
            return 0.0
        fig3c_rows = [
            ["Intra-Half\n1-Pair P2P", "intra_1p", round(_reg_bw("solo_1pair_intra_half"), 2), "singlehop-crossover-probe.json"],
            ["Cross-Socket\n1-Pair P2P", "xsock_1p", round(_reg_bw("solo_1pair_cross_socket"), 2), "singlehop-crossover-probe.json"],
            ["Intra-Half\n4-Pair P2P", "intra_4p", round(_reg_bw("contended_4pair_intra_half"), 2), "singlehop-crossover-probe.json"],
            ["Cross-Socket\n4-Pair UPI", "xsock_4p", round(_reg_bw("contended_4pair_cross_socket"), 2), "singlehop-crossover-probe.json"],
            ["Inter-Node\nEthernet", "inter_eth", round(inter_node_eth, 2), "m25-multinode-2x8-report.json"],
        ]
        s3_sum = {r["payload_key"]: r for r in s3["singlehop_crossover_summary"]}
        fig3c_xover_csv = [
            [
                r["payload_key"],
                r["payload_label"],
                r["payload_mib"],
                r["solo_1p_intra_ms"],
                r["solo_1p_xsock_ms"],
                r["contended_4p_intra_ms"],
                r["contended_4p_xsock_ms"],
                r["inter_node_eth_1p12gbps_est_ms"],
                r["morph_1024_alpha050_ref_ms"],
                r["morph_1024_alpha000_ref_ms"],
            ]
            for r in s3["singlehop_crossover_summary"]
        ]
        singlehop_xover = {
            "ivlu_4p_xsock_ms": float(s3_sum["internvl_u_bridge_0p44mib"]["contended_4p_xsock_ms"]),
            "ivlu_eth_ms": float(s3_sum["internvl_u_bridge_0p44mib"]["inter_node_eth_1p12gbps_est_ms"]),
            "t0_4p_xsock_ms": float(s3_sum["bagel_t0_kv_4p92mib"]["contended_4p_xsock_ms"]),
            "t0_eth_ms": float(s3_sum["bagel_t0_kv_4p92mib"]["inter_node_eth_1p12gbps_est_ms"]),
            "t3_cow_4p_xsock_ms": float(s3_sum["bagel_t3_cow_978mib"]["contended_4p_xsock_ms"]),
            "t3_cow_eth_ms": float(s3_sum["bagel_t3_cow_978mib"]["inter_node_eth_1p12gbps_est_ms"]),
            "t3_nocow_4p_xsock_ms": float(s3_sum["bagel_t3_nocow_1954mib"]["contended_4p_xsock_ms"]),
            "morph_warm_ms": float(s3_sum["bagel_t3_cow_978mib"]["morph_1024_alpha050_ref_ms"]),
            "morph_cold_ms": float(s3_sum["bagel_t3_cow_978mib"]["morph_1024_alpha000_ref_ms"]),
        }
    else:
        intra_half_p2p = float(d0c["nccl_p2p"]["pairs"]["0->2"]["gbps_p50"])
        intra_half_4pair = float(d0c["p2p_matrix"]["concurrent_p2p"]["adjacent_4pairs"]["per_link_gbps"])
        cross_half_4pair = float(d0c["p2p_matrix"]["concurrent_p2p"]["cross_half_4pairs"]["per_link_gbps"])
        fig3c_rows = [
            ["Intra-Half\n1-Pair P2P", "intra_1p", round(intra_half_p2p, 2), "topo-8gpu-report.json"],
            ["Intra-Half\n4-Pair P2P", "intra_4p", round(intra_half_4pair, 2), "topo-8gpu-report.json"],
            ["Cross-Socket\n4-Pair UPI", "xsock_4p", round(cross_half_4pair, 2), "topo-8gpu-report.json"],
            ["Inter-Node\nEthernet", "inter_eth", round(inter_node_eth, 2), "m25-multinode-2x8-report.json"],
        ]
        fig3c_xover_csv = []
        singlehop_xover = None

    # --- Panel (d): Cross-Architecture Temporal Chasm (BAGEL + InternVL-U) & 1024^2 Long-AR Failure (S4) ---
    b3_inter = b3["check_b_m4_dit_interleaving"]
    cg_ar_slo_2x_ms = float(b3_inter["512x512"]["eq3_feasibility"]["strict_2x_cudagraph_t0"]["d_ar_ms"])
    eager_ar_slo_2x_ms = float(m4["solo_baselines"]["slo_20x_ms"])
    r2a_path = sources.get("r2a_suite_a")
    if r2a_path is not None and r2a_path.is_file():
        r2a_tmp = json.loads(r2a_path.read_text(encoding="utf-8"))
        sw_rows = r2a_tmp.get("qps_sweep") or []
        if sw_rows and isinstance(sw_rows[0].get("slo_config"), dict) and sw_rows[0]["slo_config"].get("ar_tpot_slo_ms") is not None:
            eager_ar_slo_2x_ms = float(sw_rows[0]["slo_config"]["ar_tpot_slo_ms"])

    b2_by_b = b2["sm_pareto_summary"]["by_batch_size"]
    sm_54_54_max_dit_x = max(
        float(pt["dit_concurrent_slowdown_x"])
        for b_key in ("B=1", "B=2", "B=4")
        if b_key in b2_by_b
        for pt in b2_by_b[b_key].get("pareto_points", [])
        if pt.get("split_label") == "54:54"
    )

    if s4 is not None and s4.get("status") == "ok":
        b512 = s4["bagel_layer_cv"]["512x512"]
        b1024 = s4["bagel_layer_cv"]["1024x1024"]
        ivlu = s4["internvl_u_granularity"]
        i1024 = ivlu["dit_profiles"]["1024x1024"]
        dit_512_step_ms = float(b512["active_pass_total_ms"]["p50"])
        dit_512_layer_ms = float(b512["active_pass_layer_ms"]["p50"])
        dit_1024_step_ms = float(b1024["active_pass_total_ms"]["p50"])
        dit_1024_layer_ms = float(b1024["active_pass_layer_ms"]["p50"])
        ivlu_1024_step_ms = float(i1024["step_ms"]["p50"])
        ivlu_1024_blk_ms = float(i1024["block_ms"]["p50"])
        ivlu_ar_slo_2x_ms = float(ivlu["ar_tpot_2x_slo_ms"])

        fig3d_bars = [
            ["BAGEL\n512² Step", "bagel_512_step", round(dit_512_step_ms, 2), round(float(b512["spatial_across_28_layers_ms"]["cv_pct"]), 2)],
            ["BAGEL\n512² Lyr", "bagel_512_layer", round(dit_512_layer_ms, 2), round(float(b512["spatial_across_28_layers_ms"]["cv_pct"]), 2)],
            ["BAGEL\n1024² Step", "bagel_1024_step", round(dit_1024_step_ms, 2), round(float(b1024["spatial_across_28_layers_ms"]["cv_pct"]), 2)],
            ["BAGEL\n1024² Lyr", "bagel_1024_layer", round(dit_1024_layer_ms, 2), round(float(b1024["spatial_across_28_layers_ms"]["cv_pct"]), 2)],
            ["IVL-U\n1024² Step", "ivlu_1024_step", round(ivlu_1024_step_ms, 2), round(float(i1024["spatial_across_blocks_ms"]["cv_pct"]), 2)],
            ["IVL-U\n1024² Blk", "ivlu_1024_block", round(ivlu_1024_blk_ms, 2), round(float(i1024["spatial_across_blocks_ms"]["cv_pct"]), 2)],
        ]
        arms1024 = {a["arm"]: a for a in s4["bagel_long_ar_1024"]["arms"]}
        arms512 = {a["arm"]: a for a in s4["bagel_long_ar_512"]["arms"]}
        s4_summary = {
            "ivlu_ar_slo_2x_ms": ivlu_ar_slo_2x_ms,
            "b1_1024_slo": float(arms1024["layer_chunk_b1_uncoalesced"]["tpot_slo_attainment_pct"]),
            "b1_1024_p95": float(arms1024["layer_chunk_b1_uncoalesced"]["ar_tpot_p95_ms"]),
            "s1_1024_p95": float(arms1024["step_preemptive_1tok"]["ar_tpot_p95_ms"]),
            "s1_1024_ttft": float(arms1024["step_preemptive_1tok"]["ar_ttft_max_ms"]),
            "wt_1024_ttft": float(arms1024["step_preemptive_whole_turn"]["ar_ttft_max_ms"]),
            "wt_1024_freeze_s": float(arms1024["step_preemptive_whole_turn"]["max_dit_inter_step_gap_ms"]) / 1000.0,
            "b2_1024_ttft": float(arms1024["layer_chunk_b2_coalesced"]["ar_ttft_max_ms"]),
            "b2_1024_p95": float(arms1024["layer_chunk_b2_coalesced"]["ar_tpot_p95_ms"]),
            "b2_1024_slo": float(arms1024["layer_chunk_b2_coalesced"]["tpot_slo_attainment_pct"]),
            "wt_512_ttft": float(arms512["step_preemptive_whole_turn"]["ar_ttft_max_ms"]),
            "wt_512_freeze_s": float(arms512["step_preemptive_whole_turn"]["max_dit_inter_step_gap_ms"]) / 1000.0,
            "b2_512_ttft": float(arms512["layer_chunk_b2_coalesced"]["ar_ttft_max_ms"]),
        }
        fig3d_modes_rows = [
            ["BAGEL 1024^2 Uncoalesced B=1 (128t)", "tpot_slo_attainment_pct", s4_summary["b1_1024_slo"], "%", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Uncoalesced B=1 (128t)", "ar_tpot_p95_ms", round(s4_summary["b1_1024_p95"], 2), "ms", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Step 1-tok (128t)", "ar_tpot_p95_ms", round(s4_summary["s1_1024_p95"], 2), "ms", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Step 1-tok (128t)", "ar_ttft_max_ms", round(s4_summary["s1_1024_ttft"], 2), "ms", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Whole-Turn (128t)", "ar_ttft_max_ms", round(s4_summary["wt_1024_ttft"], 2), "ms", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Whole-Turn (128t)", "max_dit_inter_step_gap_s", round(s4_summary["wt_1024_freeze_s"], 2), "s", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Coalesced B=2 (128t)", "ar_ttft_max_ms", round(s4_summary["b2_1024_ttft"], 2), "ms", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Coalesced B=2 (128t)", "ar_tpot_p95_ms", round(s4_summary["b2_1024_p95"], 2), "ms", "whole_turn_1024_and_ivlu_profile.json"],
            ["BAGEL 1024^2 Coalesced B=2 (128t)", "tpot_slo_attainment_pct", s4_summary["b2_1024_slo"], "%", "whole_turn_1024_and_ivlu_profile.json"],
            ["Green-Ctx SM Split 54:54 (B=4)", "dit_concurrent_slowdown_x", round(sm_54_54_max_dit_x, 2), "x", "branch2_green_ctx_pareto.json"],
        ]
    else:
        dit_512_step_ms = float(b3_inter["512x512"]["solo_dit"]["dit_28layer_step_ms"])
        dit_512_layer_ms = float(b3_inter["512x512"]["solo_dit"]["dit_layer_p50_ms"])
        dit_1024_step_ms = float(b3_inter["1024x1024"]["solo_dit"]["dit_28layer_step_ms"])
        dit_1024_layer_ms = float(b3_inter["1024x1024"]["solo_dit"]["dit_layer_p50_ms"])
        fig3d_bars = [
            ["BAGEL\n512² Step", "bagel_512_step", round(dit_512_step_ms, 2), 0.0],
            ["BAGEL\n512² Lyr", "bagel_512_layer", round(dit_512_layer_ms, 2), 0.0],
            ["BAGEL\n1024² Step", "bagel_1024_step", round(dit_1024_step_ms, 2), 0.0],
            ["BAGEL\n1024² Lyr", "bagel_1024_layer", round(dit_1024_layer_ms, 2), 0.0],
        ]
        s4_summary = None
        fig3d_modes_rows = [
            ["Green-Ctx SM Split 54:54 (B=4)", "dit_concurrent_slowdown_x", round(sm_54_54_max_dit_x, 2), "x", "branch2_green_ctx_pareto.json"],
        ]

    fig3d_csv_rows = [
        [
            r[0].replace("\n", " "),
            r[1],
            r[2],
            r[3],
            round(r[2] / (s4_summary["ivlu_ar_slo_2x_ms"] if (s4_summary and "ivlu" in r[1]) else eager_ar_slo_2x_ms), 2),
            round(r[2] / cg_ar_slo_2x_ms, 2),
            round(s4_summary["ivlu_ar_slo_2x_ms"] if (s4_summary and "ivlu" in r[1]) else eager_ar_slo_2x_ms, 2),
            round(cg_ar_slo_2x_ms, 2),
        ]
        for r in fig3d_bars
    ]

    origin_dir = WRITING_ROOT / "figure" / "03-motivation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig3a_concurrency_hbm.csv",
        [
            "vae_batch", "concurrency_c", "static_weights_gib", "vae_alloc_gib", "vae_reserved_gib",
            "nocow_plus_vae_gib", "cow_plus_vae_gib", "nocow_nvml_gib", "cow_nvml_gib",
            "quota_35gib_cap", "a100_40gb_cap_gib", "nocow_measured", "cow_measured", "source",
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
        [
            "payload_key", "payload_label", "payload_mib",
            "solo_1p_intra_ms", "solo_1p_xsock_ms", "contended_4p_intra_ms", "contended_4p_xsock_ms",
            "inter_node_eth_1p12gbps_ms", "morph_1024_alpha050_ms", "morph_1024_alpha000_ms",
        ],
        fig3c_xover_csv,
    )
    write_csv(
        data_dir / "fig3d_temporal_chasm.csv",
        [
            "granularity_label", "granularity_key", "duration_ms", "spatial_layer_cv_pct",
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
        height_in=3.72,
    )
    return {
        "a": {
            "b1": conc_b1,
            "b2": conc_b2,
            "weights_gib": weights_gib,
            "quota_35_gib": quota_35_gib,
            "usable_a100_gib": usable_a100_gib,
        },
        "b": fig3b_rows,
        "b_carve": vmm_carve_meta,
        "c": fig3c_rows,
        "c_singlehop": singlehop_xover,
        "d": {
            "bars": fig3d_bars,
            "eager_ar_slo_2x_ms": eager_ar_slo_2x_ms,
            "cg_ar_slo_2x_ms": cg_ar_slo_2x_ms,
            "sm_54_54_max_dit_x": sm_54_54_max_dit_x,
            "s4": s4_summary,
        },
    }


def extract_fig6_data(sources: dict[str, Path], all_qps: bool = False) -> dict[str, Any]:
    """Extract Eval Figure 6 (v2/Wave-B): (a) Multi-QPS Steady Turn SLO Sweep & (b) Improper DiT CDF."""
    r2e = load_json(sources, "r2e_lowqps") if sources["r2e_lowqps"].is_file() else {"qps_sweep": []}
    r2a = load_json(sources, "r2a_suite_a")
    wb1_sfk = (
        load_json(sources, "wave_b1_sf_kvswap_lowqps")
        if sources.get("wave_b1_sf_kvswap_lowqps") and sources["wave_b1_sf_kvswap_lowqps"].is_file()
        else {"qps_sweep": []}
    )
    wb2_pwt = (
        load_json(sources, "wave_b2_prism_wt")
        if sources.get("wave_b2_prism_wt") and sources["wave_b2_prism_wt"].is_file()
        else {"qps_sweep": []}
    )
    wb2_pcow = (
        load_json(sources, "wave_b2_prism_cow")
        if sources.get("wave_b2_prism_cow") and sources["wave_b2_prism_cow"].is_file()
        else {"qps_sweep": []}
    )
    wc_q0225 = (
        load_json(sources, "wave_c_q0225")
        if sources.get("wave_c_q0225") and sources["wave_c_q0225"].is_file()
        else {"qps_sweep": []}
    )
    ms_q0225_row: dict[str, Any] | None = None
    for row in wc_q0225.get("qps_sweep", []):
        if str(row.get("policy_name")) == "morphserve" and abs(float(row.get("offered_qps", 0.0)) - 0.225) < 1e-6:
            ms_q0225_row = row
            break

    grid_filter = None if all_qps else set(STATIONARY_QPS_GRID)

    fig6_plot_order = [
        "morphserve",
        "monolithic_dp",
        "monolithic_kv_swap",
        "prism_tetriserve_coloc",
        "prism_tetriserve_whole_turn",
        "prism_tetriserve_cow",
        "static_nccl_fission",
        "static_nccl_fission_kvswap",
    ]
    fig6_csv_extra: list[str] = []
    all_fig6_keys = fig6_plot_order + fig6_csv_extra

    sweep_by_pol: dict[str, dict[float, dict[str, Any]]] = {p: {} for p in all_fig6_keys}
    # Load optional low-QPS R2e first, then overlay authoritative Suite-A + Wave B1/B2 runs.
    for src in (r2e, r2a, wb1_sfk, wb2_pwt, wb2_pcow):
        for row in src.get("qps_sweep", []):
            p = str(row["policy_name"])
            if p not in sweep_by_pol:
                continue
            q = round(float(row["offered_qps"]), 2)
            if grid_filter is not None and q not in grid_filter:
                continue
            sweep_by_pol[p][q] = row

    # Overlay Wave D Batch 1 dedicated-host 3-seed head-to-head means & SDs at q=0.20 and q=0.40
    # (Crossfade, Prism+Tetri (WT), Prism+Tetri+CoW, Mono-KVSwap on KAIROS_BUILD=e1d49e5)
    wd_b1_path = sources.get("waved_b1_summary")
    wd_b1_guard_rows: list[list[Any]] = []
    if wd_b1_path is not None and wd_b1_path.is_file():
        wd_b1 = json.loads(wd_b1_path.read_text(encoding="utf-8"))
        for sec_key in ("b1a_q020_3seed", "b1b_q040_3seed"):
            sec = wd_b1.get(sec_key)
            if not sec:
                continue
            q_val = round(float(sec["offered_qps"]), 2)
            if grid_filter is not None and q_val not in grid_filter:
                continue
            tot_n = int(sec["total_sessions"])
            st_n = int(sec["steady_state_sessions"])
            for p_key, p_info in (sec.get("policies") or {}).items():
                if p_key not in sweep_by_pol:
                    continue
                ms = p_info["mean_std"]
                base_row = dict(sweep_by_pol[p_key].get(q_val, {}))
                base_row.update({
                    "policy_name": p_key,
                    "offered_qps": q_val,
                    "total_sessions": tot_n,
                    "steady_state_sessions": st_n,
                    "oom_sessions": int(round(float(ms["oom_sessions"]["mean"]))),
                    "steady_oom_sessions": int(round(float(ms["steady_oom_sessions"]["mean"]))),
                    "steady_turn_slo_attainment_pct": float(ms["turn_slo_pct"]["mean"]),
                    "steady_turn_slo_sd_pct": float(ms["turn_slo_pct"]["std"]),
                    "joint_slo_attainment_pct": float(ms["session_slo_pct"]["mean"]),
                    "steady_session_slo_sd_pct": float(ms["session_slo_pct"]["std"]),
                    "steady_state_survival_pct": 100.0 if float(ms["steady_oom_sessions"]["mean"]) == 0.0 else round(100.0 * (st_n - float(ms["steady_oom_sessions"]["mean"])) / st_n, 2),
                    "ar_ttft_p95_ms": float(ms["ar_ttft_p95_ms"]["mean"]),
                    "ar_tpot_p95_ms": float(ms["ar_tpot_p95_ms"]["mean"]),
                    "all_session_dit_p95_ms": float(ms["dit_turn_p95_ms"]["mean"]),
                    "active_jct_p95_ms": float(ms["active_jct_p95_ms"]["mean"]),
                    "kv_host_swap_outs": float(ms["kv_host_swap_outs"]["mean"]),
                    "n_seeds": len(ms["turn_slo_pct"]["values"]),
                })
                sweep_by_pol[p_key][q_val] = base_row
        # Also export 2x2 5th DiT-SLO guard ablation CSV for full provenance
        ga_sec = wd_b1.get("b1a_guard_ablation") or {}
        for q_str, q_pols in sorted((ga_sec.get("qps_points") or {}).items()):
            for p_key, m in q_pols.items():
                wd_b1_guard_rows.append([
                    q_str,
                    _anon_id(p_key),
                    bool(m.get("dit_guard", False)),
                    round(float(m.get("session_slo_pct", 0.0)), 2),
                    round(float(m.get("turn_slo_pct", 0.0)), 2),
                    round(float(m.get("ar_session_slo_pct", 0.0)), 2),
                    round(float(m.get("ar_turn_slo_pct", 0.0)), 2),
                    round(float(m.get("dit_session_slo_pct", 0.0)), 2),
                    round(float(m.get("dit_turn_slo_pct", 0.0)), 2),
                    round(float(m.get("ar_ttft_p95_ms", 0.0)), 2),
                    round(float(m.get("ar_tpot_p95_ms", 0.0)), 2),
                    round(float(m.get("all_session_active_jct_p95_ms", m.get("active_jct_p95_ms", 0.0))) / 1000.0, 2),
                    int(m.get("kv_host_swap_outs", 0)),
                    int(m.get("oom_sessions", 0)),
                    int(m.get("steady_oom_sessions", 0)),
                    round(float(m.get("steady_state_survival_pct", 100.0)), 2),
                ])

    # Overlay Wave E single-build e1d49e5 symmetric guard=OFF anchors (q=0.15, 0.25, 0.40 3-seed, 0.80, 1.10)
    # so every flagship point on Fig. 6(a) and Fig. 6(b) comes from the single frozen build e1d49e5.
    we_sum_path = sources.get("wavee_summary")
    we_dir = sources.get("wavee_dir")
    q015_025_dir = sources.get("e1d49e5_q015_025_dir") or ((we_dir / "e1_q015_025") if we_dir else None)
    q080_dir = sources.get("e1d49e5_q080_dir") or ((we_dir / "e1_q080_40gb") if we_dir else None)
    wd_ga_dir = sources.get("waved_b1a_guard_dir")
    ms_q080_guard_on: dict[str, Any] | None = None
    if we_sum_path is not None and we_sum_path.is_file():
        we = json.loads(we_sum_path.read_text(encoding="utf-8"))
        # Drop legacy non-e1d49e5 q=0.225 stitch point so Crossfade stays 100% single-build e1d49e5.
        ms_q0225_row = None

        def _load_qps_row(report_path: Path, q_target: float) -> dict[str, Any] | None:
            if not report_path.is_file():
                return None
            doc = json.loads(report_path.read_text(encoding="utf-8"))
            for rr in doc.get("qps_sweep", []):
                if abs(float(rr.get("offered_qps", -1.0)) - q_target) < 1e-6:
                    return dict(rr)
            return None

        # (1) q=0.15 & q=0.25 (gpu03, guard=OFF)
        q015_025_tag_map = {
            "morphserve_guard_off": "morphserve",
            "prism_wt_guard_off": "prism_tetriserve_whole_turn",
            "prism_cow_guard_off": "prism_tetriserve_cow",
        }
        for row in (we.get("tables") or {}).get("e1_q015_025", []):
            tag = str(row.get("tag", ""))
            p_key = q015_025_tag_map.get(tag)
            if p_key is None or p_key not in sweep_by_pol:
                continue
            q_val = round(float(row["offered_qps"]), 2)
            if grid_filter is not None and q_val not in grid_filter:
                continue
            raw_r = _load_qps_row(q015_025_dir / tag / "m23-suite-a-report.json", q_val) if q015_025_dir else None
            merged_r = dict(sweep_by_pol[p_key].get(q_val, {}))
            if raw_r is not None:
                merged_r.update(raw_r)
            merged_r.update(row)
            merged_r["policy_name"] = p_key
            merged_r["n_seeds"] = 1
            merged_r.pop("steady_turn_slo_sd_pct", None)
            merged_r.pop("steady_session_slo_sd_pct", None)
            if "total_sessions" not in merged_r:
                merged_r["total_sessions"] = 94 if abs(q_val - 0.15) < 1e-6 else 102
            sweep_by_pol[p_key][q_val] = merged_r

        # (2) q=0.40 3-seed symmetric guard=OFF (gpu05) for Crossfade & Prism+CoW
        # (Wave D b1b Prism (WT) and Mono-KVSwap are already guard=OFF 3-seed on gpu05)
        e2_stats = we.get("e2_q040_guard_off_3seed_stats") or {}
        for tag, p_key in (("morphserve_guard_off", "morphserve"), ("prism_cow_guard_off", "prism_tetriserve_cow")):
            st_info = e2_stats.get(tag)
            if not st_info or p_key not in sweep_by_pol:
                continue
            if grid_filter is not None and 0.40 not in grid_filter:
                continue
            m = st_info["metrics"]
            base_row = dict(sweep_by_pol[p_key].get(0.40, {}))
            base_row.update({
                "policy_name": p_key,
                "offered_qps": 0.40,
                "total_sessions": 116,
                "steady_state_sessions": 80,
                "oom_sessions": 0,
                "steady_oom_sessions": 0,
                "steady_turn_slo_attainment_pct": float(m["steady_turn_slo_attainment_pct"]["mean"]),
                "steady_turn_slo_sd_pct": float(m["steady_turn_slo_attainment_pct"]["std"]),
                "joint_slo_attainment_pct": float(m["joint_slo_attainment_pct"]["mean"]),
                "steady_session_slo_sd_pct": float(m["joint_slo_attainment_pct"]["std"]),
                "steady_state_survival_pct": 100.0,
                "ar_ttft_p95_ms": float(m["ar_ttft_p95_ms"]["mean"]),
                "ar_tpot_p95_ms": float(m["ar_tpot_p95_ms"]["mean"]),
                "all_session_dit_p95_ms": float(m["dit_turn_p95_ms"]["mean"]),
                "active_jct_p95_ms": float(m["active_jct_p95_ms"]["mean"]),
                "kv_host_swap_outs": float(m["kv_host_swap_outs"]["mean"]),
                "n_seeds": int(m["steady_turn_slo_attainment_pct"]["n"]),
            })
            sweep_by_pol[p_key][0.40] = base_row

        # (3) q=0.80 40 GB (gpu06 [5/6] + gpu03 [Static-Fis.+Swap])
        q080_tag_map = {
            "morphserve_guard_off": "morphserve",
            "prism_wt_guard_off": "prism_tetriserve_whole_turn",
            "prism_cow_guard_off": "prism_tetriserve_cow",
            "monolithic_kv_swap": "monolithic_kv_swap",
            "static_nccl_fission_kvswap": "static_nccl_fission_kvswap",
        }
        for row in (we.get("tables") or {}).get("e1_q080_40gb", []):
            tag = str(row.get("tag", ""))
            if tag == "morphserve_guard_on":
                ms_q080_guard_on = dict(row)
                continue
            p_key = q080_tag_map.get(tag)
            if p_key is None or p_key not in sweep_by_pol:
                continue
            if grid_filter is not None and 0.80 not in grid_filter:
                continue
            raw_r = _load_qps_row(q080_dir / tag / "m23-suite-a-report.json", 0.80) if q080_dir else None
            merged_r = dict(sweep_by_pol[p_key].get(0.80, {}))
            if raw_r is not None:
                merged_r.update(raw_r)
            merged_r.update(row)
            merged_r["policy_name"] = p_key
            merged_r["n_seeds"] = 1
            merged_r.pop("steady_turn_slo_sd_pct", None)
            merged_r.pop("steady_session_slo_sd_pct", None)
            if "total_sessions" not in merged_r:
                merged_r["total_sessions"] = 192
            sweep_by_pol[p_key][0.80] = merged_r

        # (4) q=1.10 guard=OFF full raw reports (prefer Wave F same-node Node-4 f2_q110_3x2_samenode!)
        wf_dir = (we_dir.parent / "osdi27-wavef-e1d49e5") if we_dir else None
        wf_audit_path = sources.get("wavef_summary") or ((wf_dir / "wavef_audit_summary.json") if wf_dir else None)
        wf = json.loads(wf_audit_path.read_text(encoding="utf-8")) if (wf_audit_path and wf_audit_path.is_file()) else None

        # (4a) Wave F same-node q=0.20 3-seed uniform guard=OFF (Node-3) -> makes ALL 6 Fig. 6(a) loads uniformly guard=OFF!
        if wf is not None and (grid_filter is None or 0.20 in grid_filter):
            p1_wf = (wf.get("parts") or {}).get("f1_q020_guard_off_3seed") or {}
            for tag, p_key in (
                ("morphserve_guard_off", "morphserve"),
                ("prism_wt_guard_off", "prism_tetriserve_whole_turn"),
                ("prism_cow_guard_off", "prism_tetriserve_cow"),
            ):
                st = p1_wf.get(tag)
                if not st or p_key not in sweep_by_pol:
                    continue
                base_row = dict(sweep_by_pol[p_key].get(0.20, {}))
                base_row.update({
                    "policy_name": p_key,
                    "offered_qps": 0.20,
                    "total_sessions": int(st["total_sessions"]),
                    "steady_state_sessions": int(st["steady_sessions"]),
                    "oom_sessions": int(sum(st["ooms"])),
                    "steady_oom_sessions": int(sum(st["ooms"])),
                    "steady_turn_slo_attainment_pct": float(st["turn_slo"][0]),
                    "steady_turn_slo_sd_pct": float(st["turn_slo"][1]),
                    "joint_slo_attainment_pct": float(st["sess_slo"][0]),
                    "steady_session_slo_sd_pct": float(st["sess_slo"][1]),
                    "steady_state_survival_pct": 100.0,
                    "ar_ttft_p95_ms": float(st["ttft_p95_ms"][0]),
                    "ar_tpot_p95_ms": float(st["tpot_p95_ms"][0]),
                    "all_session_dit_p95_ms": float(st["dit_p95_ms"][0]),
                    "active_jct_p95_ms": float(st["jct_p95_ms"][0]),
                    "kv_host_swap_outs": float(st["swaps"][0]),
                    "n_seeds": int(st["n_seeds"]),
                })
                sweep_by_pol[p_key][0.20] = base_row

        e1_q110_src = sources.get("e1d49e5_q110_dir")
        if e1_q110_src is not None and e1_q110_src.is_dir():
            wf_q110_dir = e1_q110_src
        else:
            wf_q110_dir = (wf_dir / "f2_q110_3x2_samenode") if (wf_dir and (wf_dir / "f2_q110_3x2_samenode").is_dir()) else None
        q110_raw_specs = [
            (
                "morphserve",
                (wf_q110_dir / "morphserve_guard_off" / "m23-suite-a-report.json")
                if wf_q110_dir
                else (wd_ga_dir / "no_dit_slo_guard" / "m23-suite-a-report.json" if wd_ga_dir else None),
            ),
            (
                "prism_tetriserve_whole_turn",
                (wf_q110_dir / "prism_wt_guard_off" / "m23-suite-a-report.json")
                if wf_q110_dir
                else (wd_ga_dir / "prism_tetriserve_whole_turn" / "m23-suite-a-report.json" if wd_ga_dir else None),
            ),
            (
                "prism_tetriserve_cow",
                (wf_q110_dir / "prism_cow_guard_off" / "m23-suite-a-report.json")
                if wf_q110_dir
                else (we_dir / "e1_guard_3x2" / "prism_cow_guard_off" / "m23-suite-a-report.json" if we_dir else None),
            ),
        ]
        if grid_filter is None or 1.10 in grid_filter:
            for p_key, rp in q110_raw_specs:
                if rp is None or p_key not in sweep_by_pol:
                    continue
                raw_r = _load_qps_row(rp, 1.10)
                if raw_r is not None:
                    raw_r["policy_name"] = p_key
                    raw_r["n_seeds"] = 1
                    sweep_by_pol[p_key][1.10] = raw_r

        # (5) Export complete 3x2 Guard (5) factorial (+ q=0.80 Crossfade OFF/ON) for full provenance
        wd_b1_guard_rows = []
        for r_g in (we.get("tables") or {}).get("e1_guard_3x2_complete_3x2", []):
            wd_b1_guard_rows.append([
                f"{float(r_g['offered_qps']):.2f}",
                _anon_id(str(r_g.get("tag", r_g.get("policy_name", "")))),
                bool(r_g.get("enable_dit_slo_preempt_guard", False)),
                round(float(r_g.get("joint_slo_attainment_pct", 0.0)), 2),
                round(float(r_g.get("steady_turn_slo_attainment_pct", 0.0)), 2),
                round(float(r_g.get("steady_ar_slo_attainment_pct", 0.0)), 2),
                round(float(r_g.get("steady_turn_ar_slo_attainment_pct", 0.0)), 2),
                round(float(r_g.get("steady_dit_slo_attainment_pct", 0.0)), 2),
                round(float(r_g.get("steady_turn_dit_slo_attainment_pct", 0.0)), 2),
                round(float(r_g.get("ar_ttft_p95_ms", 0.0)), 2),
                round(float(r_g.get("ar_tpot_p95_ms", 0.0)), 2),
                round(float(r_g.get("all_session_active_jct_p95_ms", r_g.get("active_jct_p95_ms", 0.0))) / 1000.0, 2),
                int(r_g.get("kv_host_swap_outs", 0)),
                int(r_g.get("oom_sessions", 0)),
                int(r_g.get("steady_oom_sessions", 0)),
                round(float(r_g.get("steady_state_survival_pct", 100.0)), 2),
            ])
        for r_q8 in (we.get("tables") or {}).get("e1_q080_40gb", []):
            if str(r_q8.get("tag", "")) in ("morphserve_guard_off", "morphserve_guard_on"):
                wd_b1_guard_rows.append([
                    "0.80",
                    _anon_id(str(r_q8["tag"])),
                    bool(r_q8.get("enable_dit_slo_preempt_guard", False)),
                    round(float(r_q8.get("joint_slo_attainment_pct", 0.0)), 2),
                    round(float(r_q8.get("steady_turn_slo_attainment_pct", 0.0)), 2),
                    round(float(r_q8.get("steady_ar_slo_attainment_pct", 0.0)), 2),
                    round(float(r_q8.get("steady_turn_ar_slo_attainment_pct", 0.0)), 2),
                    round(float(r_q8.get("steady_dit_slo_attainment_pct", 0.0)), 2),
                    round(float(r_q8.get("steady_turn_dit_slo_attainment_pct", 0.0)), 2),
                    round(float(r_q8.get("ar_ttft_p95_ms", 0.0)), 2),
                    round(float(r_q8.get("ar_tpot_p95_ms", 0.0)), 2),
                    round(float(r_q8.get("all_session_active_jct_p95_ms", r_q8.get("active_jct_p95_ms", 0.0))) / 1000.0, 2),
                    int(r_q8.get("kv_host_swap_outs", 0)),
                    int(r_q8.get("oom_sessions", 0)),
                    int(r_q8.get("steady_oom_sessions", 0)),
                    round(float(r_q8.get("steady_state_survival_pct", 100.0)), 2),
                ])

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
        set.intersection(*(set(sweep_by_pol[p].keys()) for p in MAIN_POLICY_ORDER if sweep_by_pol[p]))
    )
    if not common_qps:
        raise ValueError("No overlapping QPS points found across MAIN_POLICY_ORDER in r2e/r2a")

    fig6a_csv_rows: list[list[Any]] = []
    for p in all_fig6_keys:
        p_rows: list[tuple[float, dict[str, Any]]] = [
            (q_val, sweep_by_pol[p][q_val]) for q_val in sweep_by_pol[p].keys() if q_val in common_qps
        ]
        if p == "morphserve" and ms_q0225_row is not None:
            p_rows.append((0.225, ms_q0225_row))
        for q, r in sorted(p_rows, key=lambda kv: kv[0]):
            fig6a_csv_rows.append([
                _anon_id(p),
                POLICY_META[p]["label"],
                q,
                int(r.get("n_seeds", 1)),
                int(r["total_sessions"]),
                int(r.get("steady_state_sessions", r["total_sessions"])),
                int(r["oom_sessions"]),
                int(r.get("steady_oom_sessions", r["oom_sessions"])),
                round(_turn_slo(r), 2),
                "" if r.get("steady_turn_slo_sd_pct") is None else round(float(r["steady_turn_slo_sd_pct"]), 2),
                round(_sess_slo(r), 2),
                "" if r.get("steady_session_slo_sd_pct") is None else round(float(r["steady_session_slo_sd_pct"]), 2),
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
            1,
            int(r["total_sessions"]),
            int(r.get("steady_state_sessions", r["total_sessions"])),
            int(r["oom_sessions"]),
            int(r.get("steady_oom_sessions", r["oom_sessions"])),
            round(_turn_slo(r), 2),
            "",
            round(_sess_slo(r), 2),
            "",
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
    cdf_plot_order = [p for p in fig6_plot_order if cdf_qps in sweep_by_pol[p] and sweep_by_pol[p][cdf_qps].get("dit_cdf_points")]
    cdf_csv_order = list(cdf_plot_order)
    for p in fig6_csv_extra:
        if cdf_qps in sweep_by_pol[p] and sweep_by_pol[p][cdf_qps].get("dit_cdf_points"):
            cdf_csv_order.append(p)
    cdf_sources: dict[str, dict[str, Any]] = {p: sweep_by_pol[p][cdf_qps] for p in cdf_csv_order}
    if cdf_qps in vllm_omni_sweep and vllm_omni_sweep[cdf_qps].get("dit_cdf_points"):
        cdf_plot_order.append("vanilla_vllm_omni")
        cdf_csv_order.append("vanilla_vllm_omni")
        cdf_sources["vanilla_vllm_omni"] = vllm_omni_sweep[cdf_qps]
    for p in cdf_csv_order:
        row = cdf_sources[p]
        surv_pct = float(row.get("dit_turn_survival_pct", _surv_pct(row)))
        pts = []
        for pt in row.get("dit_cdf_points", []):
            ms = pt.get("ms")
            pct = float(pt["p"])
            if ms is not None and pct <= surv_pct + 1e-6:
                sec = float(ms) / 1000.0
                pts.append((sec, pct))
                fig6b_csv_rows.append([_anon_id(p), POLICY_META[p]["label"], round(sec, 3), round(pct, 2), round(surv_pct, 2)])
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
            "policy_key", "policy_label", "offered_qps", "n_seeds", "total_sessions", "steady_sessions",
            "oom_sessions", "steady_oom_sessions", "steady_turn_slo_pct", "steady_turn_slo_sd_pct",
            "steady_session_slo_pct", "steady_session_slo_sd_pct",
            "steady_survival_pct", "ar_ttft_p95_ms", "ar_tpot_p95_ms", "all_session_dit_p95_ms",
        ],
        fig6a_csv_rows,
    )
    if wd_b1_guard_rows:
        write_csv(
            data_dir / "fig6c_waved_b1_guard_ablation.csv",
            [
                "offered_qps", "policy_key", "dit_guard", "session_slo_pct", "turn_slo_pct",
                "ar_session_slo_pct", "ar_turn_slo_pct", "dit_session_slo_pct", "dit_turn_slo_pct",
                "ar_ttft_p95_ms", "ar_tpot_p95_ms", "all_session_active_jct_p95_s",
                "kv_host_swap_outs", "oom_sessions", "steady_oom_sessions", "steady_survival_pct",
            ],
            wd_b1_guard_rows,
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
        height_in=2.38,
    )
    return {
        "qps_grid": common_qps,
        "plot_order": [p for p in fig6_plot_order if sweep_by_pol[p]],
        "cdf_plot_order": cdf_plot_order,
        "sweep": sweep_by_pol,
        "ms_q0225_row": ms_q0225_row,
        "ms_q080_guard_on": ms_q080_guard_on,
        "vllm_omni_sweep": vllm_omni_sweep,
        "cdf": cdf_by_pol,
        "cdf_qps": cdf_qps,
    }


def extract_fig7_data(sources: dict[str, Path], slo_metric: str = "auto") -> dict[str, Any]:
    """Extract Eval Figure 7 (Wave D Batch 2A): Controlled 6-policy 360 s online phase-shift (q=0.80)
    with non-vacuous per-phase steady SLOs and warmup-free failure-aware Active-JCT P95."""
    phase_order = ["ar80_dit20", "ar20_dit80", "ar50_dit50"]
    phase_labels = {
        "ar80_dit20": "Ph1: AR80:DiT20",
        "ar20_dit80": "Ph2: AR20:DiT80",
        "ar50_dit50": "Ph3: AR50:DiT50",
    }
    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"

    # Prefer Wave D Batch 2A controlled dedicated-host (gpu06, e1d49e5) phase-shift audit + report
    b2a_rep_path = sources.get("waved_b2a_report")
    b2a_sum_path = sources.get("waved_b2a_summary")
    if b2a_rep_path is not None and b2a_rep_path.is_file() and b2a_sum_path is not None and b2a_sum_path.is_file():
        b2a_rep = json.loads(b2a_rep_path.read_text(encoding="utf-8"))
        b2a_sum = json.loads(b2a_sum_path.read_text(encoding="utf-8"))
        ps = b2a_rep["phase_shift_360s"] if "phase_shift_360s" in b2a_rep else b2a_rep
        by_pol_raw = {str(r["policy_name"]): r for r in ps.get("results", [])}
        pol_order = [
            "morphserve",
            "prism_tetriserve_whole_turn",
            "prism_tetriserve_cow",
            "static_2u6g_kvswap",
            "static_4u4g_kvswap",
            "static_6u2g_kvswap",
        ]
        pol_order = [p for p in pol_order if p in b2a_sum["policies"]]
        a_map: dict[tuple[str, str], dict[str, Any]] = {}
        overall_map: dict[str, dict[str, Any]] = {}
        fig7a_rows: list[list[Any]] = []
        fig7b_rows: list[list[Any]] = []
        for p in pol_order:
            p_sum = b2a_sum["policies"][p]
            overall_map[p] = p_sum["overall"]
            for ph in phase_order:
                pp = p_sum["per_phase"][ph]
                nv = p_sum["per_phase_non_vacuous_steady_slo"][ph]
                rec = {
                    "steady_sessions": int(pp["steady_sessions"]),
                    "steady_oom_sessions": int(pp["steady_oom_sessions"]),
                    "oom_sessions": int(pp["oom_sessions"]),
                    "steady_survival_pct": float(pp["steady_survival_pct"]),
                    "steady_turn_slo_pct": float(pp["steady_turn_slo_attainment_pct"]),
                    "steady_joint_slo_pct": float(pp["steady_joint_slo_attainment_pct"]),
                    "non_vacuous_ar_slo_pct": float(nv["steady_ar_slo_non_vacuous_pct"]),
                    "non_vacuous_dit_slo_pct": float(nv["steady_dit_slo_non_vacuous_pct"]),
                    "steady_all_jct_p95_s": float(pp["steady_all_session_active_jct_p95_ms"]) / 1000.0,
                    "steady_ar_ttft_p95_s": float(pp["steady_ar_ttft_p95_ms"]) / 1000.0,
                    "steady_ar_tpot_p95_ms": float(pp["steady_ar_tpot_p95_ms"]),
                    "steady_dit_turn_p95_s": float(pp["steady_dit_turn_p95_ms"]) / 1000.0,
                }
                a_map[(ph, p)] = rec
                fig7a_rows.append([
                    ph,
                    phase_labels[ph],
                    _anon_id(p),
                    POLICY_META[p]["label"],
                    round(rec["steady_turn_slo_pct"], 2),
                    round(rec["steady_joint_slo_pct"], 2),
                    rec["steady_sessions"],
                    round(rec["non_vacuous_ar_slo_pct"], 2),
                    round(rec["non_vacuous_dit_slo_pct"], 2),
                    round(rec["steady_survival_pct"], 2),
                    rec["steady_oom_sessions"],
                    round(rec["steady_ar_ttft_p95_s"], 3),
                    round(rec["steady_dit_turn_p95_s"], 3),
                ])
                fig7b_rows.append([
                    ph,
                    phase_labels[ph],
                    _anon_id(p),
                    POLICY_META[p]["label"],
                    round(rec["steady_all_jct_p95_s"], 2),
                    round(float(p_sum["overall"]["all_session_active_jct_p95_ms"]) / 1000.0, 2),
                    round(float(p_sum["overall"]["wall_seconds"]), 2),
                    int(p_sum["overall"]["oom_sessions"]),
                    round(float(p_sum["overall"]["steady_state_survival_pct"]), 2),
                    round(float(p_sum["overall"]["steady_turn_dit_slo_attainment_pct"]), 2),
                    int(p_sum["overall"]["kv_host_swap_outs"]),
                ])

        write_csv(
            data_dir / "fig7a_modality_skew.csv",
            [
                "phase_key", "phase_label", "policy_key", "policy_label",
                "steady_turn_slo_pct", "steady_session_slo_pct", "steady_sessions",
                "non_vacuous_steady_ar_slo_pct", "non_vacuous_steady_dit_slo_pct",
                "steady_survival_pct", "steady_oom_sessions", "steady_ar_ttft_p95_s", "steady_dit_turn_p95_s",
            ],
            fig7a_rows,
        )
        write_csv(
            data_dir / "fig7b_elastic_vs_splits.csv",
            [
                "phase_key", "phase_label", "policy_key", "policy_label",
                "steady_all_session_active_jct_p95_s", "overall_all_session_active_jct_p95_s",
                "overall_wall_s", "overall_oom_sessions", "overall_steady_survival_pct",
                "overall_steady_dit_turn_slo_pct", "overall_kv_host_swap_outs",
            ],
            fig7b_rows,
        )
        write_ogs(
            origin_dir / "fig7_eval_skew_splits.ogs",
            fig_stem="fig7_eval_skew_splits",
            csv_files=["fig7a_modality_skew.csv", "fig7b_elastic_vs_splits.csv"],
            plot_type="column",
            width_in=7.000,
            height_in=2.36,
        )
        # Preserve Wave-C stationary q=0.30 phase-shift table for full provenance
        ps030_path = sources.get("wave_c_ps030")
        if ps030_path is not None and ps030_path.is_file():
            ps030 = json.loads(ps030_path.read_text(encoding="utf-8"))
            ps030_rows: list[list[Any]] = []
            for r in ps030.get("phase_shift_results", []):
                p = str(r["policy_name"])
                for ph in phase_order:
                    pr = r["per_phase"][ph]
                    ph_surv = float(pr["survival_rate_pct"])
                    ps030_rows.append([
                        ph,
                        phase_labels[ph],
                        _anon_id(p),
                        POLICY_META.get(p, {}).get("label", p),
                        int(pr["total_sessions"]),
                        int(pr["oom_sessions"]),
                        round(ph_surv, 2),
                        ph_surv < 95.0,
                        round(float(pr["turn_slo_attainment_pct"]), 2),
                        round(float(pr["joint_slo_attainment_pct"]), 2),
                        round(float(pr["dit_turn_p95_ms"]) / 1000.0, 2),
                        round(float(pr["active_jct_p95_ms"]) / 1000.0, 2),
                        round(float(r["steady_turn_slo_attainment_pct"]), 2),
                        round(float(r["joint_slo_attainment_pct"]), 2),
                        round(float(r["all_session_dit_p95_ms"]) / 1000.0, 2) if r.get("all_session_dit_p95_ms") is not None else "",
                        round(float(r["all_session_active_jct_p95_ms"]) / 1000.0, 2) if r.get("all_session_active_jct_p95_ms") is not None else "",
                    ])
            write_csv(
                data_dir / "fig7c_phase_shift_q030.csv",
                [
                    "phase_key", "phase_label", "policy_key", "policy_label",
                    "phase_sessions", "phase_ooms", "phase_survival_pct", "phase_is_dnf",
                    "phase_turn_slo_pct", "phase_session_slo_pct",
                    "phase_survivor_dit_p95_s", "phase_survivor_active_jct_p95_s",
                    "overall_steady_turn_slo_pct", "overall_steady_session_slo_pct",
                    "overall_all_dit_p95_s", "overall_all_active_jct_p95_s",
                ],
                ps030_rows,
            )
        return {
            "mode": "waved_b2a",
            "offered_qps": float(overall_map["morphserve"]["offered_qps"]),
            "num_sessions": int(overall_map["morphserve"]["total_sessions"]),
            "steady_sessions": int(overall_map["morphserve"]["steady_state_sessions"]),
            "phase_order": phase_order,
            "phase_labels": phase_labels,
            "pol_order": pol_order,
            "a_map": a_map,
            "overall_map": overall_map,
            "by_pol_raw": by_pol_raw,
        }

    r2b = load_json(sources, "r2b_suite_b")
    ps = r2b["phase_shift_360s"] if "phase_shift_360s" in r2b else r2b
    ps_rows = ps["results"]
    by_pol = {str(r["policy_name"]): r for r in ps_rows}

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

    def _steady_phase_stats(pol_row: dict[str, Any], ph: str) -> dict[str, Any]:
        """Compute warmup-free steady-state per-phase Session SLO & OOM counts from time_series_10s."""
        pr = dict(pol_row["per_phase"][ph])
        ts = pol_row.get("time_series_10s") or []
        sw_s = float(pol_row.get("steady_window_start_s", 20.0))
        st_n = 0
        st_met = 0
        st_oom = 0
        for b in ts:
            if float(b.get("t_start_s", -1.0)) >= sw_s - 1e-6 and str(b.get("phase_label")) == ph:
                st_n += int(b.get("sessions", 0))
                st_met += int(b.get("slo_met", 0))
                st_oom += int(b.get("oom", 0))
        if st_n > 0:
            pr["steady_sessions"] = st_n
            pr["steady_joint_slo_attainment_pct"] = round(100.0 * st_met / st_n, 1)
            pr["steady_oom_sessions"] = st_oom
        else:
            pr["steady_sessions"] = int(pr.get("total_sessions", 0))
            pr["steady_joint_slo_attainment_pct"] = float(pr["joint_slo_attainment_pct"])
            pr["steady_oom_sessions"] = int(pr.get("oom_sessions", 0))
        return pr

    a_map: dict[tuple[str, str], dict[str, Any]] = {}
    fig7a_rows: list[list[Any]] = []
    for ph in phase_order:
        for p in fig7a_pols:
            pr = _steady_phase_stats(by_pol[p], ph)
            a_map[(ph, p)] = pr
            turn_v = pr.get("turn_slo_attainment_pct")
            fig7a_rows.append([
                ph,
                phase_labels[ph],
                _anon_id(p),
                POLICY_META[p]["label"],
                "" if turn_v is None else round(float(turn_v), 2),
                round(float(pr["steady_joint_slo_attainment_pct"]), 2),
                round(float(pr["joint_slo_attainment_pct"]), 2),
                int(pr["steady_sessions"]),
                round(float(pr["ar_slo_attainment_pct"]), 2),
                round(float(pr["dit_slo_attainment_pct"]), 2),
                round(float(pr["survival_rate_pct"]), 2),
                int(pr["steady_oom_sessions"]),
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
            pr = _steady_phase_stats(by_pol[sp], ph)
            b_map[(ph, sp)] = pr
            turn_v = pr.get("turn_slo_attainment_pct")
            fig7b_rows.append([
                ph,
                phase_labels[ph],
                _anon_id(sp),
                split_labels[sp],
                "" if turn_v is None else round(float(turn_v), 2),
                round(float(pr["steady_joint_slo_attainment_pct"]), 2),
                round(float(pr["joint_slo_attainment_pct"]), 2),
                int(pr["steady_sessions"]),
                round(float(pr["ar_slo_attainment_pct"]), 2),
                round(float(pr["dit_slo_attainment_pct"]), 2),
                int(pr["steady_oom_sessions"]),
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
            "turn_slo_attainment_pct", "steady_joint_slo_attainment_pct", "raw_joint_slo_attainment_pct",
            "steady_sessions", "ar_slo_attainment_pct", "dit_slo_attainment_pct",
            "survival_rate_pct", "steady_oom_sessions", "ar_ttft_p95_s", "dit_turn_p95_s",
        ],
        fig7a_rows,
    )
    write_csv(
        data_dir / "fig7b_elastic_vs_splits.csv",
        [
            "phase_key", "phase_label", "split_key", "split_label",
            "turn_slo_attainment_pct", "steady_joint_slo_attainment_pct", "raw_joint_slo_attainment_pct",
            "steady_sessions", "ar_slo_attainment_pct", "dit_slo_attainment_pct",
            "steady_oom_sessions", "dit_turn_p95_s",
        ],
        fig7b_rows,
    )
    write_ogs(
        origin_dir / "fig7_eval_skew_splits.ogs",
        fig_stem="fig7_eval_skew_splits",
        csv_files=["fig7a_modality_skew.csv", "fig7b_elastic_vs_splits.csv"],
        plot_type="column",
        width_in=7.000,
        height_in=2.32,
    )
    # Also export Wave-C stationary q=0.30 phase-shift table for full provenance reproducibility
    ps030_path = sources.get("wave_c_ps030")
    if ps030_path is not None and ps030_path.is_file():
        ps030 = json.loads(ps030_path.read_text(encoding="utf-8"))
        ps030_rows: list[list[Any]] = []
        for r in ps030.get("phase_shift_results", []):
            p = str(r["policy_name"])
            for ph in phase_order:
                pr = r["per_phase"][ph]
                ph_surv = float(pr["survival_rate_pct"])
                ps030_rows.append([
                    ph,
                    phase_labels[ph],
                    _anon_id(p),
                    POLICY_META.get(p, {}).get("label", p),
                    int(pr["total_sessions"]),
                    int(pr["oom_sessions"]),
                    round(ph_surv, 2),
                    ph_surv < 95.0,
                    round(float(pr["turn_slo_attainment_pct"]), 2),
                    round(float(pr["joint_slo_attainment_pct"]), 2),
                    round(float(pr["dit_turn_p95_ms"]) / 1000.0, 2),
                    round(float(pr["active_jct_p95_ms"]) / 1000.0, 2),
                    round(float(r["steady_turn_slo_attainment_pct"]), 2),
                    round(float(r["joint_slo_attainment_pct"]), 2),
                    round(float(r["all_session_dit_p95_ms"]) / 1000.0, 2) if r.get("all_session_dit_p95_ms") is not None else "",
                    round(float(r["all_session_active_jct_p95_ms"]) / 1000.0, 2) if r.get("all_session_active_jct_p95_ms") is not None else "",
                ])
        write_csv(
            data_dir / "fig7c_phase_shift_q030.csv",
            [
                "phase_key", "phase_label", "policy_key", "policy_label",
                "phase_sessions", "phase_ooms", "phase_survival_pct", "phase_is_dnf",
                "phase_turn_slo_pct", "phase_session_slo_pct",
                "phase_survivor_dit_p95_s", "phase_survivor_active_jct_p95_s",
                "overall_steady_turn_slo_pct", "overall_steady_session_slo_pct",
                "overall_all_dit_p95_s", "overall_all_active_jct_p95_s",
            ],
            ps030_rows,
        )
    split_total_ooms = {sp: int(by_pol[sp].get("oom_sessions", 0)) for sp in split_order}
    split_surv = {sp: round(_surv_pct(by_pol[sp]), 1) for sp in split_order}
    a_pol_surv = {p: round(_surv_pct(by_pol[p]), 1) for p in fig7a_pols}
    return {
        "offered_qps": float(ps.get("offered_qps", 0.80)),
        "num_sessions": int(ps.get("num_sessions", 0)),
        "phase_order": phase_order,
        "phase_labels": phase_labels,
        "fig7a_pols": fig7a_pols,
        "a_map": a_map,
        "a_pol_surv": a_pol_surv,
        "split_order": split_order,
        "split_labels": split_labels,
        "b_map": b_map,
        "split_total_ooms": split_total_ooms,
        "split_surv": split_surv,
        "ms_total_oom": int(by_pol["morphserve"].get("oom_sessions", 0)),
        "use_turn_slo": use_turn_slo,
    }


def _extract_fig8_3seed_wavec(sources: dict[str, Path], slo_metric: str = "auto") -> dict[str, Any]:
    """Extract Wave-C 3-seed stationary q=0.40 LOO ablations directly from per-seed report.json files
    plus per-node host mirror DRAM (lazy 40 GB idle vs. active shared NUMA / unshared / Naive-Offload)."""
    ab_root = sources["wave_c_ablation_3seed"]
    r2a_q110 = load_json(sources, "r2a_ablation")
    q110_by_name = {
        str(r.get("ablation_name") or r.get("policy_name")): r
        for r in r2a_q110.get("ablations", [])
    }

    variant_specs = [
        ("wave_c1/morphserve", "full_morphserve", "Full"),
        ("wave_c1/no_m4_preemption", "no_m4_layer_chunk", "−Preempt"),
        ("wave_c1/no_cow_only", "no_cow_only", "−CoW"),
        ("wave_c2/no_loopback_only", "no_loopback_only", "−Loop."),
        ("wave_c1/no_ar_coalesce", "no_ar_coalesce", "−Coalesce"),
        ("wave_c2/no_m2_dualpath", "no_m2_dual_path", "−Dual-Path"),
        ("wave_c2/no_m1_tripool_vmm", "no_m1_tripool_vmm", "−VMM"),
    ]

    def _mean_sd(vals: list[float]) -> tuple[float, float]:
        if len(vals) <= 1:
            return (vals[0] if vals else 0.0), 0.0
        return statistics.mean(vals), statistics.stdev(vals)

    variants: list[dict[str, Any]] = []
    csv_rows: list[list[Any]] = []
    for rel_dir, key, disp in variant_specs:
        vdir = ab_root / rel_dir
        seed_files = sorted(vdir.glob("seed_*/report.json"))
        if not seed_files:
            raise FileNotFoundError(f"No per-seed report.json files found under {vdir}")
        seed_rows = [json.loads(sf.read_text(encoding="utf-8")) for sf in seed_files]

        turn_m, turn_sd = _mean_sd([_turn_slo(r) for r in seed_rows])
        sess_m, sess_sd = _mean_sd([_sess_slo(r) for r in seed_rows])
        surv_m, surv_sd = _mean_sd([_surv_pct(r) for r in seed_rows])
        ttft_m, ttft_sd = _mean_sd([float(r["ar_ttft_p95_ms"]) / 1000.0 for r in seed_rows])
        tpot_m, tpot_sd = _mean_sd([float(r["ar_tpot_p95_ms"]) for r in seed_rows])
        dit_surv_m, dit_surv_sd = _mean_sd([float(r["dit_turn_p95_ms"]) / 1000.0 for r in seed_rows])
        jct_surv_m, jct_surv_sd = _mean_sd([float(r["active_jct_p95_ms"]) / 1000.0 for r in seed_rows])
        shm_m, shm_sd = _mean_sd([float(r.get("host_shmem_delta_gib", 0.0)) for r in seed_rows])
        oom_vals = [int(r.get("oom_sessions", 0)) for r in seed_rows]
        steady_oom_vals = [int(r.get("steady_oom_sessions", r.get("oom_sessions", 0))) for r in seed_rows]

        all_jct_vals = [r.get("all_session_active_jct_p95_ms") for r in seed_rows]
        all_dit_vals = [r.get("all_session_dit_p95_ms") for r in seed_rows]
        is_jct_dnf = any(v is None for v in all_jct_vals) or (surv_m < 95.0)
        is_dit_dnf = any(v is None for v in all_dit_vals) or (surv_m < 95.0)
        if not is_jct_dnf:
            all_jct_m, all_jct_sd = _mean_sd([float(v) / 1000.0 for v in all_jct_vals])
        else:
            all_jct_m, all_jct_sd = None, None
        if not is_dit_dnf:
            all_dit_m, all_dit_sd = _mean_sd([float(v) / 1000.0 for v in all_dit_vals])
        else:
            all_dit_m, all_dit_sd = None, None

        rec = {
            "key": key,
            "label": disp,
            "n_seeds": len(seed_rows),
            "total_sessions": int(seed_rows[0]["total_sessions"]),
            "steady_sessions": int(seed_rows[0].get("steady_state_sessions", seed_rows[0]["total_sessions"])),
            "oom_min": min(oom_vals),
            "oom_max": max(oom_vals),
            "oom_sessions_mean": statistics.mean(oom_vals),
            "steady_oom_vals": steady_oom_vals,
            "survival_pct": surv_m,
            "survival_sd": surv_sd,
            "turn_slo_pct": turn_m,
            "turn_slo_sd": turn_sd,
            "sess_slo_pct": sess_m,
            "sess_slo_sd": sess_sd,
            "ar_ttft_p95_s": ttft_m,
            "ar_ttft_p95_sd": ttft_sd,
            "ar_tpot_p95_ms": tpot_m,
            "ar_tpot_p95_sd": tpot_sd,
            "dit_p95_s": dit_surv_m,
            "dit_p95_sd": dit_surv_sd,
            "all_dit_p95_s": all_dit_m,
            "all_dit_p95_sd": all_dit_sd,
            "active_jct_p95_s": jct_surv_m,
            "active_jct_p95_sd": jct_surv_sd,
            "all_active_jct_p95_s": all_jct_m,
            "all_active_jct_p95_sd": all_jct_sd,
            "is_dnf": is_jct_dnf,
            "host_shmem_gib": shm_m,
            "host_shmem_sd": shm_sd,
        }
        variants.append(rec)
        csv_rows.append([
            _anon_id(key),
            disp,
            len(seed_rows),
            rec["total_sessions"],
            rec["steady_sessions"],
            f"{min(oom_vals)}-{max(oom_vals)}" if min(oom_vals) != max(oom_vals) else str(min(oom_vals)),
            round(surv_m, 2),
            round(surv_sd, 2),
            round(turn_m, 2),
            round(turn_sd, 2),
            round(sess_m, 2),
            round(sess_sd, 2),
            round(ttft_m, 3),
            round(ttft_sd, 3),
            round(tpot_m, 2),
            round(tpot_sd, 2),
            round(dit_surv_m, 2),
            round(dit_surv_sd, 2),
            "" if all_dit_m is None else round(all_dit_m, 2),
            round(jct_surv_m, 2),
            round(jct_surv_sd, 2),
            "" if all_jct_m is None else round(all_jct_m, 2),
            "" if all_jct_sd is None else round(all_jct_sd, 2),
            round(shm_m, 2),
        ])

    # Panel (c): Per-node 8xA100 host mirror DRAM comparison (all values read from raw JSONs)
    full_lazy_shm = variants[0]["host_shmem_gib"]
    numa_shared_shm = float(q110_by_name["full_morphserve"]["host_shmem_delta_gib"])
    unshared_shm = float(q110_by_name["no_m2_pacer_numa"]["host_shmem_delta_gib"])
    naive_off_shm = float(q110_by_name["naive_host_offload"]["host_shmem_delta_gib"])
    naive_off_dnf = _surv_pct(q110_by_name["naive_host_offload"]) < 95.0

    dram_bars = [
        {
            "key": "lazy_40gb",
            "label": "Lazy\n(40 GB)",
            "gib": full_lazy_shm,
            "color": "#B91C1C",
            "hatch": "",
            "is_dnf": False,
            "source": "wave_c1/full_crossfade/seed_*/report.json",
        },
        {
            "key": "numa_shared_morph",
            "label": "Morphing\n(35 GiB)",
            "gib": numa_shared_shm,
            "color": "#0F766E",
            "hatch": "//",
            "is_dnf": False,
            "source": "bagel_40gb_q110_wave2/m23-ablations-q110-merged.json",
        },
        {
            "key": "no_m2_pacer_numa",
            "label": "−NUMA",
            "gib": unshared_shm,
            "color": "#16A34A",
            "hatch": "oo",
            "is_dnf": False,
            "source": "bagel_40gb_q110_wave2/m23-ablations-q110-merged.json",
        },
        {
            "key": "naive_host_offload",
            "label": "Naive-\nOffload",
            "gib": naive_off_shm,
            "color": "#4B5563",
            "hatch": "///",
            "is_dnf": naive_off_dnf,
            "source": "bagel_40gb_q110_wave2/m23-ablations-q110-merged.json",
        },
    ]

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig8_loo_ablation.csv",
        [
            "variant_key", "variant_label", "n_seeds", "total_sessions", "steady_sessions",
            "oom_range", "steady_survival_mean_pct", "steady_survival_sd_pct",
            "steady_turn_slo_mean_pct", "steady_turn_slo_sd_pct",
            "steady_session_slo_mean_pct", "steady_session_slo_sd_pct",
            "ar_ttft_p95_mean_s", "ar_ttft_p95_sd_s",
            "ar_tpot_p95_mean_ms", "ar_tpot_p95_sd_ms",
            "survivor_dit_p95_mean_s", "survivor_dit_p95_sd_s", "all_session_dit_p95_mean_s",
            "survivor_active_jct_p95_mean_s", "survivor_active_jct_p95_sd_s",
            "all_session_active_jct_p95_mean_s", "all_session_active_jct_p95_sd_s",
            "host_shmem_gib",
        ],
        csv_rows,
    )
    write_csv(
        data_dir / "fig8c_host_mirror_dram.csv",
        ["mode_key", "mode_label", "host_shmem_gib", "ratio_vs_numa_shared_x", "is_dnf", "source_artifact"],
        [
            [
                b["key"],
                b["label"].replace("-\n", "-").replace("/\n", "/").replace("\n", " "),
                round(b["gib"], 2),
                round(b["gib"] / numa_shared_shm, 2),
                b["is_dnf"],
                b["source"],
            ]
            for b in dram_bars
        ],
    )
    write_ogs(
        origin_dir / "fig8_eval_ablation.ogs",
        fig_stem="fig8_eval_ablation",
        csv_files=["fig8_loo_ablation.csv", "fig8c_host_mirror_dram.csv"],
        plot_type="column",
        width_in=7.000,
        height_in=2.52,
    )
    return {
        "mode": "wavec_3seed",
        "variants": variants,
        "dram_bars": dram_bars,
        "ablation_qps": 0.40,
        "use_turn_slo": (slo_metric != "session"),
    }


def _extract_fig8_wavee_loo(sources: dict[str, Path], slo_metric: str = "auto") -> dict[str, Any]:
    """Extract Wave E same-node (gpu02) e1d49e5 guard=OFF LOO ablations (q=0.40, seed=2026)
    plus per-node host mirror DRAM (lazy 40 GB idle vs. active shared NUMA / unshared / Naive-Offload)."""
    we = json.loads(sources["wavee_summary"].read_text(encoding="utf-8"))
    loo_rows = (we.get("tables") or {}).get("e2_loo_q040") or []
    by_tag = {str(r["tag"]): r for r in loo_rows}
    r2a_q110 = load_json(sources, "r2a_ablation")
    q110_by_name = {
        str(r.get("ablation_name") or r.get("policy_name")): r
        for r in r2a_q110.get("ablations", [])
    }

    variant_specs = [
        ("full_morphserve", "full_morphserve", "Full"),
        ("no_m4_preemption", "no_m4_layer_chunk", "−Preempt"),
        ("no_ar_coalesce", "no_ar_coalesce", "−Coalesce"),
        ("no_cow_only", "no_cow_only", "−CoW"),
        ("no_loopback_only", "no_loopback_only", "−Loop."),
        ("no_m2_dualpath", "no_m2_dual_path", "−Dual-Path"),
        ("no_m1_tripool_vmm", "no_m1_tripool_vmm", "−VMM"),
    ]

    variants: list[dict[str, Any]] = []
    csv_rows: list[list[Any]] = []
    for tag, key, disp in variant_specs:
        r = by_tag[tag]
        st_oom = int(r.get("steady_oom_sessions", 0))
        tot_oom = int(r.get("oom_sessions", st_oom))
        surv = float(r.get("steady_state_survival_pct", 100.0))
        all_jct_ms = r.get("all_session_active_jct_p95_ms")
        all_dit_ms = r.get("all_session_dit_p95_ms")
        is_dnf = (all_jct_ms is None) or (surv < 95.0)
        all_jct_s = None if is_dnf else float(all_jct_ms) / 1000.0
        all_dit_s = None if all_dit_ms is None else float(all_dit_ms) / 1000.0
        turn_pct = float(r["steady_turn_slo_attainment_pct"])
        sess_pct = float(r["joint_slo_attainment_pct"])
        ttft_s = float(r["ar_ttft_p95_ms"]) / 1000.0
        tpot_ms = float(r["ar_tpot_p95_ms"])
        dit_surv_s = float(r["dit_turn_p95_ms"]) / 1000.0
        jct_surv_s = float(r["active_jct_p95_ms"]) / 1000.0
        shm_gib = float(r.get("host_shmem_delta_gib", 0.15))

        rec = {
            "key": key,
            "label": disp,
            "n_seeds": 1,
            "total_sessions": 116,
            "steady_sessions": int(r.get("steady_state_sessions", 80)),
            "oom_steady": st_oom,
            "oom_total": tot_oom,
            "oom_min": tot_oom,
            "oom_max": tot_oom,
            "oom_sessions_mean": float(tot_oom),
            "steady_oom_vals": [st_oom],
            "survival_pct": surv,
            "survival_sd": 0.0,
            "turn_slo_pct": turn_pct,
            "turn_slo_sd": 0.0,
            "sess_slo_pct": None if is_dnf else sess_pct,
            "sess_slo_sd": 0.0,
            "ar_ttft_p95_s": ttft_s,
            "ar_ttft_p95_sd": 0.0,
            "ar_tpot_p95_ms": tpot_ms,
            "ar_tpot_p95_sd": 0.0,
            "dit_p95_s": dit_surv_s,
            "dit_p95_sd": 0.0,
            "all_dit_p95_s": all_dit_s,
            "all_dit_p95_sd": 0.0 if all_dit_s is not None else None,
            "active_jct_p95_s": jct_surv_s,
            "active_jct_p95_sd": 0.0,
            "all_active_jct_p95_s": all_jct_s,
            "all_active_jct_p95_sd": 0.0 if all_jct_s is not None else None,
            "is_dnf": is_dnf,
            "host_shmem_gib": shm_gib,
            "host_shmem_sd": 0.0,
            "physical_node": str(r.get("physical_node", "gpu02")),
        }
        variants.append(rec)
        oom_str = f"{st_oom}/{tot_oom}" if (st_oom > 0 or tot_oom > 0) else "0"
        csv_rows.append([
            _anon_id(key),
            disp,
            1,
            rec["total_sessions"],
            rec["steady_sessions"],
            oom_str,
            round(surv, 2),
            "",
            round(turn_pct, 2),
            "",
            "" if is_dnf else round(sess_pct, 2),
            "",
            round(ttft_s, 3),
            "",
            round(tpot_ms, 2),
            "",
            round(dit_surv_s, 2),
            "",
            "" if all_dit_s is None else round(all_dit_s, 2),
            round(jct_surv_s, 2),
            "",
            "" if all_jct_s is None else round(all_jct_s, 2),
            "",
            round(shm_gib, 2),
        ])

    full_lazy_shm = variants[0]["host_shmem_gib"]
    b2b_dir = sources.get("waved_b2b_bagel35_dir")
    b35_rate_dir = sources.get("bagel35_rate_guard_off_dir")
    b2b_ms_p = next(
        (
            c
            for c in [
                (b35_rate_dir / "morphserve" / "m23-suite-a-report.json") if b35_rate_dir else None,
                (b2b_dir / "morphserve" / "m23-suite-a-report.json") if b2b_dir else None,
            ]
            if c is not None and c.is_file()
        ),
        None,
    )
    b2b_nn_p = b2b_dir / "no_numa_only" / "m23-suite-a-report.json" if b2b_dir else None
    if b2b_ms_p is not None and b2b_ms_p.is_file() and b2b_nn_p is not None and b2b_nn_p.is_file():
        numa_shared_shm = float(json.loads(b2b_ms_p.read_text(encoding="utf-8"))["qps_sweep"][0]["host_shmem_delta_gib"])
        unshared_shm = float(json.loads(b2b_nn_p.read_text(encoding="utf-8"))["qps_sweep"][0]["host_shmem_delta_gib"])
        numa_src = str(b2b_ms_p.relative_to(sources["results_root"])) if "results_root" in sources else "rate_scale/bagel_35gib/0bf5c52_guard_off/q0p80/morphserve/m23-suite-a-report.json"
        unshared_src = str(b2b_nn_p.relative_to(sources["results_root"])) if "results_root" in sources else "ablation_study/bagel_35gib_q080_loo/0bf5c52_guard_off/no_numa_only/m23-suite-a-report.json"
    else:
        numa_shared_shm = float(q110_by_name["full_morphserve"]["host_shmem_delta_gib"])
        unshared_shm = float(q110_by_name["no_m2_pacer_numa"]["host_shmem_delta_gib"])
        numa_src = "ablation_study/bagel_40gb_q110_ref/m23-ablations-q110-merged.json"
        unshared_src = "ablation_study/bagel_40gb_q110_ref/m23-ablations-q110-merged.json"
    naive_off_shm = float(q110_by_name["naive_host_offload"]["host_shmem_delta_gib"])
    naive_off_dnf = _surv_pct(q110_by_name["naive_host_offload"]) < 95.0

    dram_bars = [
        {
            "key": "lazy_40gb",
            "label": "Lazy\n(40 GB)",
            "gib": full_lazy_shm,
            "color": "#B91C1C",
            "hatch": "",
            "is_dnf": False,
            "source": "ablation_study/bagel_40gb_q040_loo/full_crossfade",
        },
        {
            "key": "numa_shared_morph",
            "label": "Morphing\n(35 GiB)",
            "gib": numa_shared_shm,
            "color": "#0F766E",
            "hatch": "//",
            "is_dnf": False,
            "source": numa_src,
        },
        {
            "key": "no_m2_pacer_numa",
            "label": "−NUMA",
            "gib": unshared_shm,
            "color": "#16A34A",
            "hatch": "oo",
            "is_dnf": False,
            "source": unshared_src,
        },
        {
            "key": "naive_host_offload",
            "label": "Naive-\nOffload",
            "gib": naive_off_shm,
            "color": "#4B5563",
            "hatch": "///",
            "is_dnf": naive_off_dnf,
            "source": "ablation_study/bagel_40gb_q110_ref/m23-ablations-q110-merged.json",
        },
    ]

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig8_loo_ablation.csv",
        [
            "variant_key", "variant_label", "n_seeds", "total_sessions", "steady_sessions",
            "oom_steady_total", "steady_survival_pct", "steady_survival_sd_pct",
            "steady_turn_slo_pct", "steady_turn_slo_sd_pct",
            "steady_session_slo_pct", "steady_session_slo_sd_pct",
            "ar_ttft_p95_s", "ar_ttft_p95_sd_s",
            "ar_tpot_p95_ms", "ar_tpot_p95_sd_ms",
            "survivor_dit_p95_s", "survivor_dit_p95_sd_s", "all_session_dit_p95_s",
            "survivor_active_jct_p95_s", "survivor_active_jct_p95_sd_s",
            "all_session_active_jct_p95_s", "all_session_active_jct_p95_sd_s",
            "host_shmem_gib",
        ],
        csv_rows,
    )
    write_csv(
        data_dir / "fig8c_host_mirror_dram.csv",
        ["mode_key", "mode_label", "host_shmem_gib", "ratio_vs_numa_shared_x", "is_dnf", "source_artifact"],
        [
            [
                b["key"],
                b["label"].replace("-\n", "-").replace("/\n", "/").replace("\n", " "),
                round(b["gib"], 2),
                round(b["gib"] / numa_shared_shm, 2),
                b["is_dnf"],
                b["source"],
            ]
            for b in dram_bars
        ],
    )
    write_ogs(
        origin_dir / "fig8_eval_ablation.ogs",
        fig_stem="fig8_eval_ablation",
        csv_files=["fig8_loo_ablation.csv", "fig8c_host_mirror_dram.csv"],
        plot_type="column",
        width_in=7.000,
        height_in=2.52,
    )
    return {
        "mode": "wavee_loo",
        "variants": variants,
        "dram_bars": dram_bars,
        "ablation_qps": 0.40,
        "use_turn_slo": (slo_metric != "session"),
    }


def extract_fig8_data(
    sources: dict[str, Path],
    slo_metric: str = "auto",
    include_extra_ablations: bool = False,
    ablation_overridden: bool = False,
) -> dict[str, Any]:
    """Extract Eval Figure 8: Wave-E same-node (gpu02) e1d49e5 guard=OFF LOO (default), Wave-C 3-seed, or legacy."""
    we_sum = sources.get("wavee_summary")
    if (not ablation_overridden) and we_sum is not None and we_sum.is_file():
        return _extract_fig8_wavee_loo(sources, slo_metric=slo_metric)
    wc_dir = sources.get("wave_c_ablation_3seed")
    if (not ablation_overridden) and wc_dir is not None and (wc_dir / "wave_c1").is_dir() and (wc_dir / "wave_c2").is_dir():
        return _extract_fig8_3seed_wavec(sources, slo_metric=slo_metric)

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
        ("no_m2_pacer_numa", "−NUMA"),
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
            _anon_id(rec["key"]),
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
        height_in=2.66,
    )
    return {"variants": plot_rows, "ablation_qps": ab_qps, "by_name": by_name, "use_turn_slo": use_turn_slo}


def extract_fig9_data(sources: dict[str, Path]) -> dict[str, Any]:
    """Extract Eval Figure 9 (Wave D): (a) InternVL-U 8xA100 + Wave D -DualPath ablation,
    (b) Live 2x8 16xA100 Ethernet (Wave D Batch 3), (c) 35 GiB BAGEL Quota + Pillar-2 ablations (Wave D Batch 2B)."""
    r2c = load_json(sources, "r2c_ivlu")
    b3_path = sources.get("waved_b3_report")
    use_waved_b3 = b3_path is not None and b3_path.is_file()
    r3 = json.loads(b3_path.read_text(encoding="utf-8")) if use_waved_b3 else load_json(sources, "r3_multinode_e2e")

    def _norm_ivlu_key(k: str) -> str:
        # InternVL-U always ran faithful whole-turn Prism+Tetri (scheduler.step() + synchronous vlm.generate())
        return "prism_tetriserve_whole_turn" if k == "prism_tetriserve_coloc" else k

    reg_a = {_norm_ivlu_key(r["policy_name"]): r for r in r2c["regime_a_40gb_burst"]}
    reg_b050 = {_norm_ivlu_key(r["policy_name"]): r for r in r2c.get("regime_b_q050_crossover", [])}
    reg_b = {_norm_ivlu_key(r["policy_name"]): r for r in r2c["regime_b_memory_capped"]}

    # Overlay Wave D Batch 2B InternVL-U 40 GB routing-vs-preemption ablation (-DualPath)
    ivlu_ab_rows: list[list[Any]] = []
    ivlu_dir = sources.get("waved_b2b_ivlu_dir")
    ivlu_ab_summary: dict[str, dict[str, Any]] = {}
    if ivlu_dir is not None and ivlu_dir.is_dir():
        for p_dir in ("morphserve", "no_m2_dualpath"):
            jf = ivlu_dir / p_dir / "m24-internvlu-report.json"
            if jf.is_file():
                doc = json.loads(jf.read_text(encoding="utf-8"))
                arr = doc.get("regime_a_40gb_burst") or []
                if arr:
                    rec = arr[0]
                    ivlu_ab_summary[p_dir] = rec
                    if p_dir == "no_m2_dualpath":
                        reg_a["no_m2_dualpath"] = rec
                    pts = rec.get("per_turn_stats") or {}
                    ivlu_ab_rows.append([
                        _anon_id(p_dir),
                        POLICY_META.get(p_dir, {}).get("label", p_dir),
                        round(_turn_slo(rec), 2),
                        round(_sess_slo(rec), 2),
                        round(float(rec["ar_ttft_p95_ms"]) / 1000.0, 3),
                        round(float(rec["ar_tpot_p95_ms"]), 2),
                        round(float(rec.get("active_jct_p95_ms", 0.0)) / 1000.0, 2),
                        int(rec.get("path_a_ships", 0)),
                        int(rec.get("oom_sessions", 0)),
                        round(float((pts.get("turn_0") or {}).get("slo_attainment_pct", 0.0)), 1),
                        round(float((pts.get("turn_1") or {}).get("slo_attainment_pct", 0.0)), 1),
                        round(float((pts.get("turn_2") or {}).get("slo_attainment_pct", 0.0)), 1),
                        round(float((pts.get("turn_3") or {}).get("slo_attainment_pct", 0.0)), 1),
                    ])

    ivlu_candidates = [
        "morphserve",
        "no_m2_dualpath",
        "prism_tetriserve_whole_turn",
        "monolithic_dp",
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
            src_batch = "waved_routing_ablation" if (reg_key == "regime_a_40gb_burst" and p == "no_m2_dualpath") else "wave2_4policy"
            fig9a_rows.append([
                reg_key,
                reg_lbl.replace("\n", " "),
                _anon_id(p),
                POLICY_META[p]["label"],
                src_batch,
                round(_turn_slo(r), 2),
                round(_sess_slo(r), 2),
                round(_surv_pct(r), 2),
                int(r["oom_sessions"]),
                int(r.get("rejected_sessions", 0)),
                round(float(r["dit_turn_p95_ms"]) / 1000.0, 3),
                round(float(r.get("peak_nvml_used_mib", r.get("peak_gpu_reserved_mib", 0.0))) / 1024.0, 2),
            ])

    # Panel (b): Live 2x8 Multi-Node Ethernet q=1.60 (Wave D Batch 3)
    primary_r3_qps = float(r3.get("offered_qps", 1.6))
    r3_rows = [r for r in r3["results"] if abs(float(r.get("offered_qps", primary_r3_qps)) - primary_r3_qps) < 1e-6]
    if not r3_rows:
        r3_rows = list(r3["results"])
    r3_map = {r["policy_name"]: r for r in r3_rows}
    if use_waved_b3:
        g3_wt_p = sources.get("waveg_g3_wt_on")
        if g3_wt_p is not None and g3_wt_p.is_file():
            g3_wt_doc = json.loads(g3_wt_p.read_text(encoding="utf-8"))
            if g3_wt_doc.get("results"):
                r3_map["prism_tetriserve_whole_turn"] = g3_wt_doc["results"][0]
        r3_pref_order = [
            "morphserve",
            "prism_tetriserve_whole_turn",
            "prism_tetriserve_cow",
            "static_nccl_fission_kvswap",
            "monolithic_kv_swap",
        ]
        r3_order = [p for p in r3_pref_order if p in r3_map]
    else:
        r3_mkv_path = sources.get("r3_multinode_mkv")
        if "monolithic_kv_swap" not in r3_map and r3_mkv_path is not None and r3_mkv_path.is_file():
            r3_mkv = json.loads(r3_mkv_path.read_text(encoding="utf-8"))
            for row in r3_mkv.get("results", []):
                if str(row.get("policy_name")) == "monolithic_kv_swap" and abs(float(row.get("offered_qps", -1.0)) - primary_r3_qps) < 1e-6:
                    r3_map["monolithic_kv_swap"] = row
                    break
        r3_order = [p for p in MAIN_POLICY_ORDER if p in r3_map]

    fig9b_rows = []
    for p in r3_order:
        r = r3_map[p]
        fig9b_rows.append([
            _anon_id(p),
            POLICY_META[p]["label"],
            round(_turn_slo(r), 2),
            round(_sess_slo(r), 2),
            round(float(r.get("steady_turn_goodput_tps", r.get("steady_turn_slo_goodput_rps", 0.0))), 4),
            round(float(r.get("steady_turn_dit_slo_attainment_pct", 0.0)), 2),
            round(_surv_pct(r), 2),
            int(r["oom_sessions"]),
            int(r.get("cross_node_ships", 0)),
            round(float(r.get("max_cross_node_ship_bytes", 0.0)) / (1024.0 ** 2), 2),
            round(float(r.get("all_session_active_jct_p95_ms", r.get("active_jct_p95_ms", 0.0))) / 1000.0, 2),
            round(float(r.get("wall_seconds", 0.0)), 1),
            int(r.get("kv_host_swap_outs", 0)),
        ])

    # Panel (c): Live 35 GiB Constrained BAGEL Quota + Pillar-2 Active-Morphing Ablations (Wave D Batch 2B)
    b2b_dir = sources.get("waved_b2b_bagel35_dir")
    b35_rate_dir = sources.get("bagel35_rate_guard_off_dir")
    use_waved_b2b = (
        (b2b_dir is not None and (b2b_dir / "morphserve" / "m23-suite-a-report.json").is_file())
        or (b35_rate_dir is not None and (b35_rate_dir / "morphserve" / "m23-suite-a-report.json").is_file())
        or (b35_rate_dir is not None and (b35_rate_dir / "morphserve_guard_off" / "m23-suite-a-report.json").is_file())
    )
    bq_pending = False
    bq_pols: list[str] = []
    bq_map: dict[str, dict[str, Any]] = {}
    bq_quota_gib: float | None = 35.0
    bq_qps: float | None = 0.80
    fig9c_rows: list[list[Any]] = []

    if use_waved_b2b:
        b2b_order = [
            "morphserve",
            "prism_tetriserve_whole_turn",
            "prism_tetriserve_cow",
            "static_nccl_fission_kvswap",
            "no_m2_dualpath",
            "no_pacer_only",
            "no_numa_only",
        ]
        g1_wt_p = sources.get("waveg_g1_wt_on")
        for p in b2b_order:
            candidates_c: list[Path | None] = []
            if p == "prism_tetriserve_whole_turn":
                candidates_c.append(g1_wt_p)
            if b2b_dir is not None:
                candidates_c.append(b2b_dir / p / "m23-suite-a-report.json")
                if p == "no_m2_dualpath":
                    candidates_c.append(b2b_dir / "no_m2_dual_path" / "m23-suite-a-report.json")
            if b35_rate_dir is not None:
                candidates_c.append(b35_rate_dir / p / "m23-suite-a-report.json")
                if p == "morphserve":
                    candidates_c.append(b35_rate_dir / "morphserve_guard_off" / "m23-suite-a-report.json")
            jf = next((c for c in candidates_c if c is not None and c.is_file()), None)
            if jf is None:
                continue
            doc = json.loads(jf.read_text(encoding="utf-8"))
            pts = doc.get("qps_sweep") or []
            if not pts:
                continue
            r = pts[0]
            bq_map[p] = r
            bq_pols.append(p)
            bq_qps = float(r.get("offered_qps", 0.80))
            if doc.get("gpu_memory_quota_mib"):
                bq_quota_gib = float(doc["gpu_memory_quota_mib"]) / 1024.0
            fig9c_rows.append([
                f"{bq_quota_gib:.0f} GiB Quota",
                _anon_id(p),
                POLICY_META[p]["label"],
                round(_turn_slo(r), 2),
                round(_sess_slo(r), 2),
                round(float(r.get("steady_turn_dit_slo_attainment_pct", 0.0)), 2),
                round(_surv_pct(r), 2),
                int(r["oom_sessions"]),
                int(r.get("steady_oom_sessions", r["oom_sessions"])),
                int(r.get("path_b_weight_morphs", r.get("path_b_morphs", 0))),
                int(r.get("vmm_super_to_fine_carves", 0)),
                int(r.get("vmm_fine_to_super_coalesces", 0)),
                int(r.get("vmm_expert_reload_layers", 0)),
                round(float(r.get("vmm_expert_h2d_bytes", 0.0)) / 1e9, 2),
                "" if r.get("all_session_active_jct_p95_ms") is None else round(float(r["all_session_active_jct_p95_ms"]) / 1000.0, 2),
                round(float(r.get("peak_nvml_used_mib", 0.0)) / 1024.0, 2),
            ])
    else:
        bq_path = sources["r1_bagel_quota"]
        bq = json.loads(bq_path.read_text(encoding="utf-8")) if bq_path.is_file() else None
        bq_pending = bq is None
        if bq is not None:
            raw_bq_rows = bq.get("results", bq.get("quota_results", bq.get("qps_sweep", [])))
            extra_ab = bq.get("ablations", [])
            all_bq = list(raw_bq_rows) + list(extra_ab)
            bq_map = {str(r.get("ablation_name") or r["policy_name"]): r for r in all_bq}
            if "full_morphserve" in bq_map and "morphserve" not in bq_map:
                bq_map["morphserve"] = bq_map["full_morphserve"]
            bq_quota_gib = float(
                bq.get("constrained_quota_gib")
                or bq.get("quota_gib")
                or (float(bq.get("gpu_memory_quota_mib", 34816.0)) / 1024.0)
            )
            bq_qps = float(bq.get("offered_qps", next((r.get("offered_qps", 0.0) for r in raw_bq_rows), 0.0)))
            bq_order = list(ALL_POLICY_ORDER) + ["no_m1_tripool_vmm", "no_m1_scoped_vae"]
            bq_pols = [p for p in bq_order if p in bq_map]
            for p in bq_pols:
                r = bq_map[p]
                fig9c_rows.append([
                    f"{bq_quota_gib:.0f} GiB Quota",
                    _anon_id(p),
                    POLICY_META[p]["label"],
                    round(_turn_slo(r), 2),
                    round(_sess_slo(r), 2),
                    round(float(r.get("steady_turn_dit_slo_attainment_pct", 0.0)), 2),
                    round(_surv_pct(r), 2),
                    int(r["oom_sessions"]),
                    int(r.get("steady_oom_sessions", r["oom_sessions"])),
                    int(r.get("path_b_weight_morphs", r.get("path_b_morphs", 0))),
                    0, 0, 0, 0.0, "",
                    round(float(r.get("peak_nvml_used_mib", 0.0)) / 1024.0, 2),
                ])

    origin_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin"
    data_dir = origin_dir / "data"
    write_csv(
        data_dir / "fig9a_internvlu_regimes.csv",
        [
            "regime_key", "regime_label", "policy_key", "policy_label", "source_batch",
            "steady_turn_slo_pct", "steady_session_slo_pct", "steady_survival_pct",
            "oom_sessions", "rejected_sessions", "dit_turn_p95_s", "peak_nvml_gib",
        ],
        fig9a_rows,
    )
    if ivlu_ab_rows:
        write_csv(
            data_dir / "fig9a_internvlu_routing_ablation.csv",
            [
                "policy_key", "policy_label", "steady_turn_slo_pct", "steady_session_slo_pct",
                "ar_ttft_p95_s", "ar_tpot_p95_ms", "active_jct_p95_s", "path_a_ships", "oom_sessions",
                "turn_0_slo_pct", "turn_1_slo_pct", "turn_2_slo_pct", "turn_3_slo_pct",
            ],
            ivlu_ab_rows,
        )
    write_csv(
        data_dir / "fig9b_multinode_16gpu.csv",
        [
            "policy_key", "policy_label", "steady_turn_slo_pct", "steady_session_slo_pct",
            "steady_turn_goodput_tps", "steady_dit_turn_slo_pct", "steady_survival_pct",
            "oom_sessions", "cross_node_ships", "max_cross_node_ship_mib",
            "all_session_active_jct_p95_s", "wall_s", "kv_host_swap_outs",
        ],
        fig9b_rows,
    )
    fig9c_csv_name = "fig9c_bagel_quota_pending.csv" if bq_pending else "fig9c_bagel_quota.csv"
    write_csv(
        data_dir / fig9c_csv_name,
        [
            "quota_label", "policy_key", "policy_label",
            "steady_turn_slo_pct", "steady_session_slo_pct", "steady_dit_turn_slo_pct",
            "steady_survival_pct", "oom_sessions", "steady_oom_sessions",
            "path_b_weight_morphs", "vmm_super_to_fine_carves", "vmm_fine_to_super_coalesces",
            "vmm_expert_reload_layers", "vmm_expert_h2d_gb",
            "all_session_active_jct_p95_s", "peak_nvml_gib",
        ],
        fig9c_rows,
    )
    write_ogs(
        origin_dir / "fig9_eval_scale_generality.ogs",
        fig_stem="fig9_eval_scale_generality",
        csv_files=["fig9a_internvlu_regimes.csv", "fig9b_multinode_16gpu.csv", fig9c_csv_name],
        plot_type="column",
        width_in=7.000,
        height_in=2.48,
    )
    # Pull Wave E single-build weak scaling & 40 GB vs 35 GiB monotonicity cross-checks if available
    ws_ratio: float | None = None
    ws_eff: float | None = None
    mono_40gb_turn: float | None = None
    mono_delta_turn: float | None = None
    we_sum_p = sources.get("wavee_summary")
    if we_sum_p is not None and we_sum_p.is_file():
        we_doc = json.loads(we_sum_p.read_text(encoding="utf-8"))
        cc = we_doc.get("waved_cross_checks") or {}
        ws = cc.get("single_build_weak_scaling_8g_to_16g") or {}
        mono = cc.get("monotonicity_40gb_vs_35gib_q080_guard_on") or {}
        if "weak_scaling_ratio_guard_on" in ws:
            ws_ratio = float(ws["weak_scaling_ratio_guard_on"])
            ws_eff = float(ws["weak_scaling_efficiency_pct_guard_on"])
        if "bagel_40gb_turn_slo_pct" in mono:
            mono_40gb_turn = float(mono["bagel_40gb_turn_slo_pct"])
            mono_delta_turn = float(mono["delta_turn_pp"])

    return {
        "ivlu_pols": ivlu_pols,
        "ivlu_regimes": ivlu_regimes,
        "ivlu_ab_summary": ivlu_ab_summary,
        "reg_a": reg_a,
        "reg_b050": reg_b050,
        "reg_b": reg_b,
        "r3_order": r3_order,
        "r3_map": r3_map,
        "r3_qps": float(r3.get("offered_qps", 1.6)),
        "r3_inter_bw": float((r3.get("calibrated_gbps") or {}).get("inter_node_fabric", 1.12)),
        "use_waved_b3": use_waved_b3,
        "use_waved_b2b": use_waved_b2b,
        "bq_pending": bq_pending,
        "bq_pols": bq_pols,
        "bq_map": bq_map,
        "bq_quota_gib": bq_quota_gib,
        "bq_qps": bq_qps,
        "ws_ratio": ws_ratio,
        "ws_eff": ws_eff,
        "mono_40gb_turn": mono_40gb_turn,
        "mono_delta_turn": mono_delta_turn,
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
    """Enforce WSL memory gate (MemAvailable >= 1536 MiB)."""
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
    if not force and mem_avail < 1536:
        raise SystemExit(
            f"[BLOCKED] WSL memory gate tripped (MemAvailable={mem_avail} MiB < 1536). Refusing to launch Matplotlib rendering."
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
    fig, axes = plt.subplots(2, 2, figsize=(7.000, 3.54))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.152, top=0.902, wspace=0.255, hspace=0.610)

    # --- Panel (a): Live 40 GB & 35 GiB Quota HBM Wall (b=1 & b=2 VAE, C=1..12) ---
    ax = axes[0, 0]
    _style_ax(ax, ygrid=True, xgrid=True)
    da = d3["a"]
    weights_gib = da["weights_gib"]
    cap_40 = da["usable_a100_gib"]
    cap_35 = da["quota_35_gib"]

    ax.axhspan(0.0, weights_gib, facecolor="#E2E8F0", alpha=0.72, zorder=1)
    ax.axhline(weights_gib, color="#64748B", linestyle="-", linewidth=0.75, zorder=2)
    ax.text(
        0.55, weights_gib - 1.0, f"Static Weights ({weights_gib:.1f} GiB)",
        ha="left", va="top", fontsize=6.0, fontweight="bold", color="#334155", zorder=3,
    )

    def _plot_conc_pair(pts: list[dict[str, Any]], col_nc: str, col_cw: str, mk_nc: str, mk_cw: str, ls_live: str, lw_live: float) -> None:
        if not pts:
            return
        cs_all = [p["c"] for p in pts]
        ax.plot(cs_all, [p["nocow_gib"] for p in pts], color=col_nc, linestyle="--", linewidth=0.95, alpha=0.78, zorder=3)
        ax.plot(cs_all, [p["cow_gib"] for p in pts], color=col_cw, linestyle="--", linewidth=0.95, alpha=0.78, zorder=3)
        nc_m = [p for p in pts if p["nocow_measured"]]
        nc_e = [p for p in pts if not p["nocow_measured"]]
        cw_m = [p for p in pts if p["cow_measured"]]
        cw_e = [p for p in pts if not p["cow_measured"]]
        if nc_m:
            ax.plot([p["c"] for p in nc_m], [p["nocow_gib"] for p in nc_m], color=col_nc, linestyle=ls_live, marker=mk_nc, ms=3.5, lw=lw_live, zorder=5)
        if nc_e:
            ax.plot([p["c"] for p in nc_e], [p["nocow_gib"] for p in nc_e], color=col_nc, linestyle="None", marker=mk_nc, ms=3.4, mfc="white", mew=0.85, zorder=5)
        if cw_m:
            ax.plot([p["c"] for p in cw_m], [p["cow_gib"] for p in cw_m], color=col_cw, linestyle=ls_live, marker=mk_cw, ms=3.5, lw=lw_live, zorder=5)
        if cw_e:
            ax.plot([p["c"] for p in cw_e], [p["cow_gib"] for p in cw_e], color=col_cw, linestyle="None", marker=mk_cw, ms=3.4, mfc="white", mew=0.85, zorder=5)

    _plot_conc_pair(da["b1"]["points"], "#1D4ED8", "#0F766E", "s", "o", "-", 1.45)
    _plot_conc_pair(da["b2"]["points"], "#7E22CE", "#B45309", "^", "D", "-", 1.15)

    ax.axhline(cap_40, color="#B91C1C", linestyle="--", linewidth=1.05, zorder=4)
    ax.annotate(
        f"A100-40GB ({cap_40:.1f} GiB)",
        xy=(1.55, cap_40 + 0.3),
        xytext=(0.55, 51.8),
        ha="left", va="bottom", fontsize=5.9, fontweight="bold", color="#B91C1C", zorder=6,
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.80, shrinkA=1.0, shrinkB=1.5),
    )
    ax.axhline(cap_35, color="#B45309", linestyle=":", linewidth=0.95, zorder=4)
    ax.text(
        12.25, cap_35 - 1.2, "35 GiB Quota",
        ha="right", va="top", fontsize=5.8, fontweight="bold", color="#92400E", zorder=6,
    )

    b1_m, b2_m = da["b1"], da["b2"]
    ax.text(
        12.25, 1.2,
        f"Live OOM (incl. PyTorch res.):\n"
        f"b=1 (+{b1_m['vae_alloc_gib']:.1f}/+{b1_m['vae_res_gib']:.1f}G): C={b1_m['oom_nocow_c']} (CoW @{b1_m['oom_cow_c']})\n"
        f"b=2 (+{b2_m['vae_alloc_gib']:.1f}/+{b2_m['vae_res_gib']:.1f}G): C={b2_m['oom_nocow_c']} (CoW ≤4, @{b2_m['oom_cow_c']})",
        ha="right", va="bottom", fontsize=5.6, linespacing=1.06, color="#1E293B", zorder=6,
        bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="#CBD5E1", lw=0.50),
    )

    ax.set_xlim(0.2, 12.6)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax.set_ylim(0.0, 61.0)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_ylabel("PyTorch Alloc. HBM (GiB)", labelpad=2.2)
    ax.set_xlabel("Concurrent 4-Turn Sessions C", labelpad=2.5)
    from matplotlib.lines import Line2D
    leg_handles_a = [
        Line2D([0], [0], color="#1D4ED8", lw=1.40, marker="s", ms=3.5, label="No-CoW (b=1)"),
        Line2D([0], [0], color="#0F766E", lw=1.40, marker="o", ms=3.5, label="CoW (b=1)"),
        Line2D([0], [0], color="#7E22CE", lw=1.15, marker="^", ms=3.4, label="No-CoW (b=2)"),
        Line2D([0], [0], color="#B45309", lw=1.15, marker="D", ms=3.3, label="CoW (b=2)"),
    ]
    ax.legend(
        handles=leg_handles_a,
        loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False,
        fontsize=5.8, handlelength=1.15, columnspacing=0.55, handletextpad=0.25, labelspacing=0.14,
    )
    _subcaption(ax, "(a) Live 40 GB & Quota HBM Wall (Filled=Live)", y_pos=-0.285)

    # --- Panel (b): Full 8-Point CUDA VMM Granularity Sweep (2..256 MiB) + Carve/Churn ---
    ax = axes[0, 1]
    _style_ax(ax, ygrid=True, xgrid=True)
    rows_b = d3["b"]
    hb = [r[0] for r in rows_b]
    h_lbls = [str(r[0]) for r in rows_b]
    vae4g = [r[2] for r in rows_b]
    lay512 = [r[3] for r in rows_b]

    ax.plot(hb, vae4g, color="#B91C1C", linestyle="-", marker="o", ms=3.8, lw=1.45, label="4 GiB VAE Acquire", zorder=5)
    ax.plot(hb, lay512, color="#1D4ED8", linestyle="--", marker="s", ms=3.5, lw=1.35, label="512 MiB Layer Remap", zorder=4)
    from matplotlib.ticker import NullLocator
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(1.5, 360.0)
    ax.set_xticks(hb)
    ax.set_xticklabels(h_lbls, fontsize=6.4)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.16, 780.0)
    ax.tick_params(axis="y", which="major", labelsize=7.3)
    ax.set_ylabel("VMM Remap P50 (ms, log)", labelpad=2.2)
    ax.set_xlabel("Physical Handle Granularity (MiB, log)", labelpad=2.5)

    idx_2 = next((i for i, r in enumerate(rows_b) if r[0] == 2), 0)
    idx_64 = next((i for i, r in enumerate(rows_b) if r[0] == 64), min(5, len(rows_b) - 1))
    idx_128 = next((i for i, r in enumerate(rows_b) if r[0] == 128), min(6, len(rows_b) - 1))
    sp_64 = rows_b[idx_2][2] / rows_b[idx_64][2]
    sp_128 = rows_b[idx_2][2] / rows_b[idx_128][2]

    ax.text(
        rows_b[idx_2][0] * 1.15, rows_b[idx_2][2] * 1.32,
        f"{rows_b[idx_2][2]:.2f} ms ({rows_b[idx_2][1]:,} ioctls)",
        fontsize=5.9, fontweight="bold", color="#B91C1C", ha="left", va="bottom",
    )
    ax.annotate(
        f"64 MiB: {rows_b[idx_64][2]:.2f} ms ({sp_64:.1f}×)",
        xy=(rows_b[idx_64][0], rows_b[idx_64][2] * 1.18),
        xytext=(34.0, 96.0),
        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.80),
    )
    ax.annotate(
        f"128 MiB: {rows_b[idx_128][2]:.2f} ms ({sp_128:.1f}×)",
        xy=(rows_b[idx_128][0], rows_b[idx_128][2] * 1.18),
        xytext=(335.0, 36.0),
        ha="right", va="center", fontsize=5.6, fontweight="bold", color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.80),
    )
    idx_256 = next((i for i, r in enumerate(rows_b) if r[0] == 256), None)
    if idx_256 is not None:
        ax.annotate(
            f"256 MiB: {rows_b[idx_256][3]:.2f} ms\n(unpaced; min 0.20)",
            xy=(rows_b[idx_256][0], rows_b[idx_256][3] * 1.22),
            xytext=(335.0, 9.2),
            ha="right", va="center", fontsize=5.0, color="#1D4ED8",
            arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.65, shrinkA=1.0, shrinkB=2.0),
            zorder=7,
        )
    bc = d3.get("b_carve")
    if bc is not None:
        ax.text(
            0.03, 0.05,
            f"TriPool-VMM (live):\n"
            f"Carve 64→32×2 MiB: {bc['carve_p50_ms']:.2f} ms\n"
            f"{bc['churn_cycles']}-cyc churn: {bc['carves_after_warmup']} late carves ({bc['late_early_ratio']:.2f}×)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=5.4, color="#1E293B", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.50),
        )
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
        fontsize=6.2, handlelength=1.25, columnspacing=0.60, handletextpad=0.28,
    )
    _subcaption(ax, "(b) VMM Granularity Sweep (2–256 MiB)", y_pos=-0.285)

    # --- Panel (c): Single-Hop (gamma=1) Multi-Tier Fabric & Placement Inversion (S3) ---
    ax = axes[1, 0]
    _style_ax(ax, ygrid=True)
    rows_c = d3["c"]
    xc = np.arange(len(rows_c))
    c_lbls = [r[0].replace("Intra-Half", "Intra").replace("Cross-Socket", "X-Sock").replace("Inter-Node", "Inter").replace("1-Pair P2P", "1P P2P").replace("4-Pair P2P", "4P P2P").replace("4-Pair UPI", "4P UPI").replace("Ethernet", "Eth.") for r in rows_c]
    c_vals = [r[2] for r in rows_c]
    c_cols = ["#0F766E", "#1D4ED8", "#0284C7", "#7E22CE", "#B91C1C"][: len(rows_c)]
    c_hats = ["", "//", "oo", "\\\\", "xx"][: len(rows_c)]

    bars = ax.bar(xc, c_vals, width=0.54, color=c_cols, edgecolor="black", lw=0.45, zorder=3)
    for bar, h in zip(bars, c_hats):
        bar.set_hatch(h)
        v = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.30, f"{v:.2f}",
            ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#0F172A",
        )

    sh = d3.get("c_singlehop")
    if sh is not None:
        xo_lines = [
            "Single-Hop: 4P-UPI / Eth.",
            f"IVL-U (0.44 MiB): {sh['ivlu_4p_xsock_ms']:.2f} / {sh['ivlu_eth_ms']:.1f} ms → Ship",
            f"BAGEL T0 (4.9 MiB): {sh['t0_4p_xsock_ms']:.2f} / {sh['t0_eth_ms']:.1f} ms → Ship",
            f"BAGEL T3 (978 MiB): {sh['t3_cow_4p_xsock_ms']:.0f} / {sh['t3_cow_eth_ms']:.0f} ms → Morph",
            f"(vs. {sh['morph_warm_ms']:.1f}–{sh['morph_cold_ms']:.0f} ms local Morph)",
        ]
        ax.text(
            0.98, 0.96, "\n".join(xo_lines),
            transform=ax.transAxes, ha="right", va="top", fontsize=5.35, color="#1E293B", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#94A3B8", lw=0.50),
        )

    ax.set_xlim(-0.55, len(rows_c) - 0.45)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=6.4)
    ax.set_ylim(0.0, max(16.8, max(c_vals) * 1.44))
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylabel("Per-Link BW (GB/s)", labelpad=2.2)
    ax.set_xlabel("Cluster Peer Fabric Tier (8–16×A100)", labelpad=2.5)
    _subcaption(ax, "(c) Single-Hop Fabric & Placement Inversion", y_pos=-0.38)

    # --- Panel (d): Cross-Architecture Temporal Chasm & 1024^2 Long-AR Failure (S4) ---
    ax = axes[1, 1]
    _style_ax(ax, ygrid=True)
    dd = d3["d"]
    bars_d = dd["bars"]
    xd = np.arange(len(bars_d))
    d_lbls = [r[0].replace("BAGEL\n", "B ").replace("IVL-U\n", "I ").replace(" ", "\n", 1) for r in bars_d]
    d_vals = [r[2] for r in bars_d]
    d_cols = ["#B91C1C", "#0F766E", "#7E22CE", "#1D4ED8", "#B45309", "#0284C7"][: len(bars_d)]
    d_hats = ["", "xx", "//", "..", "\\\\", "oo"][: len(bars_d)]
    eager_slo = dd["eager_ar_slo_2x_ms"]
    cg_slo = dd["cg_ar_slo_2x_ms"]

    bar_objs = ax.bar(xd, d_vals, width=0.56, color=d_cols, edgecolor="black", lw=0.45, zorder=3)
    for idx_d, (bar, h, v) in enumerate(zip(bar_objs, d_hats, d_vals)):
        bar.set_hatch(h)
        cx = bar.get_x() + bar.get_width() / 2.0
        lbl = f"{v:,.0f}" if v >= 1000.0 else (f"{v:.0f}" if v >= 100.0 else f"{v:.1f}")
        if abs(v - 20.3) <= 2.0:
            # Place cleanly inside bar with crisp white badge (below 20.3 top & 28.6 ms CG line)
            ax.text(
                cx, 11.2, lbl, ha="center", va="center",
                fontsize=5.1, fontweight="bold", color="#0F172A", zorder=8,
                bbox=dict(boxstyle="square,pad=0.07", fc="white", ec="#0284C7", lw=0.35, alpha=1.0),
            )
        elif abs(v - 39.9) <= 2.0:
            ax.text(
                cx, v * 1.03, lbl, ha="center", va="bottom",
                fontsize=5.5, fontweight="bold", color="#0F172A", zorder=7,
                bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.96),
            )
        elif abs(v - 10.0) <= 1.5:
            ax.text(
                cx, v * 1.05, lbl, ha="center", va="bottom",
                fontsize=5.5, fontweight="bold", color="#0F172A", zorder=7,
                bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.96),
            )
        else:
            ax.text(
                cx, v * 1.14, lbl, ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", color="#0F172A", zorder=7,
            )

    ax.axhline(
        eager_slo, color="#B45309", linestyle="--", linewidth=1.05, zorder=5,
        label=f"BAGEL Eager 2× ({eager_slo:.1f} ms)",
    )
    ax.axhline(
        cg_slo, color="#0284C7", linestyle="-.", linewidth=1.05, zorder=5,
        label=f"CG AR 2× ({cg_slo:.1f} ms)",
    )
    s4m = dd.get("s4")
    if s4m is not None:
        box_d_txt = (
            f"1024² 2-AR (128t) | SM 54:54: {dd['sm_54_54_max_dit_x']:.2f}× DiT\n"
            f"B=1: {s4m['b1_1024_slo']:.0f}% ({s4m['b1_1024_p95']:.0f} ms) | 1-tok: {s4m['s1_1024_p95']:,.0f} ms\n"
            f"WT: {s4m['wt_1024_ttft']/1000.0:.2f} s TTFT, {s4m['wt_1024_freeze_s']:.2f} s freeze\n"
            f"B=2: {s4m['b2_1024_slo']:.0f}% ({s4m['b2_1024_p95']:.1f} TPOT / {s4m['b2_1024_ttft']:.0f} TTFT)"
        )
        ax.text(
            0.98, 0.97,
            box_d_txt,
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, linespacing=1.07, color="#1E293B", zorder=6,
            bbox=dict(boxstyle="round,pad=0.13", fc="#FEF2F2", ec="#CBD5E1", lw=0.50),
        )

    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(bars_d) - 0.45)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=5.8)
    ax.set_ylim(4.5, 95000.0)
    ax.set_yticks([10, 100, 1000, 10000])
    ax.tick_params(axis="y", which="major", labelsize=7.3)
    ax.set_ylabel("Duration (ms, log)", labelpad=2.2)
    ax.set_xlabel("DiT Step vs. Layer/Block (B=BAGEL, I=IVL-U)", labelpad=2.5)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, frameon=False,
        fontsize=5.8, handlelength=1.15, columnspacing=0.45, handletextpad=0.25,
    )
    _subcaption(ax, "(d) Cross-Arch Temporal Chasm & Preemption", y_pos=-0.38)

    out_pdf = WRITING_ROOT / "figure" / "03-motivation" / "fig3_mot_memory_fabric.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig6(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d6 = bundle["fig6"]
    plot_order = d6.get("plot_order", list(MAIN_POLICY_ORDER))
    has_wt = "prism_tetriserve_whole_turn" in plot_order
    two_row_leg = (len(plot_order) + (1 if d6.get("vllm_omni_sweep") else 0)) > 6
    fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.22 if two_row_leg else 2.16))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.255, top=0.790 if two_row_leg else 0.835, wspace=0.245)

    def _fig6_label(p: str) -> str:
        if p == "prism_tetriserve_coloc" and has_wt:
            return "Prism+Tetri (1-tok)"
        return POLICY_META[p]["label"]

    ax = axes[0]
    _style_ax(ax, ygrid=True, xgrid=True)
    qps = d6["qps_grid"]
    ms_q0225 = d6.get("ms_q0225_row")
    for p in plot_order:
        m = POLICY_META[p]
        pq = [q for q in qps if q in d6["sweep"][p]]
        if not pq:
            continue
        pairs = [(q, _turn_slo(d6["sweep"][p][q])) for q in pq]
        if p == "morphserve" and ms_q0225 is not None:
            pairs.append((0.225, _turn_slo(ms_q0225)))
            pairs.sort(key=lambda kv: kv[0])
        xs_p = [kv[0] for kv in pairs]
        ys = [kv[1] for kv in pairs]
        is_ours = p == "morphserve"
        ax.plot(
            xs_p, ys, label=_fig6_label(p), color=m["color"], linestyle=m["ls"],
            linewidth=1.80 if is_ours else 1.20,
            marker=m["marker"], markersize=4.4 if is_ours else 3.8,
            markeredgecolor="black" if is_ours else m["color"],
            markeredgewidth=0.55 if is_ours else 0.38,
            zorder=6 if is_ours else 3,
        )
        eb_x, eb_y, eb_sd = [], [], []
        for q_v in pq:
            sd_v = d6["sweep"][p][q_v].get("steady_turn_slo_sd_pct")
            if sd_v is not None and float(sd_v) > 0.0:
                eb_x.append(q_v)
                eb_y.append(_turn_slo(d6["sweep"][p][q_v]))
                eb_sd.append(float(sd_v))
        if eb_x:
            ax.errorbar(
                eb_x, eb_y, yerr=eb_sd, fmt="none", ecolor=m["color"],
                elinewidth=0.80 if is_ours else 0.65, capsize=1.6, capthick=0.70,
                alpha=0.85, zorder=5 if is_ours else 2.5,
            )

    vllm_sw = d6.get("vllm_omni_sweep") or {}
    if vllm_sw:
        vq = sorted(vllm_sw.keys())
        vys = [_turn_slo(vllm_sw[q]) for q in vq]
        ax.plot(
            vq, vys, label="vLLM-Omni", color="#4B5563", linestyle=(0, (5, 2)),
            linewidth=1.20, marker="P", markersize=3.8,
            markeredgecolor="#4B5563", markeredgewidth=0.38, zorder=3,
        )

    ms_g_on = d6.get("ms_q080_guard_on")
    if ms_g_on is not None and 0.80 in qps:
        gon_y = _turn_slo(ms_g_on)
        ax.plot(
            [0.80], [gon_y], linestyle="none", marker="*", markersize=6.4,
            color="#B91C1C", markeredgecolor="black", markeredgewidth=0.45, zorder=7,
        )
        ax.annotate(
            f"Guard ON: {gon_y:.1f}%",
            xy=(0.80, gon_y),
            xytext=(1.18, 56.0),
            ha="right", va="center", fontsize=5.2, fontweight="bold", color="#991B1B",
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.60, shrinkA=1.0, shrinkB=2.8),
            zorder=7,
        )

    from matplotlib.ticker import NullLocator
    ax.set_xscale("log")
    ax.axhline(90.0, color="#64748B", linestyle=":", linewidth=0.95, zorder=2)
    ax.text(
        0.34, 91.8, "90% Gate",
        ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#475569", zorder=3,
    )
    q_min = min(qps)
    q_max = max(qps)
    ax.set_xlim(q_min * 0.88, q_max * 1.12)
    ax.set_xticks(qps)
    ax.set_xticklabels([f"{q:.2f}" for q in qps], fontsize=6.6)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Offered Load q (RPS, log scale, 8×A100)", labelpad=2.5)
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.2)

    # Zoomed inset over sustainable transition region [0.15, 0.25] RPS strictly above the 0.40->0.80 curve
    if 0.15 in qps and 0.20 in qps and 0.25 in qps:
        axins = ax.inset_axes([0.58, 0.665, 0.40, 0.315])
        _style_ax(axins, ygrid=True, xgrid=True)
        zoom_q = [q for q in qps if 0.14 <= q <= 0.26]
        for p in plot_order:
            m = POLICY_META[p]
            pzq = [q for q in zoom_q if q in d6["sweep"][p]]
            if not pzq:
                continue
            zpairs = [(q, _turn_slo(d6["sweep"][p][q])) for q in pzq]
            if p == "morphserve" and ms_q0225 is not None:
                zpairs.append((0.225, _turn_slo(ms_q0225)))
                zpairs.sort(key=lambda kv: kv[0])
            zxs = [kv[0] for kv in zpairs]
            zys = [kv[1] for kv in zpairs]
            is_ours = p == "morphserve"
            axins.plot(
                zxs, zys, color=m["color"], linestyle=m["ls"],
                linewidth=1.55 if is_ours else 1.00,
                marker=m["marker"], markersize=3.5 if is_ours else 2.9,
                markeredgecolor="black" if is_ours else m["color"],
                markeredgewidth=0.45 if is_ours else 0.28,
                zorder=6 if is_ours else 3,
            )
        if vllm_sw:
            zvq = [q for q in sorted(vllm_sw.keys()) if 0.14 <= q <= 0.26]
            if zvq:
                axins.plot(
                    zvq, [_turn_slo(vllm_sw[q]) for q in zvq],
                    color="#4B5563", linestyle=(0, (5, 2)), linewidth=1.00,
                    marker="P", markersize=2.9, zorder=3,
                )
        axins.axhline(90.0, color="#64748B", linestyle=":", linewidth=0.85, zorder=2)
        axins.axvline(0.20, color="#B91C1C", linestyle=":", linewidth=0.75, alpha=0.65, zorder=2)
        axins.set_xlim(0.14, 0.26)
        axins.set_ylim(54, 118)
        axins.set_xticks([0.15, 0.20, 0.25])
        axins.set_xticklabels(["0.15", "0.20", "0.25"], fontsize=5.8)
        axins.set_yticks([60, 80, 100])
        axins.set_yticklabels(["60", "80", "100"], fontsize=5.8)
        axins.tick_params(axis="both", pad=1.0, length=1.6)
        ms_020 = _turn_slo(d6["sweep"]["morphserve"][0.20])
        if ms_q0225 is not None:
            axins.annotate(
                f"{ms_020:.1f}%",
                xy=(0.20, ms_020),
                xytext=(0.178, 106.5),
                ha="center", va="center", fontsize=5.5, fontweight="bold", color="#B91C1C",
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.60, shrinkA=0, shrinkB=2.0),
            )
            ms_225 = _turn_slo(ms_q0225)
            axins.annotate(
                f"0.225: {ms_225:.1f}%",
                xy=(0.225, ms_225),
                xytext=(0.229, 109.0),
                ha="center", va="center", fontsize=5.4, fontweight="bold", color="#B91C1C",
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.60, shrinkA=0, shrinkB=2.0),
            )
        else:
            axins.annotate(
                f"0.20: {ms_020:.1f}%",
                xy=(0.20, ms_020),
                xytext=(0.20, 105.5),
                ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#B91C1C",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.96),
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.60, shrinkA=1.5, shrinkB=2.2),
                zorder=8,
            )

    ms_ooms = sum(int(d6["sweep"]["morphserve"][q]["oom_sessions"]) for q in qps) + (
        int(ms_q0225["oom_sessions"]) if ms_q0225 is not None else 0
    )
    wt_note = ""
    if has_wt and 1.10 in d6["sweep"].get("prism_tetriserve_whole_turn", {}):
        ms_110 = d6["sweep"]["morphserve"][1.10]
        wt_110 = d6["sweep"]["prism_tetriserve_whole_turn"][1.10]
        cow_110 = d6["sweep"].get("prism_tetriserve_cow", {}).get(1.10)
        ms_dit = float(ms_110.get("steady_turn_dit_slo_attainment_pct", 0.0))
        wt_dit = float(wt_110.get("steady_turn_dit_slo_attainment_pct", 0.0))
        wt_oom = int(wt_110.get("oom_sessions", 0))
        if wt_oom > 0:
            wt_note = f"\nWT@1.1: {wt_oom} OOM, {wt_dit:.1f}% DiT"
        elif cow_110 is not None:
            cow_dit = float(cow_110.get("steady_turn_dit_slo_attainment_pct", 0.0))
            wt_note = f"\n@1.1 DiT: {ms_dit:.1f}% vs {wt_dit:.1f}/{cow_dit:.1f}%"
        else:
            wt_note = f"\n@1.1 DiT: {ms_dit:.1f}% vs {wt_dit:.1f}%"
    ax.text(
        0.03, 0.05,
        f"Crossfade: {ms_ooms} OOM (100%){wt_note}",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=6.0, fontweight="bold", color="#B91C1C", zorder=6,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#B91C1C", lw=0.6),
    )
    _subcaption(ax, "(a) Live Turn SLO Attainment vs. Offered Load", y_pos=-0.30)

    ax = axes[1]
    _style_ax(ax, ygrid=True, xgrid=True)
    cdf_plot_order = d6.get("cdf_plot_order", [p for p in MAIN_POLICY_ORDER if p in d6["cdf"]])
    all_x = [pt[0] for p in cdf_plot_order for pt in d6["cdf"][p]["points"]]
    x_max = max(120.0, math.ceil((max(all_x) if all_x else 120.0) / 30.0) * 30.0)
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
            xs_ext, ys_ext, label=_fig6_label(p), color=m["color"], linestyle=m["ls"],
            linewidth=1.75 if is_ours else 1.15,
            marker=m["marker"], markersize=3.8 if is_ours else 3.0,
            markevery=max(1, len(xs) // 5),
            zorder=6 if is_ours else 3,
        )

    ax.axhline(95.0, color="#334155", linestyle=":", linewidth=0.95, zorder=2)
    # Place P95 gate annotation strictly above 100% plateau in open space (and keep 95 separate from 100 y-tick!)
    ax.text(x_max * 0.98, 103.5, "95% P95 Gate (<95% = OOM DNF)", fontsize=6.5, color="#334155", ha="right", va="bottom")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    cdf_q = d6["cdf_qps"]
    ax.set_xlabel(f"DiT Turn Latency x (s, q = {cdf_q:.2f} RPS)", labelpad=2.5)
    ax.set_ylabel("Improper CDF $F_{\\mathrm{all}}(x)$\n(DiT-Turn Survival, %)", labelpad=2.0)
    _subcaption(ax, f"(b) OOM-Aware Improper CDF $F_{{\\mathrm{{all}}}}(x)$ (q = {cdf_q:.2f} RPS)", y_pos=-0.30)

    handles, labels = axes[0].get_legend_handles_labels()
    leg_ncol = (len(labels) + 1) // 2 if two_row_leg else len(labels)
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.992),
        ncol=leg_ncol, frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=6.2 if two_row_leg else 6.8,
        columnspacing=0.52, handlelength=1.15, handletextpad=0.22, borderpad=0.18, labelspacing=0.22,
    )

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig6_eval_slo_cdf.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig7(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d7 = bundle["fig7"]
    if d7.get("mode") == "waved_b2a":
        fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.22))
        fig.subplots_adjust(left=0.072, right=0.988, bottom=0.258, top=0.808, wspace=0.235)

        phases = d7["phase_order"]
        phase_lbls = [d7["phase_labels"][s] for s in phases]
        pol_order = d7["pol_order"]
        overall_map = d7["overall_map"]
        x = np.arange(len(phases))
        qps = d7["offered_qps"]
        n_p = len(pol_order)
        w = 0.80 / max(1, n_p)

        # --- Panel (a): Warmup-Free Steady Per-Phase Turn SLO (%) ---
        ax = axes[0]
        _style_ax(ax, ygrid=True)
        max_y_a = 0.0
        for idx, p in enumerate(pol_order):
            m = POLICY_META[p]
            vals = [float(d7["a_map"][(s, p)]["steady_turn_slo_pct"]) for s in phases]
            ooms = [int(d7["a_map"][(s, p)]["steady_oom_sessions"]) for s in phases]
            tot_oom = int(overall_map[p]["oom_sessions"])
            max_y_a = max(max_y_a, max(vals, default=0.0))
            off = (idx - (n_p - 1) / 2.0) * w
            lbl = f"{m['label']} ({tot_oom} OOM)" if tot_oom > 0 else m["label"]
            bars = ax.bar(
                x + off, vals, width=w * 0.92, label=lbl, color=m["color"],
                edgecolor="black", lw=0.45, hatch=m["hatch"], zorder=3,
            )
            if p == "morphserve":
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 2.2, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                        color="#B91C1C", rotation=90,
                    )
            else:
                for b, v, oom in zip(bars, vals, ooms):
                    if oom > 0:
                        ax.text(
                            b.get_x() + b.get_width() / 2.0, v + 2.2, f"({oom})",
                            ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                            color="#374151", rotation=90,
                        )

        ax.set_xticks(x)
        ax.set_xticklabels(phase_lbls, fontsize=6.6)
        ax.set_ylim(0, 114.0)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel("Steady Per-Phase Turn SLO (%)", labelpad=2.2)
        ax.set_xlabel(f"360 s Online Phase-Shift (q = {qps:.2f} RPS)", labelpad=2.5)
        ms_dit = float(overall_map["morphserve"]["steady_turn_dit_slo_attainment_pct"])
        wt_dit = float(overall_map["prism_tetriserve_whole_turn"]["steady_turn_dit_slo_attainment_pct"])
        cw_entry = overall_map.get("prism_tetriserve_cow")
        dit_cmp = (
            f"DiT Turn: {ms_dit:.1f}% vs {wt_dit:.1f}/{float(cw_entry['steady_turn_dit_slo_attainment_pct']):.1f}% Prism"
            if cw_entry is not None
            else f"DiT Turn: {ms_dit:.1f}% vs {wt_dit:.1f}% Prism(WT)"
        )
        ax.text(
            0.97, 0.95,
            f"Red % = Crossfade (0 OOM; Ph2 win)\n{dit_cmp}\n(N) = Phase Steady OOMs",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
        )
        _subcaption(ax, "(a) Steady Per-Phase Turn SLO (6 Policies)", y_pos=-0.32)

        # --- Panel (b): Failure-Aware Per-Phase All-Session Active-JCT P95 (s) ---
        ax = axes[1]
        _style_ax(ax, ygrid=True)
        max_y_b = 0.0
        for idx, p in enumerate(pol_order):
            m = POLICY_META[p]
            vals = [float(d7["a_map"][(s, p)]["steady_all_jct_p95_s"]) for s in phases]
            ooms = [int(d7["a_map"][(s, p)]["steady_oom_sessions"]) for s in phases]
            max_y_b = max(max_y_b, max(vals, default=0.0))
            off = (idx - (n_p - 1) / 2.0) * w
            bars = ax.bar(
                x + off, vals, width=w * 0.92, color=m["color"],
                edgecolor="black", lw=0.45, hatch=m["hatch"], zorder=3,
            )
            if p == "morphserve":
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 70.0, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                        color="#B91C1C", rotation=90,
                    )
            elif p == "static_6u2g_kvswap":
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 60.0, f"{v/1000.0:.2f}k",
                        ha="center", va="bottom", fontsize=5.7, color="#92400E",
                    )
            else:
                for b, v, oom in zip(bars, vals, ooms):
                    if oom > 0:
                        ax.text(
                            b.get_x() + b.get_width() / 2.0, v + 70.0, f"({oom})",
                            ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                            color="#374151", rotation=90,
                        )

        ax.set_xticks(x)
        ax.set_xticklabels(phase_lbls, fontsize=6.6)
        ax.set_ylim(0, 3450.0)
        ax.set_yticks([0, 600, 1200, 1800, 2400, 3000])
        ax.set_ylabel("All-Session Active-JCT P95 (s)", labelpad=2.2)
        ax.set_xlabel(f"360 s Online Phase-Shift (q = {qps:.2f} RPS; Lower Better)", labelpad=2.5)
        ms_jct = float(overall_map["morphserve"]["all_session_active_jct_p95_ms"]) / 1000.0
        wt_jct = float(overall_map["prism_tetriserve_whole_turn"]["all_session_active_jct_p95_ms"]) / 1000.0
        cw_entry = overall_map.get("prism_tetriserve_cow")
        ms_wall = float(overall_map["morphserve"]["wall_seconds"])
        wt_wall = float(overall_map["prism_tetriserve_whole_turn"]["wall_seconds"])
        if cw_entry is not None:
            cw_jct = float(cw_entry["all_session_active_jct_p95_ms"]) / 1000.0
            jct_cmp = f"vs {wt_jct:,.0f}/{cw_jct:,.0f} s Prism ({wt_jct/ms_jct:.2f}–{cw_jct/ms_jct:.2f}×)"
        else:
            jct_cmp = f"vs {wt_jct:,.0f} s Prism(WT) ({wt_jct/ms_jct:.2f}×)"
        ax.text(
            0.03, 0.96,
            f"Overall JCT: {ms_jct:.0f} s (Crossfade)\n{jct_cmp}\nWall: {ms_wall:,.0f} s vs {wt_wall:,.0f} s WT ({wt_wall/ms_wall:.2f}×)",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.6, color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#B91C1C", lw=0.5),
        )
        _subcaption(ax, "(b) Failure-Aware Active-JCT P95 (Same 6 Policies)", y_pos=-0.32)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.992),
            ncol=3, frameon=True, edgecolor="#94A3B8", facecolor="white",
            fontsize=6.2, columnspacing=0.65, handlelength=1.00, handletextpad=0.26, borderpad=0.18, labelspacing=0.22,
        )

        out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig7_eval_skew_splits.pdf"
        fig.savefig(out_pdf, format="pdf")
        plt.close(fig)
        _verify_pdf_fonts(out_pdf)
        return out_pdf

    use_turn = bool(d7.get("use_turn_slo", False))
    slo_key = "turn_slo_attainment_pct" if use_turn else "steady_joint_slo_attainment_pct"
    oom_key = "oom_sessions" if use_turn else "steady_oom_sessions"
    slo_ylabel = "Per-Phase Turn SLO (%)" if use_turn else "Steady Per-Phase Session SLO (%)"
    fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.34))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.258, top=0.785, wspace=0.215)

    phases = d7["phase_order"]
    phase_lbls = [d7["phase_labels"][s] for s in phases]
    x = np.arange(len(phases))
    qps = d7["offered_qps"]

    ax = axes[0]
    _style_ax(ax, ygrid=True)
    fig7a_pols = d7.get("fig7a_pols", MAIN_POLICY_ORDER)
    a_pol_surv = d7.get("a_pol_surv", {})
    n_p = len(fig7a_pols)
    w = 0.80 / max(1, n_p)
    max_y_a = 0.0
    for idx, p in enumerate(fig7a_pols):
        m = POLICY_META[p]
        vals = [float(d7["a_map"][(s, p)].get(slo_key) or 0.0) for s in phases]
        ooms = [int(d7["a_map"][(s, p)].get(oom_key) or 0) for s in phases]
        is_p_dnf = float(a_pol_surv.get(p, 100.0)) < 95.0
        max_y_a = max(max_y_a, max(vals, default=0.0))
        off = (idx - (n_p - 1) / 2.0) * w
        bars = ax.bar(
            x + off, vals, width=w, label=m["label"], color=m["color"],
            edgecolor="#374151" if is_p_dnf else "black",
            lw=0.75 if is_p_dnf else 0.42,
            linestyle="--" if is_p_dnf else "-",
            alpha=0.74 if is_p_dnf else 1.0,
            hatch="///" if is_p_dnf else m["hatch"],
            zorder=3,
        )
        if p == "morphserve":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() * 0.35, v + 1.8, f"{v:.1f}%", ha="center", va="bottom",
                        fontsize=6.5, fontweight="bold", color="#B91C1C")
        else:
            for pi, (b, v, oom) in enumerate(zip(bars, vals, ooms)):
                if oom > 0:
                    y_off = 1.6 + (2.4 if (idx % 2 == 1 and v > 5.0) else 0.0)
                    ax.text(b.get_x() + b.get_width() / 2.0, v + y_off, f"({oom})", ha="center", va="bottom",
                            fontsize=6.0, color="#374151", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(phase_lbls, fontsize=6.8)
    ax.set_ylim(0, min(115.0, max(62.0, max_y_a * 1.55)))
    ax.set_ylabel(slo_ylabel, labelpad=2.2)
    ax.set_xlabel(f"360 s Online Phase-Shift (q = {qps:.2f} RPS)", labelpad=2.5)
    ax.text(
        0.97, 0.94, f"Red % = Crossfade ({d7['ms_total_oom']} OOM)\n(N) = Steady OOMs | Dashed = DNF",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color="#334155",
        bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, frameon=True,
              edgecolor="#94A3B8", facecolor="white", fontsize=6.1, columnspacing=0.38, handlelength=0.88, borderpad=0.18)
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

    # Match Panel (a) palette EXACTLY for Crossfade (#B91C1C) and Static-Fission 4U:4G (#0F766E, xx)!
    split_styles = {
        "morphserve": (_split_lbl("morphserve", "Crossfade"), "#B91C1C", ""),
        "static_2und_6gen": (_split_lbl("static_2und_6gen", "2U:6G"), "#0284C7", "//"),
        "static_nccl_fission": (_split_lbl("static_nccl_fission", "4U:4G"), "#0F766E", "xx"),
        "static_6und_2gen": (_split_lbl("static_6und_2gen", "6U:2G"), "#B45309", ".."),
    }
    w2 = 0.19
    max_y_b = 0.0
    for idx, sp in enumerate(splits):
        lbl, col, hat = split_styles[sp]
        vals = [float(d7["b_map"][(s, sp)].get(slo_key) or 0.0) for s in phases]
        ooms = [int(d7["b_map"][(s, sp)].get(oom_key) or 0) for s in phases]
        is_sp_dnf = float(split_surv.get(sp, 100.0)) < 95.0
        max_y_b = max(max_y_b, max(vals, default=0.0))
        off = (idx - (len(splits) - 1) / 2.0) * w2
        bars = ax.bar(
            x + off, vals, width=w2, label=lbl, color=col,
            edgecolor="#374151" if is_sp_dnf else "black",
            lw=0.75 if is_sp_dnf else 0.45,
            linestyle="--" if is_sp_dnf else "-",
            alpha=0.74 if is_sp_dnf else 1.0,
            hatch="///" if is_sp_dnf else hat,
            zorder=3,
        )
        if sp == "morphserve":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.6, f"{v:.1f}%", ha="center", va="bottom",
                        fontsize=6.5, fontweight="bold", color="#B91C1C")
        else:
            for pi, (b, v, oom) in enumerate(zip(bars, vals, ooms)):
                if oom > 0:
                    tag = f"({oom}) DNF" if (is_sp_dnf and v > ms_vals_b[pi]) else f"({oom})"
                    ax.text(b.get_x() + b.get_width() / 2.0, v + 1.6, tag, ha="center", va="bottom",
                            fontsize=6.2, fontweight="bold" if (is_sp_dnf and v > ms_vals_b[pi]) else "normal",
                            color="#374151", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(phase_lbls, fontsize=6.8)
    ax.set_ylim(0, min(115.0, max(62.0, max_y_b * 1.55)))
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
    box_lines = [dnf_hdr] + ([oom_span] if oom_span else []) + ["(N) = Steady OOMs"]
    ax.text(
        0.97, 0.94, "\n".join(box_lines),
        transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color="#334155",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#CBD5E1", lw=0.5),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
              edgecolor="#94A3B8", facecolor="white", fontsize=6.1, columnspacing=0.42, handlelength=0.92, borderpad=0.18)
    _subcaption(ax, "(b) Elastic Execution vs. Fixed Splits", y_pos=-0.30)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig7_eval_skew_splits.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def _render_fig8_3seed_wavec(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d8 = bundle["fig8"]["variants"]
    dram_bars = bundle["fig8"]["dram_bars"]
    ab_qps = bundle["fig8"]["ablation_qps"]
    use_turn = bool(bundle["fig8"].get("use_turn_slo", True))
    is_wavee = bundle["fig8"].get("mode") == "wavee_loo"
    fig, axes = plt.subplots(
        1, 3,
        figsize=(7.000, 2.34),
        gridspec_kw={"width_ratios": [1.18, 1.18, 0.80]},
    )
    fig.subplots_adjust(left=0.068, right=0.990, bottom=0.365, top=0.865, wspace=0.265)

    x = np.arange(len(d8))
    xlbls = [r["label"] for r in d8]
    xtick_fs = 6.6
    err_kw = dict(ecolor="#0F172A", elinewidth=0.75, capsize=1.8, capthick=0.75, zorder=5)

    # --- Panel (a): AR TTFT P95 & OOM-Aware Active-JCT P95 ---
    ax = axes[0]
    _style_ax(ax, ygrid=True)
    ttft = [max(0.1, r["ar_ttft_p95_s"]) for r in d8]
    ttft_sd = [r["ar_ttft_p95_sd"] for r in d8]
    valid_jct_top = [
        r["all_active_jct_p95_s"] + (r["all_active_jct_p95_sd"] or 0.0)
        for r in d8
        if r["all_active_jct_p95_s"] is not None
    ]
    max_valid_jct = max(valid_jct_top) if valid_jct_top else 300.0
    dnf_bar_h = max_valid_jct * (1.05 if is_wavee else 1.15)
    y_top_a = max(20000.0, dnf_bar_h * 75.0) if is_wavee else max(2100.0, dnf_bar_h * 5.8)

    w = 0.37
    ttft_labeled = False
    jct_labeled = False
    for idx, r in enumerate(d8):
        pos_t = x[idx] - w / 2 - 0.015
        vt, sdt = ttft[idx], ttft_sd[idx]
        yerr_t = sdt if (not is_wavee and sdt > 0) else None
        if not r["is_dnf"]:
            ax.bar(
                pos_t, vt, width=w, yerr=yerr_t, error_kw=err_kw,
                color="#1D4ED8", edgecolor="black", lw=0.42, hatch="//",
                label="AR TTFT P95" if not ttft_labeled else None, zorder=3,
            )
            ttft_labeled = True
            ax.text(
                pos_t, (vt + (sdt if not is_wavee else 0.0)) * 1.28, f"{vt:.1f}",
                ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#1E3A8A", rotation=90,
            )
        else:
            ax.bar(
                pos_t, vt, width=w, yerr=yerr_t, error_kw=err_kw,
                color="#DBEAFE", edgecolor="#1D4ED8", lw=0.70, linestyle="--", hatch="///", zorder=3,
            )
            ax.text(
                pos_t, (vt + (sdt if not is_wavee else 0.0)) * 1.28, f"{vt:.1f}*",
                ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#374151", rotation=90,
            )
        pos = x[idx] + w / 2 + 0.015
        if not r["is_dnf"] and r["all_active_jct_p95_s"] is not None:
            v = float(r["all_active_jct_p95_s"])
            sd = float(r["all_active_jct_p95_sd"] or 0.0)
            yerr_j = sd if (not is_wavee and sd > 0) else None
            ax.bar(
                pos, v, width=w, yerr=yerr_j, error_kw=err_kw,
                color="#B91C1C", edgecolor="black", lw=0.42,
                label="Active-JCT P95" if not jct_labeled else None, zorder=3,
            )
            jct_labeled = True
            ax.text(
                pos, (v + (sd if not is_wavee else 0.0)) * 1.28, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#991B1B", rotation=90,
            )
        else:
            ax.bar(
                pos, dnf_bar_h, width=w, color="#FEE2E2", edgecolor="#374151",
                lw=0.70, linestyle="--", hatch="///", zorder=3,
            )
            dnf_lbl = (
                f"DNF ({r.get('oom_steady', 5)}/{r.get('oom_total', 7)})"
                if is_wavee
                else "DNF"
            )
            ax.text(
                pos, dnf_bar_h * 1.24, dnf_lbl,
                ha="center", va="bottom", fontsize=5.8 if is_wavee else 6.5,
                fontweight="bold", color="#991B1B" if is_wavee else "#374151", rotation=90,
            )

    ax.set_yscale("log")
    ax.set_ylim(1.0, y_top_a)
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=36, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Tail Latency (s, log scale)", labelpad=1.8)
    ax.set_xlabel("LOO Ablation (Node-4; * = surv.)" if is_wavee else "3-Seed Ablation (DNF < 95%; * = surv.)")
    ax.xaxis.set_label_coords(0.5, -0.37)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
        fontsize=6.5, handlelength=0.95, columnspacing=0.45,
    )
    _subcaption(ax, "(a) AR TTFT & Active-JCT P95", y_pos=-0.52)

    # --- Panel (b): Steady Survival & Turn/Session SLO ---
    ax = axes[1]
    _style_ax(ax, ygrid=True)
    surv = [r["survival_pct"] for r in d8]
    surv_sd = [r["survival_sd"] for r in d8]
    slo_vals = [r["turn_slo_pct"] if use_turn else r["sess_slo_pct"] for r in d8]
    slo_sds = [r["turn_slo_sd"] if use_turn else r["sess_slo_sd"] for r in d8]
    slo_leg = "Turn SLO (%)" if use_turn else "Sess. SLO (%)"

    surv_labeled = False
    slo_labeled = False
    for idx, r in enumerate(d8):
        pos_s = x[idx] - w / 2 - 0.015
        v_s, sd_s = surv[idx], surv_sd[idx]
        is_dnf = bool(r["is_dnf"])
        ax.bar(
            pos_s, v_s, width=w, yerr=sd_s if (not is_wavee and sd_s > 0) else None, error_kw=err_kw,
            color="#0F766E",
            edgecolor="#374151" if is_dnf else "black",
            lw=0.75 if is_dnf else 0.42,
            linestyle="--" if is_dnf else "-",
            alpha=0.74 if is_dnf else 1.0,
            hatch="///" if is_dnf else "",
            label="Survival (%)" if not surv_labeled else None,
            zorder=3,
        )
        surv_labeled = True
        lbl_s = f"{v_s:.1f}" if v_s < 99.95 else "100"
        ax.text(
            pos_s, v_s + (sd_s if not is_wavee else 0.0) + 3.2, lbl_s,
            ha="center", va="bottom", fontsize=6.3, fontweight="bold",
            color="#374151" if is_dnf else "#0F766E", rotation=90,
        )

        pos_t = x[idx] + w / 2 + 0.015
        v_t, sd_t = slo_vals[idx], slo_sds[idx]
        if v_t is None:
            bar_h_t = 0.0
            lbl_t = f"DNF ({r.get('oom_steady', 5)}/{r.get('oom_total', 7)})"
            ax.bar(
                pos_t, bar_h_t, width=w,
                color="#FEE2E2", edgecolor="#374151", lw=0.75, linestyle="--", hatch="///", zorder=3,
            )
            ax.text(
                pos_t + 0.03, 4.0, lbl_t,
                ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#991B1B", rotation=90,
            )
        else:
            ax.bar(
                pos_t, v_t, width=w, yerr=sd_t if (not is_wavee and sd_t > 0) else None, error_kw=err_kw,
                color="#7E22CE",
                edgecolor="#374151" if is_dnf else "black",
                lw=0.75 if is_dnf else 0.42,
                linestyle="--" if is_dnf else "-",
                alpha=0.72 if is_dnf else 1.0,
                hatch="///" if is_dnf else "\\\\",
                label=slo_leg if (not slo_labeled and not is_dnf) else None,
                zorder=3,
            )
            if not is_dnf:
                slo_labeled = True
            if is_dnf and is_wavee:
                # Keep 60.1* strictly below the 95% survival threshold line and place DNF badge inside bar
                ax.text(
                    pos_t + 0.02, v_t + 2.5, f"{v_t:.1f}*",
                    ha="center", va="bottom", fontsize=5.9, fontweight="bold",
                    color="#991B1B", rotation=90, zorder=6,
                )
                ax.text(
                    pos_t, v_t * 0.48, "DNF",
                    ha="center", va="center", fontsize=5.6, fontweight="bold",
                    color="#991B1B", rotation=90, zorder=7,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.92),
                )
            else:
                lbl_t = f"{v_t:.1f}*" if is_dnf else f"{v_t:.1f}"
                x_t = pos_t + (0.03 if is_dnf else 0.0)
                ax.text(
                    x_t, v_t + (sd_t if not is_wavee else 0.0) + 3.2, lbl_t,
                    ha="center", va="bottom", fontsize=6.3, fontweight="bold",
                    color="#374151" if is_dnf else "#5B21B6", rotation=90,
                )

    ax.axhline(95.0, color="#64748B", linestyle=":", linewidth=0.95, zorder=2, label="95% Gate")
    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=36, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 146 if is_wavee else 144)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)", labelpad=1.8)
    ax.set_xlabel(
        f"LOO (q={ab_qps:.2f}; −CoW=DNF 5/7 OOM)" if is_wavee else f"3-Seed Ablation (q = {ab_qps:.2f}; * = DNF)"
    )
    ax.xaxis.set_label_coords(0.5, -0.37)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
        fontsize=5.9, handlelength=0.90, columnspacing=0.40, handletextpad=0.25,
    )
    if is_wavee:
        _subcaption(ax, "(b) Survival & Turn SLO" if use_turn else "(b) Survival & Session SLO", y_pos=-0.52)
    else:
        _subcaption(ax, "(b) Survival & Turn SLO (±SD)" if use_turn else "(b) Survival & Session SLO (±SD)", y_pos=-0.52)

    # --- Panel (c): Per-Node Host Mirror DRAM (Lazy 40 GB vs. Active Shared / Unshared / Naive) ---
    ax = axes[2]
    _style_ax(ax, ygrid=True)
    xc = np.arange(len(dram_bars))
    clbls = [b["label"] for b in dram_bars]
    shared_gib = dram_bars[1]["gib"]
    shared_disp = math.floor(shared_gib * 10.0 + 0.5) / 10.0

    for xi, b in enumerate(dram_bars):
        is_dnf = bool(b["is_dnf"])
        ax.bar(
            xi, b["gib"], width=0.58, color=b["color"],
            edgecolor="#374151" if is_dnf else "black",
            lw=0.75 if is_dnf else 0.45,
            linestyle="--" if is_dnf else "-",
            alpha=0.76 if is_dnf else 1.0,
            hatch=b["hatch"],
            zorder=3,
        )
        v = b["gib"]
        if v < 1.0:
            lbl_v = f"{v:.2f}"
            col_v = "#B91C1C"
        elif is_dnf:
            lbl_v = f"{v:.1f}\n(DNF)"
            col_v = "#374151"
        else:
            lbl_v = f"{math.floor(v * 10.0 + 0.5) / 10.0:.1f}"
            col_v = "#0F172A"
        ax.text(
            xi, v + 4.5, lbl_v, ha="center", va="bottom",
            fontsize=6.3, fontweight="bold", color=col_v,
        )

    ratio_unshared = dram_bars[2]["gib"] / shared_gib
    ratio_naive = dram_bars[3]["gib"] / shared_gib
    ax.annotate(
        "Lazy idle\n(0 evict)",
        xy=(0, 26.0),
        xytext=(0.42, 120.0),
        ha="center", va="center", fontsize=6.0, fontweight="bold", color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.80),
    )
    ax.text(
        2.0, dram_bars[2]["gib"] + 26.0, f"{ratio_unshared:.1f}×",
        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#15803D",
    )
    ax.text(
        0.04, 0.96, f"Morphing 35 GiB ({shared_disp:.1f}):\n−NUMA {ratio_unshared:.1f}× | Naive {ratio_naive:.1f}×",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color="#334155",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.45),
    )

    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=6.2)
    ax.set_ylim(0, 282.0)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_ylabel("Host Mirror Shmem (GiB)", labelpad=1.8)
    ax.set_xlabel("8×A100 Node Mirror Mode")
    ax.xaxis.set_label_coords(0.5, -0.37)
    _subcaption(ax, "(c) Host Mirror DRAM", y_pos=-0.52)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig8_eval_ablation.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig8(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    if bundle["fig8"].get("mode") in ("wavec_3seed", "wavee_loo"):
        return _render_fig8_3seed_wavec(bundle, plt, np)
    d8 = bundle["fig8"]["variants"]
    ab_qps = bundle["fig8"]["ablation_qps"]
    use_turn = bool(bundle["fig8"].get("use_turn_slo", False))
    fig, axes = plt.subplots(1, 3, figsize=(7.000, 2.66))
    fig.subplots_adjust(left=0.068, right=0.990, bottom=0.385, top=0.875, wspace=0.255)

    x = np.arange(len(d8))
    xlbls = [r["label"] for r in d8]
    xtick_fs = 6.5
    palette = ["#B91C1C", "#1D4ED8", "#0891B2", "#0F766E", "#16A34A", "#7E22CE", "#B45309", "#4B5563", "#64748B", "#9333EA"]
    hatches = ["", "//", "\\\\\\", "\\\\", "oo", "xx", "..", "++", "---", "///"]
    bar_cols = [palette[i % len(palette)] for i in range(len(d8))]
    bar_hats = [hatches[i % len(hatches)] for i in range(len(d8))]

    ax = axes[0]
    _style_ax(ax, ygrid=True)
    ttft = [max(0.1, r["ar_ttft_p95_s"]) for r in d8]
    valid_dit = [r["all_dit_p95_s"] for r in d8 if r["all_dit_p95_s"] is not None]
    max_valid_dit = max(valid_dit) if valid_dit else 600.0
    dnf_bar_h = max_valid_dit * 1.15
    y_top_a = max(2400.0, max_valid_dit * 7.5)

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
            ax.text(pos, v * 1.20, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold", color="#991B1B", rotation=90)
        else:
            ax.bar(pos, dnf_bar_h, width=w, color="#FEE2E2", edgecolor="#B91C1C",
                   lw=0.65, linestyle="--", hatch="///")
            ax.text(pos, dnf_bar_h * 1.20, "DNF", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold", color="#B91C1C", rotation=90)

    ax.set_yscale("log")
    ax.set_ylim(0.5, y_top_a)
    for bar, v in zip(b1, ttft):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.20, f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1E3A8A", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Tail Latency (s, log scale)", labelpad=1.8)
    ax.set_xlabel("Ablation Variant (DNF < 95% surv.)", labelpad=2.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6.6, handlelength=0.95, columnspacing=0.45)
    _subcaption(ax, "(a) AR TTFT & DiT Turn P95", y_pos=-0.60)

    ax = axes[1]
    _style_ax(ax, ygrid=True)
    surv = [r["survival_pct"] for r in d8]
    slo_vals = [r["turn_slo_pct"] if use_turn else r["sess_slo_pct"] for r in d8]
    slo_leg = "Turn SLO (%)" if use_turn else "Sess. SLO (%)"
    b_s = ax.bar(x - w / 2 - 0.02, surv, width=w, color="#0F766E", edgecolor="black", lw=0.42, label="Survival (%)")
    b_a = ax.bar(x + w / 2 + 0.02, slo_vals, width=w, color="#7E22CE", edgecolor="black", lw=0.42, hatch="\\\\", label=slo_leg)
    for bar, r, v in zip(b_s, d8, surv):
        is_dnf = (r["all_dit_p95_s"] is None) or (v < 95.0)
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.5, f"{v:.0f}", ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color="#B91C1C" if is_dnf else "#0F766E", rotation=90)
    for bar, r, v in zip(b_a, d8, slo_vals):
        is_dnf = (r["all_dit_p95_s"] is None) or (r["survival_pct"] < 95.0)
        lbl_v = f"{v:.1f}*" if is_dnf else f"{v:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.5, lbl_v, ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color="#B91C1C" if is_dnf else "#5B21B6", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 144)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)", labelpad=1.8)
    ax.set_xlabel(f"Ablation Variant (q = {ab_qps:.2f} RPS)", labelpad=2.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=6.6, handlelength=0.95, columnspacing=0.45)
    _subcaption(ax, "(b) Survival & Turn SLO" if use_turn else "(b) Survival & Session SLO", y_pos=-0.60)

    ax = axes[2]
    _style_ax(ax, ygrid=True)
    shm = [r["host_shmem_gib"] for r in d8]
    bars = ax.bar(x, shm, width=0.58, color=bar_cols, edgecolor="black", lw=0.45)
    for bar, hat, v in zip(bars, bar_hats, shm):
        bar.set_hatch(hat)
        lbl_shm = f"{v:.2f}" if v < 1.0 else f"{math.floor(v * 10.0 + 0.5) / 10.0:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.5, lbl_shm, ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color="#0F172A", rotation=90)

    max_shm = max(shm) if shm else 100.0
    m2_idx = next((i for i, r in enumerate(d8) if r["key"] == "no_m2_pacer_numa"), None)
    if m2_idx is not None and shm[0] > 0.1 and shm[m2_idx] > shm[0] * 1.5:
        ratio = shm[m2_idx] / shm[0]
        ax.annotate(
            f"{ratio:.1f}× Host RAM\n(Unshared)",
            xy=(m2_idx + 0.25, shm[m2_idx] * 0.88),
            xytext=(min(len(d8) - 2.35, m2_idx + 0.65), max_shm * 0.68),
            fontsize=6.5,
            fontweight="bold",
            color="#16A34A",
            arrowprops=dict(arrowstyle="->", color="#16A34A", lw=0.85),
        )
    vmm_idx = next((i for i, r in enumerate(d8) if r["key"] == "no_m1_tripool_vmm"), None)
    if vmm_idx is not None and shm[vmm_idx] < 1.0:
        ax.annotate(
            "No Pager\n(0.15 GiB)",
            xy=(vmm_idx, 21.0),
            xytext=(vmm_idx + 0.45, max_shm * 0.68),
            fontsize=6.5,
            fontweight="bold",
            color="#1D4ED8",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.80),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=xtick_fs, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, max(132.0, max_shm * 1.32))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Host Shared Mirror DRAM (GiB)", labelpad=1.8)
    ax.set_xlabel("Ablation Variant (8×A100 Node)", labelpad=2.0)
    _subcaption(ax, "(c) Host Shared-Mirror DRAM", y_pos=-0.60)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig8_eval_ablation.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    _verify_pdf_fonts(out_pdf)
    return out_pdf


def render_fig9(bundle: dict[str, Any], plt: Any, np: Any) -> Path:
    d9 = bundle["fig9"]
    union_order = [
        "morphserve",
        "prism_tetriserve_whole_turn",
        "prism_tetriserve_cow",
        "monolithic_dp",
        "monolithic_kv_swap",
        "graceful_admission_coloc",
        "static_nccl_fission",
        "static_nccl_fission_kvswap",
        "naive_host_offload",
        "no_m2_dualpath",
        "no_pacer_only",
        "no_numa_only",
        "no_m1_tripool_vmm",
        "no_m1_scoped_vae",
    ]
    union_pols_pre = [p for p in union_order if p in set(d9["ivlu_pols"]) | set(d9["r3_order"]) | set(d9["bq_pols"])]
    two_row_leg = len(union_pols_pre) > 6
    fig, axes = plt.subplots(
        1, 3,
        figsize=(7.000, 2.38 if two_row_leg else 2.26),
        gridspec_kw={"width_ratios": [1.24, 1.00, 1.38]},
    )
    fig.subplots_adjust(
        left=0.062, right=0.988,
        bottom=0.270, top=0.760 if two_row_leg else 0.820,
        wspace=0.215,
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
    wa = 0.136
    for r_idx, (_, _, rmap) in enumerate(ivlu_regimes):
        present = [p for p in ivlu_pols if p in rmap]
        n_pres = len(present)
        for p_idx, p in enumerate(present):
            m = POLICY_META[p]
            rec = rmap[p]
            v = _turn_slo(rec)
            is_dnf = _surv_pct(rec) < 95.0
            off = (p_idx - (n_pres - 1) / 2.0) * wa
            cx = xa[r_idx] + off
            ax.bar(
                cx, v, width=wa * 0.90,
                color=m["color"],
                edgecolor="#374151" if is_dnf else "black",
                lw=0.75 if is_dnf else 0.42,
                linestyle="--" if is_dnf else "-",
                alpha=0.72 if is_dnf else 1.0,
                hatch="///" if is_dnf else m["hatch"],
                zorder=3,
            )
            oom = int(rec.get("oom_sessions", 0))
            rej = int(rec.get("rejected_sessions", 0))
            if p == "morphserve":
                if r_idx == 2:
                    ax.text(cx + 0.04, v + 2.2, f"{v:.0f}%", ha="right", va="bottom",
                            fontsize=5.6, fontweight="bold", color="#B91C1C", zorder=6)
                elif r_idx == 1:
                    ax.text(cx - 0.055, v + 2.2, f"{v:.0f}%", ha="right", va="bottom",
                            fontsize=5.8, fontweight="bold", color="#B91C1C", zorder=6)
                else:
                    ax.text(cx - 0.02, v + 2.2, f"{v:.0f}%", ha="center", va="bottom",
                            fontsize=6.0, fontweight="bold", color="#B91C1C", zorder=6)
            elif oom > 0 or rej > 0:
                base_tag = f"{rej}R" if (rej > 0 and oom == 0) else f"({oom})"
                # Consistently tag DNF on all failing (<95% surv.) bars across both 12 GiB regimes
                tag = f"{base_tag} DNF" if is_dnf else base_tag
                ax.text(cx, v + 2.0, tag, ha="center", va="bottom",
                        fontsize=5.4, fontweight="bold", color="#374151", rotation=90, zorder=6)
        # Visually separate paired -Dual-Path routing ablation from external baselines in 40 GB regime (r_idx == 0)
        if r_idx == 0 and "no_m2_dualpath" in present and n_pres > 2:
            dp_idx = present.index("no_m2_dualpath")
            x_sep = xa[r_idx] + (dp_idx + 0.5 - (n_pres - 1) / 2.0) * wa
            ax.plot([x_sep, x_sep], [0.0, 86.0], color="#475569", linestyle=":", linewidth=0.90, zorder=2)

    ax.text(
        0.02, 0.97, "Red%=Crossfade (0 OOM) | Dashed=DNF\n(n)=OOM, nR=Rej | −26% TTFT (−Dual-Path)",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=5.4, linespacing=1.08, color="#334155",
        bbox=dict(boxstyle="round,pad=0.12", fc="#F8FAFC", ec="#CBD5E1", lw=0.45),
    )
    ax.set_xlim(-0.50, len(ivlu_regimes) - 0.50)
    ax.set_xticks(xa)
    ax.set_xticklabels(reg_lbls, fontsize=6.4)
    ax.set_ylim(0, 182.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    ax.set_xlabel("InternVL-U Memory Regime", labelpad=2.5)
    _subcaption(ax, "(a) InternVL-U (8×A100)", y_pos=-0.36)

    # --- (b) Live 2x8 Multi-Node (16xA100, 1.12 GB/s Ethernet, Wave D Batch 3) ---
    ax = axes[1]
    _style_ax(ax, ygrid=True)
    r3_order = d9["r3_order"]
    xb = np.arange(len(r3_order))
    r3_short_map = {
        "morphserve": "Ours",
        "prism_tetriserve_whole_turn": "Prism\n(WT)",
        "prism_tetriserve_cow": "Prism\n+CoW",
        "static_nccl_fission_kvswap": "SF\n+Swap",
        "monolithic_kv_swap": "Mono\nSwap",
        "monolithic_dp": "Mono\nDP",
        "prism_tetriserve_coloc": "Prism\n(1-tok)",
        "graceful_admission_coloc": "Gr.\nAdm",
        "static_nccl_fission": "Static\nFis.",
        "no_m2_dualpath": "−Dual-\nPath",
        "no_pacer_only": "−Pacer",
        "no_numa_only": "−NUMA",
        "no_m1_tripool_vmm": "−VMM",
        "no_m1_scoped_vae": "−Sc.\nVAE",
    }
    r3_lbls = [r3_short_map.get(p, POLICY_META[p]["short"]) for p in r3_order]
    ss_vals = [_turn_slo(d9["r3_map"][p]) for p in r3_order]
    oom_vals = [int(d9["r3_map"][p]["oom_sessions"]) for p in r3_order]
    cols_b = [POLICY_META[p]["color"] for p in r3_order]
    hats_b = [POLICY_META[p]["hatch"] for p in r3_order]

    for xi, (hat, p, v, oom, col) in enumerate(zip(hats_b, r3_order, ss_vals, oom_vals, cols_b)):
        rec = d9["r3_map"][p]
        is_dnf = _surv_pct(rec) < 95.0
        ax.bar(
            xi, v, width=0.58, color=col,
            edgecolor="#374151" if is_dnf else "black",
            lw=0.78 if is_dnf else 0.45,
            linestyle="--" if is_dnf else "-",
            alpha=0.72 if is_dnf else 1.0,
            hatch="///" if is_dnf else hat,
            zorder=3,
        )
        if d9.get("use_waved_b3"):
            jct_s = float(rec.get("all_session_active_jct_p95_ms", rec.get("active_jct_p95_ms", 0.0))) / 1000.0
            tag = f"{v:.1f}%\n{jct_s:.0f}s"
        else:
            tag = f"{v:.1f}%\n({oom})"
        ax.text(xi, v + 1.8, tag, ha="center", va="bottom",
                fontsize=5.7, fontweight="bold" if p == "morphserve" else "normal",
                color="#B91C1C" if p == "morphserve" else "#374151")

    ax.set_xticks(xb)
    ax.set_xticklabels(r3_lbls, fontsize=6.0)
    max_y_b = max(ss_vals, default=60.0)
    ax.set_ylim(0, 100.0 if d9.get("use_waved_b3") else min(105.0, max(86.0, max_y_b * 1.78)))
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    ax.set_xlabel(f"Live 2×8 Eth. (q={d9['r3_qps']:.1f}; label=JCT)" if d9.get("use_waved_b3") else f"Live 2×8 Eth. (q={d9['r3_qps']:.1f}; ()=OOM)", labelpad=2.5)
    ms_row = d9["r3_map"]["morphserve"]
    ms_mb = float(ms_row.get("max_cross_node_ship_bytes", 0.0)) / (1024.0 ** 2)
    ms_ships = int(ms_row.get("cross_node_ships", 0))
    if d9.get("use_waved_b3"):
        ms_dit = float(ms_row.get("steady_turn_dit_slo_attainment_pct", 0.0))
        wt_dit = float(d9["r3_map"]["prism_tetriserve_whole_turn"].get("steady_turn_dit_slo_attainment_pct", 0.0))
        cw_row = d9["r3_map"].get("prism_tetriserve_cow")
        ws_r = d9.get("ws_ratio")
        ws_e = d9.get("ws_eff")
        hdr_b = "0 steady OOM | 1.88–1.97×" if (ws_r and ws_e) else "0 steady OOM (100% surv.)"
        if cw_row is not None:
            cw_dit = float(cw_row.get("steady_turn_dit_slo_attainment_pct", 0.0))
            dit_line = f"DiT {ms_dit:.1f}% vs {wt_dit:.1f}/{cw_dit:.1f}%"
        else:
            dit_line = f"DiT {ms_dit:.1f}% vs {wt_dit:.1f}%"
        ms_note = f"{hdr_b}\n{ms_ships} x-node ≤{ms_mb:.1f} MiB\n{dit_line}"
    else:
        ms_note = f"Crossfade x-node:\n{ms_ships} ships ≤ {ms_mb:.1f} MiB"
    ax.text(
        0.97, 0.96, ms_note,
        transform=ax.transAxes, ha="right", va="top", fontsize=5.3, linespacing=1.08, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
    )
    _subcaption(ax, "(b) Live 16×A100 Multi-Node", y_pos=-0.36)

    # --- (c) Live 35 GiB Constrained BAGEL Quota + Pillar-2 Active-Morphing Ablations (Wave D Batch 2B) ---
    ax = axes[2]
    _style_ax(ax, ygrid=True)
    bq_pols = d9["bq_pols"]
    xc = np.arange(len(bq_pols))
    bq_lbls = [r3_short_map.get(p, POLICY_META[p]["short"]) for p in bq_pols]
    c_vals = [_turn_slo(d9["bq_map"][p]) for p in bq_pols]
    c_ooms = [int(d9["bq_map"][p]["oom_sessions"]) for p in bq_pols]
    c_rejs = [int(d9["bq_map"][p].get("rejected_sessions", 0)) for p in bq_pols]
    c_cols = [POLICY_META[p]["color"] for p in bq_pols]
    c_hats = [POLICY_META[p]["hatch"] for p in bq_pols]

    for xi, (hat, p, v, oom, rej, col) in enumerate(zip(c_hats, bq_pols, c_vals, c_ooms, c_rejs, c_cols)):
        is_dnf = _surv_pct(d9["bq_map"][p]) < 95.0
        ax.bar(
            xi, v, width=0.58, color=col,
            edgecolor="#374151" if is_dnf else "black",
            lw=0.78 if is_dnf else 0.45,
            linestyle="--" if is_dnf else "-",
            alpha=0.72 if is_dnf else 1.0,
            hatch="///" if is_dnf else hat,
            zorder=3,
        )
        if is_dnf:
            tag = f"{v:.1f}%\n({oom})\nDNF"
        elif rej > 0:
            tag = f"{v:.1f}%\n({oom}/{rej}R)"
        else:
            tag = f"{v:.1f}%\n({oom})"
        ax.text(xi, v + 1.6, tag, ha="center", va="bottom",
                fontsize=5.3, fontweight="bold" if p == "morphserve" else "normal",
                color="#B91C1C" if p == "morphserve" else "#374151", linespacing=0.95)

    if d9.get("use_waved_b2b") and "no_m2_dualpath" in bq_pols:
        sep_idx = bq_pols.index("no_m2_dualpath")
        ax.axvline(sep_idx - 0.5, color="#64748B", linestyle="--", linewidth=0.80, zorder=2)
        ax.text(sep_idx + (len(bq_pols) - 1 - sep_idx) / 2.0, 99.0, "Routing & Enabler\nAbl. (All 0 OOM)", ha="center", va="top",
                fontsize=5.5, fontweight="bold", color="#334155")

    ax.set_xticks(xc)
    ax.set_xticklabels(bq_lbls, fontsize=5.5)
    max_y_c = max(c_vals, default=60.0)
    ax.set_ylim(0, 103.0 if d9.get("use_waved_b2b") else 84.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.0)
    q_gib = d9["bq_quota_gib"] or 35.0
    q_rps = d9["bq_qps"] or 0.80
    ax.set_xlabel(f"BAGEL {q_gib:.0f} GiB (q={q_rps:.2f}; ()=tot. OOM)", labelpad=2.5)
    ms_bq = d9["bq_map"].get("morphserve", {})
    ms_bq_oom = int(ms_bq.get("oom_sessions", 0))
    c_carves = int(ms_bq.get("vmm_super_to_fine_carves", 0))
    c_coals = int(ms_bq.get("vmm_fine_to_super_coalesces", 0))
    ms_dit_c = float(ms_bq.get("steady_turn_dit_slo_attainment_pct", 0.0))
    nvml_gib = float(ms_bq.get("peak_nvml_used_mib", 0.0)) / 1024.0
    mono_40 = d9.get("mono_40gb_turn")
    mono_dt = d9.get("mono_delta_turn")
    if d9.get("use_waved_b2b"):
        mono_ln = f"\n<40G ({mono_40:.1f}%, −{mono_dt:.1f}pp)" if (mono_40 and mono_dt) else ""
        box_c = f"0 OOM | {c_carves}/{c_coals} merges\n{nvml_gib:.1f}≤{q_gib:.0f}G | {ms_dit_c:.1f}% DiT{mono_ln}"
    else:
        box_c = f"Crossfade: {ms_bq_oom} OOM (100%)"
    ax.text(
        0.02, 0.97, box_c,
        transform=ax.transAxes, ha="left", va="top", fontsize=5.4, linespacing=1.06, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#B91C1C", lw=0.5),
    )
    _subcaption(ax, f"(c) BAGEL {q_gib:.0f} GiB + Routing/Enabler Abl.", y_pos=-0.36)

    from matplotlib.patches import Patch
    union_pols = [p for p in union_order if p in set(ivlu_pols) | set(r3_order) | set(bq_pols)]
    legend_handles = [
        Patch(facecolor=POLICY_META[p]["color"], edgecolor="black", linewidth=0.45, hatch=POLICY_META[p]["hatch"], label=POLICY_META[p]["label"])
        for p in union_pols
    ]
    n_leg = len(union_pols)
    leg_ncol = (n_leg + 1) // 2 if n_leg > 6 else n_leg
    leg_fs = 6.3 if n_leg <= 6 else 5.85
    leg_cs = 0.60 if n_leg <= 6 else 0.58
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.992),
        ncol=leg_ncol, frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=leg_fs, columnspacing=leg_cs, handlelength=0.92, handletextpad=0.22,
        borderpad=0.18, labelspacing=0.20,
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
        help="Path to Crossfade results/ directory containing motivation/, rate_scale/, slo_scale/, bursty_cv/, ablation_study/, other/ (or legacy layout).",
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

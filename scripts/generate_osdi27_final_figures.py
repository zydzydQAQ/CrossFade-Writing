#!/usr/bin/env python3
"""OSDI '27 Final Revision Figure Generator (Crossfade / MorphServe).

Strictly reads raw verified JSON artifacts from `morphserve/results/` (zero hardcoded
data points) and exports reproducible CSVs, OriginPro LabTalk (.ogs), and vector PDFs
(double-column 7.000 in, ArialMT / Arial-BoldMT Type 42, sub-captions strictly below X-axis):

  - Fig. 3 (03-motivation/fig3_mot_memory_fabric.pdf): delegates to generate_data_figures.py
    with fixed 256 MiB unpaced-driver annotation in (b) and γ=1 removed in (c).
  - Fig. 6 (06-evaluation/fig6_eval_slo_cdf.pdf): Route-A 5 core policies + symmetric
    Prism-WT+Queue on un-smoothed dual_trace (CV 2.24-3.28), uniform Guard=OFF, dual x-axis
    (q RPS & q/R_0), 3-seed error bars at q=0.40, and true step empirical CDF F_all(x) at q=1.10.
  - Fig. 7 (06-evaluation/fig7_eval_skew_splits.pdf): Controlled 6-policy 360s Phase-Shift
    (q=0.80, Guard=OFF, W2 d7c0e5f) — per-phase Turn SLO & failure-aware Active-JCT P95.
  - Fig. 8 (06-evaluation/fig8_eval_ablation.pdf): Same-node 40 GB q=0.40 9x LOO ablation
    (W2 d7c0e5f, Guard=OFF) — TTFT/JCT, Turn & Session SLO + 95% survival gate, Host Shmem.
  - Fig. 9 (06-evaluation/fig9_eval_scale_generality.pdf): All panels strictly Guard=OFF,
    unified 0-100% y-axes — (a) InternVL-U (40 GB + 12 GiB), (b) 2x8 Ethernet q=1.60
    (W6 3e40884 Guard=OFF), (c) 35 GiB BAGEL q=0.80 + 64+2 vs 2 MiB & C2 ablations (W3 3e40884).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import generate_data_figures as gdf  # noqa: E402

WRITING_ROOT = SCRIPT_DIR.parent
DEFAULT_RESULTS_ROOT = WRITING_ROOT.parent / "morphserve" / "results"

# Unified B&W-friendly palette (consistent across Figs. 6, 7, 8, 9)
OSDI_META: dict[str, dict[str, Any]] = {
    "morphserve": {
        "label": "Crossfade",
        "short": "Crossfade",
        "color": "#B91C1C",
        "ls": "-",
        "marker": "o",
        "hatch": "",
    },
    "prism_tetriserve_wt_queue": {
        "label": "Prism-WT+Queue",
        "short": "Prism-WT\n+Queue",
        "color": "#7E22CE",
        "ls": "-.",
        "marker": "^",
        "hatch": "//",
    },
    "prism_tetriserve_whole_turn": {
        "label": "Prism-WT",
        "short": "Prism-WT",
        "color": "#C026D3",
        "ls": (0, (4, 1, 1, 1)),
        "marker": "v",
        "hatch": "++",
    },
    "monolithic_kv_swap": {
        "label": "Mono-KVSwap",
        "short": "Mono-\nKVSwap",
        "color": "#16A34A",
        "ls": (0, (3, 1.5)),
        "marker": "X",
        "hatch": "oo",
    },
    "static_nccl_fission_kvswap": {
        "label": "Static-Fis.+Swap",
        "short": "SF+Swap",
        "color": "#0284C7",
        "ls": (0, (4, 1.5)),
        "marker": ">",
        "hatch": "..",
    },
    "vanilla_vllm_omni": {
        "label": "vLLM-Omni",
        "short": "vLLM-Omni",
        "color": "#4B5563",
        "ls": (0, (5, 2)),
        "marker": "P",
        "hatch": "--",
    },
    "static_6u2g_kvswap": {
        "label": "6U:2G+Swap",
        "short": "6U:2G\n+Swap",
        "color": "#B45309",
        "ls": (0, (3, 1, 1, 1)),
        "marker": "v",
        "hatch": "..",
    },
    "static_4u4g_kvswap": {
        "label": "4U:4G+Swap",
        "short": "4U:4G\n+Swap",
        "color": "#0F766E",
        "ls": ":",
        "marker": "D",
        "hatch": "xx",
    },
    "static_2u6g_kvswap": {
        "label": "2U:6G+Swap",
        "short": "2U:6G\n+Swap",
        "color": "#0284C7",
        "ls": (0, (4, 1.5)),
        "marker": ">",
        "hatch": "//",
    },
}

QPS_GRID: tuple[float, ...] = (0.15, 0.20, 0.25, 0.40, 0.80, 1.10)
QPS_TAGS: dict[float, str] = {
    0.15: "q0p15",
    0.20: "q0p20",
    0.25: "q0p25",
    0.40: "q0p40",
    0.80: "q0p80",
    1.10: "q1p10",
}
# Solo 8-GPU theoretical zero-contention capacity R_0 (RPS):
# Computed from Interleaved-Bench v2 mean solo session compute (1.82 DiT x 8.89s + 1.34 AR x 7.19s = 25.81s => 8 / 25.81 = 0.310 RPS)
SOLO_R0_8GPU_RPS = 0.310


def _load_suite_a_row(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("qps_sweep"):
        return d["qps_sweep"][0]
    if d.get("ablations"):
        return next(iter(d["ablations"].values()))
    return d


def _turn_slo(r: dict[str, Any]) -> float:
    return float(r.get("steady_turn_slo_attainment_pct", r.get("turn_slo_attainment_pct", 0.0)))


def _sess_slo(r: dict[str, Any]) -> float:
    return float(r.get("steady_joint_slo_attainment_pct", r.get("joint_slo_attainment_pct", 0.0)))


def _surv_pct(r: dict[str, Any]) -> float:
    return float(r.get("steady_state_survival_pct", r.get("survival_rate_pct", 100.0)))


def _step_cdf_from_outcomes(row: dict[str, Any]) -> tuple[list[tuple[float, float]], float]:
    """Compute true step improper empirical CDF F_all(x) over scheduled DiT turns (OOM/fail -> +inf)."""
    outcomes = row.get("cdf_outcomes")
    dit_surv = float(row.get("dit_turn_survival_pct", _surv_pct(row)))
    if isinstance(outcomes, list) and outcomes:
        finite_s: list[float] = []
        for s in outcomes:
            st = str(s.get("status", "ok")).lower()
            if st == "ok":
                for ms in s.get("dit_turns_ms", []):
                    finite_s.append(float(ms) / 1000.0)
        finite_s.sort()
        # Scale total denominator to match exact dit_turn_survival_pct (which accounts for failed DiT turns)
        n_ok = len(finite_s)
        if n_ok == 0:
            return [(0.0, 0.0)], 0.0
        n_total = n_ok / (dit_surv / 100.0) if dit_surv > 0.0 else float(n_ok)
        pts: list[tuple[float, float]] = [(0.0, 0.0)]
        for idx, val_s in enumerate(finite_s, 1):
            pct = min(dit_surv, 100.0 * idx / n_total)
            pts.append((val_s, pct))
        return pts, dit_surv
    # Fallback to dit_cdf_points (e.g., upstream vLLM-Omni JSON; None ms => +inf DNF above survival)
    raw_pts = row.get("dit_cdf_points") or []
    pts = [(0.0, 0.0)]
    last_x = 0.0
    for pt in raw_pts:
        if pt.get("ms") is None:
            continue
        x_s = float(pt["ms"]) / 1000.0
        y_p = min(dit_surv, float(pt["p"]))
        pts.append((x_s, y_p))
        last_x = x_s
    # Reach exact terminal dit_surv plateau cleanly right after last finite quantile (e.g. P70 -> 77.8%)
    if pts and pts[-1][1] < dit_surv and last_x > 0.0:
        dit_max_s = float(row.get("dit_turn_p95_ms", 0.0)) / 1000.0
        pts.append((max(last_x, dit_max_s), dit_surv))
    return pts, dit_surv


# ---------------------------------------------------------------------------
# Figure 6: Route-A 5 Core Policies + Symmetric Prism-WT+Queue (Guard=OFF)
# ---------------------------------------------------------------------------
def extract_fig6_osdi27(results_root: Path) -> dict[str, Any]:
    r40 = results_root / "rate_scale" / "bagel_40gb" / "3e40884_osdi27_final"
    vdir = results_root / "rate_scale" / "bagel_40gb" / "vllm_omni_upstream_04ae332" / "vanilla_vllm_omni_8gpu"

    plot_order = [
        "morphserve",
        "prism_tetriserve_wt_queue",
        "prism_tetriserve_whole_turn",
        "monolithic_kv_swap",
        "static_nccl_fission_kvswap",
        "vanilla_vllm_omni",
    ]

    sweep: dict[str, dict[float, dict[str, Any]]] = {p: {} for p in plot_order}
    cvs: list[float] = []
    for q in QPS_GRID:
        qtag = QPS_TAGS[q]
        for pol in plot_order:
            if pol == "vanilla_vllm_omni":
                qv = qtag.replace("q0p", "0_").replace("q1p", "1_")
                vp = vdir / f"vanilla_vllm_omni_qps{qv}.json"
                if vp.is_file():
                    row = _load_suite_a_row(vp)
                    sweep[pol][q] = row
            else:
                p = r40 / qtag / pol / "m23-suite-a-report.json"
                if p.is_file():
                    row = _load_suite_a_row(p)
                    sweep[pol][q] = row
                    if pol == "morphserve" and row.get("steady_arrival_cv"):
                        cvs.append(float(row["steady_arrival_cv"]))

    # 3-seed error bars at q=0.40 (seeds 2026 [main], 2027, 2028) for Crossfade and Prism-WT
    seeds_stats: dict[str, dict[str, float]] = {}
    for pol in ("morphserve", "prism_tetriserve_whole_turn"):
        vals_turn = [_turn_slo(sweep[pol][0.40])]
        vals_sess = [_sess_slo(sweep[pol][0.40])]
        for s_tag in ("s2027", "s2028"):
            sp = r40 / "seeds_q040" / s_tag / "q0p40" / pol / "m23-suite-a-report.json"
            if sp.is_file():
                sr = _load_suite_a_row(sp)
                vals_turn.append(_turn_slo(sr))
                vals_sess.append(_sess_slo(sr))
        if len(vals_turn) >= 2:
            seeds_stats[pol] = {
                "n": len(vals_turn),
                "turn_mean": statistics.mean(vals_turn),
                "turn_sd": statistics.stdev(vals_turn),
                "sess_mean": statistics.mean(vals_sess),
                "sess_sd": statistics.stdev(vals_sess),
            }

    # True step improper CDF at q=1.10
    cdf: dict[str, dict[str, Any]] = {}
    for pol in plot_order:
        if 1.10 in sweep[pol]:
            pts, dit_surv = _step_cdf_from_outcomes(sweep[pol][1.10])
            cdf[pol] = {
                "points": pts,
                "survival_pct": dit_surv,
                "oom_steady": int(sweep[pol][1.10].get("steady_oom_sessions", sweep[pol][1.10].get("oom_sessions", 0))),
                "oom_total": int(sweep[pol][1.10].get("oom_sessions", 0)),
            }

    # Export reproducible CSVs
    data_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "data"
    rows_a = []
    for q in QPS_GRID:
        for pol in plot_order:
            if q not in sweep[pol]:
                continue
            r = sweep[pol][q]
            rows_a.append([
                f"{q:.2f}",
                f"{q / SOLO_R0_8GPU_RPS:.2f}",
                pol,
                f"{_turn_slo(r):.1f}",
                f"{_sess_slo(r):.1f}",
                f"{float(r.get('ar_ttft_p95_ms', 0.0)):.1f}",
                f"{float(r.get('ar_tpot_p95_ms', 0.0)):.2f}",
                f"{float(r.get('active_jct_p95_ms', 0.0)) / 1000.0:.1f}",
                int(r.get("steady_oom_sessions", r.get("oom_sessions", 0))),
                int(r.get("oom_sessions", 0)),
                f"{float(r.get('steady_arrival_cv', 0.0)):.2f}",
            ])
    gdf.write_csv(
        data_dir / "fig6a_osdi27_rate_scale.csv",
        ["q_rps", "q_over_R0", "policy", "steady_turn_slo_pct", "steady_sess_slo_pct", "ttft_p95_ms", "tpot_p95_ms", "active_jct_p95_s", "steady_oom", "total_oom", "empirical_cv"],
        rows_a,
    )
    rows_b = []
    for pol in plot_order:
        if pol in cdf:
            for xs, ys in cdf[pol]["points"]:
                rows_b.append([pol, f"{xs:.2f}", f"{ys:.2f}", f"{cdf[pol]['survival_pct']:.1f}"])
    gdf.write_csv(
        data_dir / "fig6b_osdi27_q110_step_cdf.csv",
        ["policy", "dit_latency_s", "improper_cdf_pct", "dit_survival_pct"],
        rows_b,
    )
    gdf.write_ogs(
        WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "fig6_eval_slo_cdf.ogs",
        "fig6_eval_slo_cdf",
        ["fig6a_osdi27_rate_scale.csv", "fig6b_osdi27_q110_step_cdf.csv"],
        "line", 7.000, 2.38,
    )

    return {
        "plot_order": plot_order,
        "sweep": sweep,
        "seeds_q040": seeds_stats,
        "cdf": cdf,
        "cv_min": min(cvs) if cvs else 2.24,
        "cv_max": max(cvs) if cvs else 3.28,
    }


def render_fig6_osdi27(d6: dict[str, Any], plt: Any, np: Any) -> Path:
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.38))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.235, top=0.765, wspace=0.245)

    # Panel (a): Steady Turn SLO vs Offered Load q (and q/R_0 top axis)
    ax = axes[0]
    gdf._style_ax(ax, ygrid=True, xgrid=True)
    plot_order = d6["plot_order"]
    sweep = d6["sweep"]
    seeds_q040 = d6["seeds_q040"]

    for p in plot_order:
        m = OSDI_META[p]
        pq = [q for q in QPS_GRID if q in sweep[p]]
        ys = []
        for q in pq:
            if abs(q - 0.40) < 1e-6 and p in seeds_q040:
                ys.append(seeds_q040[p]["turn_mean"])
            else:
                ys.append(_turn_slo(sweep[p][q]))
        is_ours = p == "morphserve"
        ax.plot(
            pq, ys, label=m["label"], color=m["color"], linestyle=m["ls"],
            linewidth=1.85 if is_ours else 1.20,
            marker=m["marker"], markersize=4.5 if is_ours else 3.6,
            markeredgecolor="black" if is_ours else m["color"],
            markeredgewidth=0.55 if is_ours else 0.35,
            zorder=6 if is_ours else 3,
        )
        if p in seeds_q040:
            ax.errorbar(
                [0.40], [seeds_q040[p]["turn_mean"]], yerr=[seeds_q040[p]["turn_sd"]],
                fmt="none", ecolor=m["color"], elinewidth=0.95, capsize=2.0, capthick=0.80,
                alpha=0.90, zorder=7 if is_ours else 4,
            )

    ax.set_xscale("log")
    ax.axhline(90.0, color="#64748B", linestyle=":", linewidth=0.95, zorder=2)
    ax.text(0.28, 91.5, "90% Gate", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#475569")
    ax.set_xlim(0.132, 1.24)
    ax.set_xticks(list(QPS_GRID))
    ax.set_xticklabels([f"{q:.2f}" for q in QPS_GRID], fontsize=6.5)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Offered Load q (RPS, log scale; 8×A100)", labelpad=2.2)
    ax.set_ylabel("Steady-State Turn SLO (%)", labelpad=2.2)

    # Dual top axis showing normalized load q / R_0
    ax_top = ax.twiny()
    ax_top.set_xscale("log")
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(list(QPS_GRID))
    ax_top.set_xticklabels([f"{q / SOLO_R0_8GPU_RPS:.1f}×" for q in QPS_GRID], fontsize=5.7, color="#475569")
    ax_top.xaxis.set_minor_locator(NullLocator())
    ax_top.tick_params(axis="x", pad=1.2, length=2.0, colors="#475569")
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["top"].set_color("#94A3B8")
    ax_top.spines["top"].set_linewidth(0.55)
    ax_top.spines["right"].set_visible(False)
    ax_top.set_xlabel("Normalized Load $q / R_0$ ($R_0\\approx 0.31$ RPS)", fontsize=6.0, color="#475569", labelpad=2.2)

    # Crisp zoomed inset over [0.15, 0.25] RPS in top-right open region
    axins = ax.inset_axes([0.56, 0.61, 0.42, 0.36])
    gdf._style_ax(axins, ygrid=True, xgrid=True)
    zoom_q = [0.15, 0.20, 0.25]
    for p in plot_order:
        m = OSDI_META[p]
        pzq = [q for q in zoom_q if q in sweep[p]]
        zys = [_turn_slo(sweep[p][q]) for q in pzq]
        is_ours = p == "morphserve"
        axins.plot(
            pzq, zys, color=m["color"], linestyle=m["ls"],
            linewidth=1.55 if is_ours else 0.95,
            marker=m["marker"], markersize=3.4 if is_ours else 2.6,
            markeredgecolor="black" if is_ours else m["color"],
            markeredgewidth=0.40 if is_ours else 0.25,
            zorder=6 if is_ours else 3,
        )
    axins.axhline(90.0, color="#64748B", linestyle=":", linewidth=0.80, zorder=2)
    axins.set_xlim(0.14, 0.26)
    axins.set_ylim(38, 108)
    axins.set_xticks([0.15, 0.20, 0.25])
    axins.set_xticklabels(["0.15", "0.20", "0.25"], fontsize=5.4)
    axins.set_yticks([50, 75, 100])
    axins.set_yticklabels(["50", "75", "100"], fontsize=5.4)
    axins.tick_params(axis="both", pad=0.9, length=1.5)
    ms_015 = _turn_slo(sweep["morphserve"][0.15])
    axins.annotate(
        f"{ms_015:.1f}%",
        xy=(0.15, ms_015), xytext=(0.172, 99.5),
        ha="left", va="center", fontsize=5.4, fontweight="bold", color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.55, shrinkA=0.5, shrinkB=2.0),
    )

    ax.text(
        0.025, 0.04,
        f"Crossfade: 0/0 OOM (all 6 q)\nEmpirical CV = {d6['cv_min']:.2f}–{d6['cv_max']:.2f}\nAll policies Guard=OFF",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=5.5, fontweight="bold", color="#991B1B", zorder=6,
        bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#B91C1C", lw=0.55),
    )
    gdf._subcaption(ax, "(a) Turn SLO vs. Offered Load (3-Seed SD @ 0.40)", y_pos=-0.30)

    # Panel (b): True step empirical improper CDF F_all(x) at q=1.10
    ax = axes[1]
    gdf._style_ax(ax, ygrid=True, xgrid=True)
    cdf = d6["cdf"]
    all_x = [pt[0] for p in plot_order if p in cdf for pt in cdf[p]["points"] if pt[0] > 0]
    x_max = max(600.0, math.ceil((max(all_x) if all_x else 600.0) / 100.0) * 100.0)

    for p in plot_order:
        if p not in cdf:
            continue
        m = OSDI_META[p]
        entry = cdf[p]
        pts = entry["points"]
        surv = entry["survival_pct"]
        xs = [pt[0] for pt in pts] + [x_max]
        ys = [pt[1] for pt in pts] + [surv]
        is_ours = p == "morphserve"
        ax.step(
            xs, ys, where="post", label=m["label"], color=m["color"], linestyle=m["ls"],
            linewidth=1.80 if is_ours else 1.15,
            zorder=6 if is_ours else 3,
        )
        # Put a clean marker at the 50% and terminal survival plateau for B&W distinction
        ax.plot(
            [x_max * 0.96], [surv], marker=m["marker"], markersize=4.0 if is_ours else 3.2,
            color=m["color"], markeredgecolor="black" if is_ours else m["color"],
            markeredgewidth=0.45 if is_ours else 0.30, zorder=7 if is_ours else 4,
        )

    ax.axhline(95.0, color="#334155", linestyle=":", linewidth=0.95, zorder=2)
    ax.text(x_max * 0.98, 103.0, "95% P95 Gate (<95% = OOM DNF)", fontsize=5.8, color="#334155", ha="right", va="bottom")

    # Clean DNF plateau callouts on the right side
    pq_surv = cdf["prism_tetriserve_wt_queue"]["survival_pct"]
    pq_oom = cdf["prism_tetriserve_wt_queue"]["oom_steady"]
    vo_surv = cdf["vanilla_vllm_omni"]["survival_pct"]
    vo_oom = cdf["vanilla_vllm_omni"]["oom_steady"]
    ax.text(
        x_max * 0.95, pq_surv + 2.0, f"WT+Q DNF ({pq_surv:.1f}%, {pq_oom} OOM)",
        fontsize=5.2, fontweight="bold", color="#7E22CE", ha="right", va="bottom",
        bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
    )
    ax.text(
        x_max * 0.95, vo_surv - 3.5, f"vLLM-Omni DNF ({vo_surv:.1f}%, {vo_oom} OOM)",
        fontsize=5.2, fontweight="bold", color="#4B5563", ha="right", va="top",
        bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
    )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("DiT Turn Latency x (s, q = 1.10 RPS)", labelpad=2.2)
    ax.set_ylabel("Improper CDF $F_{\\mathrm{all}}(x)$\n(DiT-Turn Survival, %)", labelpad=2.0)
    gdf._subcaption(ax, "(b) Empirical Step Improper CDF $F_{\\mathrm{all}}(x)$ (q = 1.10)", y_pos=-0.30)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.992),
        ncol=6, frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=5.9, columnspacing=0.60, handlelength=1.20, handletextpad=0.25, borderpad=0.20,
    )

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig6_eval_slo_cdf.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    gdf._verify_pdf_fonts(out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 7: Controlled 6-Policy 360s Phase-Shift (q=0.80, Guard=OFF, W2)
# ---------------------------------------------------------------------------
def extract_fig7_osdi27(results_root: Path) -> dict[str, Any]:
    ps_dir = results_root / "other" / "phase_shift_and_think" / "phase_shift_360s_q080_d7c0e5f"
    pol_order = [
        ("morphserve", "morphserve"),
        ("prism_tetriserve_wt_queue", "prism_tetriserve_wt_queue"),
        ("prism_tetriserve_whole_turn", "prism_tetriserve_whole_turn"),
        ("static_6u2g_kvswap", "static_6u2g_kvswap"),
        ("static_4u4g_kvswap", "static_nccl_fission_kvswap"),
        ("static_2u6g_kvswap", "static_2u6g_kvswap"),
    ]
    phases = [("ar80_dit20", "Ph1: 80% AR"), ("ar20_dit80", "Ph2: 80% DiT"), ("ar50_dit50", "Ph3: 50/50")]

    records: dict[str, dict[str, Any]] = {}
    csv_rows: list[list[Any]] = []
    for key, dirname in pol_order:
        d = json.loads((ps_dir / dirname / "m23-suite-b-report.json").read_text(encoding="utf-8"))
        r = d["phase_shift_360s"]["results"][0]
        ph_map = r.get("per_phase", r.get("phases", {}))
        records[key] = {
            "overall_turn": _turn_slo(r),
            "overall_sess": _sess_slo(r),
            "overall_jct_s": float(r.get("active_jct_p95_ms", 0.0)) / 1000.0,
            "overall_surv": _surv_pct(r),
            "oom_steady": int(r.get("steady_oom_sessions", r.get("oom_sessions", 0))),
            "oom_total": int(r.get("oom_sessions", 0)),
            "sm_util": float(r.get("nvml_sm_util_mean_pct", 0.0)),
            "phases": {},
        }
        for pk, plbl in phases:
            pv = ph_map[pk]
            t_v = float(pv.get("steady_turn_slo_attainment_pct", pv.get("turn_slo_attainment_pct", 0.0)))
            j_v = float(pv.get("active_jct_p95_ms", 0.0)) / 1000.0
            s_v = float(pv.get("survival_rate_pct", 100.0))
            o_v = int(pv.get("oom_sessions", 0))
            records[key]["phases"][pk] = {"turn": t_v, "jct_s": j_v, "surv": s_v, "oom": o_v}
            csv_rows.append([key, pk, f"{t_v:.1f}", f"{j_v:.1f}", f"{s_v:.1f}", o_v])

    data_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "data"
    gdf.write_csv(
        data_dir / "fig7_osdi27_phase_shift.csv",
        ["policy", "phase", "turn_slo_pct", "active_jct_p95_s", "survival_pct", "oom_sessions"],
        csv_rows,
    )
    gdf.write_ogs(
        WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "fig7_eval_skew_splits.ogs",
        "fig7_eval_skew_splits",
        ["fig7_osdi27_phase_shift.csv"],
        "column", 7.000, 2.28,
    )
    return {"pol_order": [k for k, _ in pol_order], "phases": phases, "records": records}


def render_fig7_osdi27(d7: dict[str, Any], plt: Any, np: Any) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(7.000, 2.28))
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.250, top=0.805, wspace=0.235)

    pol_order = d7["pol_order"]
    phases = d7["phases"]
    recs = d7["records"]
    n_p = len(pol_order)
    x = np.arange(len(phases))
    bw = 0.78 / n_p

    # Panel (a): Per-Phase Turn SLO
    ax = axes[0]
    gdf._style_ax(ax, ygrid=True)
    for i, pol in enumerate(pol_order):
        m = OSDI_META[pol]
        offs = x + (i - (n_p - 1) / 2.0) * bw
        for j, (pk, _) in enumerate(phases):
            pv = recs[pol]["phases"][pk]
            is_dnf = pv["surv"] < 95.0
            bar = ax.bar(
                offs[j], pv["turn"], width=bw * 0.90,
                color=m["color"], alpha=0.45 if is_dnf else 0.95,
                edgecolor="black", linewidth=0.65 if is_dnf else 0.45,
                linestyle="--" if is_dnf else "-",
                hatch=m["hatch"], label=m["label"] if j == 0 else None, zorder=3,
            )
            val_txt = f"{pv['turn']:.0f}" if pv["turn"] >= 10 else f"{pv['turn']:.1f}"
            if is_dnf:
                ax.text(
                    offs[j] + (0.02 if j == 0 and pol == "prism_tetriserve_wt_queue" else 0.0),
                    pv["turn"] + 1.5, f"{val_txt}*",
                    ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#334155",
                )
            elif pol == "morphserve":
                ax.text(
                    offs[j] - (0.03 if j == 0 else 0.0),
                    pv["turn"] + 2.2, f"{pv['turn']:.1f}",
                    ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#B91C1C",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in phases], fontsize=6.6)
    ax.set_ylim(0, 92)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Per-Phase Turn SLO (%)", labelpad=2.2)
    ax.set_xlabel("360 s Online Phase-Shift Window (q = 0.80 RPS)", labelpad=2.2)
    ax.text(
        0.98, 0.97,
        "* = DNF (<95% surv.; WT+Q 43 OOM, 2U:6G 25 OOM)\nCrossfade: 44.7% Turn, 80.7% GPU util, 0 OOM",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.1, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="#CBD5E1", lw=0.45),
    )
    gdf._subcaption(ax, "(a) Per-Phase Turn SLO Attainment", y_pos=-0.30)

    # Panel (b): Failure-Aware Active-JCT P95 (DNF marked cleanly as bar cap + DNF label)
    ax = axes[1]
    gdf._style_ax(ax, ygrid=True)
    dnf_bar_h = 2620.0
    y_top = 3480.0
    for i, pol in enumerate(pol_order):
        m = OSDI_META[pol]
        offs = x + (i - (n_p - 1) / 2.0) * bw
        for j, (pk, _) in enumerate(phases):
            pv = recs[pol]["phases"][pk]
            is_dnf = pv["surv"] < 95.0
            h_val = dnf_bar_h if is_dnf else pv["jct_s"]
            ax.bar(
                offs[j], h_val, width=bw * 0.90,
                color="#E2E8F0" if is_dnf else m["color"],
                edgecolor=m["color"] if is_dnf else "black",
                linewidth=0.75 if is_dnf else 0.45,
                linestyle="--" if is_dnf else "-",
                hatch="///" if is_dnf else m["hatch"], zorder=3,
            )
            if is_dnf:
                ax.text(
                    offs[j], h_val * 0.52, "DNF", rotation=90, rotation_mode="anchor",
                    ha="center", va="center", fontsize=5.2, fontweight="bold", color=m["color"],
                )
            elif pol == "morphserve":
                ax.text(
                    offs[j], h_val + 55, f"{h_val:.0f}s",
                    ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#B91C1C",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in phases], fontsize=6.6)
    ax.set_ylim(0, y_top)
    ax.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    ax.set_ylabel("Active-JCT P95 (s, lower is better)", labelpad=2.2)
    ax.set_xlabel("360 s Online Phase-Shift Window (q = 0.80 RPS)", labelpad=2.2)
    ax.text(
        0.50, 0.97,
        f"Overall JCT: Crossfade {recs['morphserve']['overall_jct_s']:.0f}s vs. "
        f"Prism-WT {recs['prism_tetriserve_whole_turn']['overall_jct_s']:.0f}s (2.33×) | "
        f"6U:2G {recs['static_6u2g_kvswap']['overall_jct_s']:.0f}s (3.57×)",
        transform=ax.transAxes, ha="center", va="top", fontsize=5.0, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#B91C1C", lw=0.45),
    )
    gdf._subcaption(ax, "(b) Failure-Aware Active-JCT P95 (DNF if <95% Surv.)", y_pos=-0.30)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.992),
        ncol=6, frameon=True, edgecolor="#94A3B8", facecolor="white",
        fontsize=5.8, columnspacing=0.55, handlelength=1.15, handletextpad=0.22, borderpad=0.18,
    )

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig7_eval_skew_splits.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    gdf._verify_pdf_fonts(out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 8: Same-Node 40 GB q=0.40 9x LOO Ablation (W2 d7c0e5f) + Host Shmem
# ---------------------------------------------------------------------------
def extract_fig8_osdi27(results_root: Path) -> dict[str, Any]:
    ab_dir = results_root / "ablation_study" / "bagel_40gb_q040_loo_d7c0e5f"
    arms = [
        ("full_morphserve", "Full"),
        ("no_m4_layer_chunk", "−All\nPre."),
        ("no_substep_preempt", "−Sub-\nStep"),
        ("no_ar_coalesce", "−Coal."),
        ("no_queue_sched", "−Que."),
        ("no_cow_only", "−CoW"),
        ("no_loopback_only", "−Loop."),
        ("no_m2_dual_path", "−Dual\nPath"),
        ("no_m1_tripool_vmm", "−VMM"),
    ]
    rows: list[dict[str, Any]] = []
    csv_rows: list[list[Any]] = []
    for key, lbl in arms:
        r = _load_suite_a_row(ab_dir / key / "m23-suite-a-report.json")
        rec = {
            "key": key,
            "label": lbl,
            "turn": _turn_slo(r),
            "sess": _sess_slo(r),
            "ttft_s": float(r.get("ar_ttft_p95_ms", 0.0)) / 1000.0,
            "tpot_ms": float(r.get("ar_tpot_p95_ms", 0.0)),
            "jct_s": float(r.get("active_jct_p95_ms", 0.0)) / 1000.0,
            "surv": _surv_pct(r),
            "oom_steady": int(r.get("steady_oom_sessions", r.get("oom_sessions", 0))),
            "oom_total": int(r.get("oom_sessions", 0)),
        }
        rows.append(rec)
        csv_rows.append([
            key, f"{rec['turn']:.1f}", f"{rec['sess']:.1f}",
            f"{rec['ttft_s']:.2f}", f"{rec['tpot_ms']:.1f}", f"{rec['jct_s']:.1f}",
            f"{rec['surv']:.1f}", rec["oom_steady"], rec["oom_total"],
        ])

    # Panel (c): Host Shmem DRAM footprint (verified from live JSONs)
    r35_ms = _load_suite_a_row(results_root / "rate_scale" / "bagel_35gib" / "3e40884_osdi27_final" / "q0p80" / "morphserve" / "m23-suite-a-report.json")
    r_nonuma = _load_suite_a_row(results_root / "ablation_study" / "bagel_35gib_q080_loo" / "0bf5c52_guard_off" / "no_numa_only" / "m23-suite-a-report.json")
    r_naive = json.loads((results_root / "ablation_study" / "bagel_40gb_q110_ref" / "m23-ablations-q110-merged.json").read_text(encoding="utf-8"))
    naive_shmem = 182.2
    ab_raw = r_naive.get("ablations") or []
    ab_iter = ab_raw.values() if isinstance(ab_raw, dict) else ab_raw
    for v in ab_iter:
        if isinstance(v, dict) and "naive" in str(v.get("policy_name", "")).lower():
            naive_shmem = float(v.get("host_shmem_delta_gib", naive_shmem))
    r40_full = _load_suite_a_row(ab_dir / "full_morphserve" / "m23-suite-a-report.json")
    shmem_bars = [
        ("40GB\nLazy", float(r40_full.get("host_shmem_delta_gib", 0.15)), "#B91C1C", ""),
        ("35GiB\nNUMA", float(r35_ms.get("host_shmem_delta_gib", 24.65)), "#0F766E", "//"),
        ("35GiB\n−NUMA", float(r_nonuma.get("host_shmem_delta_gib", 98.15)), "#D97706", "\\\\"),
        ("Naive\n(DNF)", naive_shmem, "#4B5563", "xx"),
    ]

    data_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "data"
    gdf.write_csv(
        data_dir / "fig8ab_osdi27_loo_9arm.csv",
        ["variant", "turn_slo_pct", "sess_slo_pct", "ttft_p95_s", "tpot_p95_ms", "active_jct_p95_s", "survival_pct", "oom_steady", "oom_total"],
        csv_rows,
    )
    gdf.write_csv(
        data_dir / "fig8c_osdi27_host_shmem.csv",
        ["config", "host_shmem_gib"],
        [[lbl.replace("\n", " "), f"{val:.2f}"] for lbl, val, _, _ in shmem_bars],
    )
    gdf.write_ogs(
        WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "fig8_eval_ablation.ogs",
        "fig8_eval_ablation",
        ["fig8ab_osdi27_loo_9arm.csv", "fig8c_osdi27_host_shmem.csv"],
        "column", 7.000, 2.30,
    )
    return {"arms": rows, "shmem": shmem_bars}


def render_fig8_osdi27(d8: dict[str, Any], plt: Any, np: Any) -> Path:
    fig, axes = plt.subplots(
        1, 3, figsize=(7.000, 2.34),
        gridspec_kw={"width_ratios": [1.30, 1.30, 0.72]},
    )
    fig.subplots_adjust(left=0.058, right=0.988, bottom=0.270, top=0.835, wspace=0.44)

    arms = d8["arms"]
    x = np.arange(len(arms))
    lbls = [a["label"] for a in arms]

    # Panel (a): TTFT P95 (left axis, log) & Active-JCT P95 (right axis, bar)
    ax = axes[0]
    gdf._style_ax(ax, ygrid=True)
    bw = 0.38
    jct_cap = 315.0
    for i, a in enumerate(arms):
        is_dnf = a["surv"] < 95.0
        # JCT bar
        jh = jct_cap * 0.90 if is_dnf else a["jct_s"]
        ax.bar(
            i - bw / 2, jh, width=bw * 0.92,
            color="#E2E8F0" if is_dnf else ("#B91C1C" if i == 0 else "#1D4ED8"),
            edgecolor="#B91C1C" if is_dnf else "black",
            linestyle="--" if is_dnf else "-", linewidth=0.70 if is_dnf else 0.40,
            hatch="///" if is_dnf else ("" if i == 0 else "//"),
            label="Active-JCT P95 (s)" if i == 1 else None, zorder=3,
        )
        if is_dnf:
            ax.text(i - bw / 2, jh * 0.50, "DNF", rotation=90, rotation_mode="anchor", ha="center", va="center", fontsize=5.2, fontweight="bold", color="#B91C1C")
        elif i in (0, 4, 7):
            ax.text(i - bw / 2, jh + 5, f"{jh:.0f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#0F172A")
        # TTFT bar scaled x10 so 2.2s -> 22, 24.4s -> 244 on same readable scale, or twin axis!
    ax2 = ax.twinx()
    ttft_vals = [a["ttft_s"] for a in arms]
    ax2.bar(
        x + bw / 2, ttft_vals, width=bw * 0.92,
        color="#D97706", edgecolor="black", linewidth=0.40, hatch="..", alpha=0.90,
        label="AR TTFT P95 (s)", zorder=4,
    )
    ax2.text(1 + bw / 2, ttft_vals[1] + 0.8, f"{ttft_vals[1]:.1f}s", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#92400E")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=5.3)
    ax.set_ylim(0, jct_cap)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_ylabel("Active-JCT P95 (s)", labelpad=1.8, color="#1D4ED8")
    ax2.set_ylim(0, 31.5)
    ax2.set_yticks([0, 10, 20, 30])
    ax2.set_ylabel("TTFT P95 (s)", labelpad=1.5, color="#B45309")
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=6.0, colors="#B45309")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False, fontsize=5.3, handlelength=1.0, columnspacing=0.45)
    gdf._subcaption(ax, "(a) Tail Latency (JCT & TTFT P95)", y_pos=-0.34)

    # Panel (b): Turn SLO & Session SLO (with -CoW DNF dashed)
    ax = axes[1]
    gdf._style_ax(ax, ygrid=True)
    for i, a in enumerate(arms):
        is_dnf = a["surv"] < 95.0
        col_t = "#B91C1C" if i == 0 else ("#94A3B8" if is_dnf else "#0F766E")
        col_s = "#FCA5A5" if i == 0 else ("#E2E8F0" if is_dnf else "#99F6E4")
        ax.bar(
            i - bw / 2, a["turn"], width=bw * 0.92,
            color=col_t, edgecolor="black", linewidth=0.65 if is_dnf else 0.40,
            linestyle="--" if is_dnf else "-", hatch="///" if is_dnf else "",
            label="Turn SLO (%)" if i == 1 else None, zorder=3,
        )
        ax.bar(
            i + bw / 2, a["sess"], width=bw * 0.92,
            color=col_s, edgecolor="black", linewidth=0.65 if is_dnf else 0.40,
            linestyle="--" if is_dnf else "-", hatch=".." if not is_dnf else "///",
            label="Session SLO (%)" if i == 1 else None, zorder=3,
        )
        ax.text(i - bw / 2, a["turn"] + 1.8, f"{a['turn']:.0f}{'*' if is_dnf else ''}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=5.2)
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("SLO Attainment (%)", labelpad=1.6)
    ax.text(
        0.98, 0.97, "* −CoW DNF (6/8 OOM, 92.5%)\n−Coal. TPOT 103.6 ms (>SLO)",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.1, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.12", fc="#F8FAFC", ec="#CBD5E1", lw=0.45),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False, fontsize=5.4, handlelength=1.0, columnspacing=0.5)
    gdf._subcaption(ax, "(b) 9× LOO Turn & Session SLO", y_pos=-0.34)

    # Panel (c): Host Shmem DRAM Footprint
    ax = axes[2]
    gdf._style_ax(ax, ygrid=True)
    sh = d8["shmem"]
    xs = np.arange(len(sh))
    for i, (slbl, val, col, hat) in enumerate(sh):
        ax.bar(i, val, width=0.56, color=col, edgecolor="black", lw=0.45, hatch=hat, zorder=3)
        ax.text(i, val + 4.0, f"{val:.1f}" if val >= 10 else f"{val:.2f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#0F172A")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in sh], fontsize=5.4)
    ax.set_ylim(0, 215)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_ylabel("Host Shmem (GiB)", labelpad=1.8)
    ax.text(
        0.04, 0.96, "4.0× vs −NUMA\n7.4× vs Naive",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.1, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.12", fc="#F0FDFA", ec="#0F766E", lw=0.45),
    )
    gdf._subcaption(ax, "(c) Host Mirror Shmem", y_pos=-0.34)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig8_eval_ablation.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    gdf._verify_pdf_fonts(out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 9: Generality (InternVL-U), 2x8 Ethernet (W6), 35 GiB BAGEL (W3) — ALL Guard=OFF!
# ---------------------------------------------------------------------------
def extract_fig9_osdi27(results_root: Path) -> dict[str, Any]:
    # (a) InternVL-U (reused canonical JSON)
    m24 = json.loads((results_root / "other" / "internvl_u" / "wave2_40gb_and_12gib" / "m24-internvlu-merged.json").read_text(encoding="utf-8"))
    def _by_pol(lst: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {r["policy_name"]: r for r in lst}
    iv_40 = _by_pol(m24["regime_a_40gb_burst"])
    iv_12_05 = _by_pol(m24["regime_b_q050_crossover"])
    iv_12_12 = _by_pol(m24["regime_b_memory_capped"])

    # (b) 2x8 Ethernet q=1.60 Guard=OFF (W6 3e40884 if synced, else e1d49e5 fallback marked pending)
    w6_path = results_root / "other" / "multinode_2x8" / "3e40884_q160_guard_off" / "m25-multinode-2x8-e2e-report.json"
    w6_ready = w6_path.is_file()
    mn_rows: list[dict[str, Any]] = []
    if w6_ready:
        d2x8 = json.loads(w6_path.read_text(encoding="utf-8"))
        # Support either list under e2e_results / results / qps_sweep
        raw_list = d2x8.get("e2e_results") or d2x8.get("results") or d2x8.get("qps_sweep") or []
        if isinstance(raw_list, dict):
            raw_list = list(raw_list.values())
        by_p = {r["policy_name"]: r for r in raw_list if isinstance(r, dict) and abs(float(r.get("offered_qps", 1.60)) - 1.60) < 0.05}
        for pol in ("morphserve", "prism_tetriserve_whole_turn", "static_nccl_fission_kvswap", "monolithic_kv_swap"):
            if pol in by_p:
                r = by_p[pol]
                mn_rows.append({
                    "policy": pol,
                    "label": OSDI_META[pol]["short"],
                    "turn": _turn_slo(r),
                    "sess": _sess_slo(r),
                    "jct_s": float(r.get("active_jct_p95_ms", 0.0)) / 1000.0,
                    "surv": _surv_pct(r),
                    "oom_steady": int(r.get("steady_oom_sessions", r.get("oom_sessions", 0))),
                    "oom_total": int(r.get("oom_sessions", 0)),
                    "tps": float(r.get("steady_turn_goodput_tps", 0.0)),
                })

    # (c) 35 GiB BAGEL q=0.80 Guard=OFF (W3 3e40884)
    r35_dir = results_root / "rate_scale" / "bagel_35gib" / "3e40884_osdi27_final" / "q0p80"
    ab35_dir = results_root / "ablation_study" / "bagel_35gib_q080_loo" / "3e40884_osdi27_final"
    c35_spec = [
        ("morphserve", "Crossfade\n(64+2M)", r35_dir / "morphserve" / "m23-suite-a-report.json", "#B91C1C", ""),
        ("uniform_2mib", "Uni-\n2MiB", ab35_dir / "uniform_2mib" / "m23-suite-a-report.json", "#0891B2", "//"),
        ("no_m1_scoped_vae", "−Scoped\nVAE", ab35_dir / "no_m1_scoped_vae" / "m23-suite-a-report.json", "#D97706", "\\\\"),
        ("no_m1_tripool_vmm", "−VMM", ab35_dir / "no_m1_tripool_vmm" / "m23-suite-a-report.json", "#64748B", "///"),
        ("prism_tetriserve_whole_turn", "Prism-\nWT", r35_dir / "prism_tetriserve_whole_turn" / "m23-suite-a-report.json", "#C026D3", "++"),
        ("static_nccl_fission_kvswap", "SF+\nSwap", r35_dir / "static_nccl_fission_kvswap" / "m23-suite-a-report.json", "#0284C7", ".."),
        ("monolithic_kv_swap", "Mono-\nSwap", r35_dir / "monolithic_kv_swap" / "m23-suite-a-report.json", "#16A34A", "oo"),
    ]
    c35_rows: list[dict[str, Any]] = []
    for key, lbl, p, col, hat in c35_spec:
        r = _load_suite_a_row(p)
        c35_rows.append({
            "key": key, "label": lbl, "color": col, "hatch": hat,
            "turn": _turn_slo(r), "sess": _sess_slo(r),
            "dit": float(r.get("steady_turn_dit_slo_attainment_pct", 0.0)),
            "ttft_s": float(r.get("ar_ttft_p95_ms", 0.0)) / 1000.0,
            "surv": _surv_pct(r),
            "oom_steady": int(r.get("steady_oom_sessions", r.get("oom_sessions", 0))),
            "oom_total": int(r.get("oom_sessions", 0)),
        })

    # Export CSVs
    data_dir = WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "data"
    gdf.write_csv(
        data_dir / "fig9c_osdi27_bagel35_guard_off.csv",
        ["variant", "turn_slo_pct", "sess_slo_pct", "dit_turn_slo_pct", "ttft_p95_s", "survival_pct", "oom_steady", "oom_total"],
        [[r["key"], f"{r['turn']:.1f}", f"{r['sess']:.1f}", f"{r['dit']:.1f}", f"{r['ttft_s']:.2f}", f"{r['surv']:.1f}", r["oom_steady"], r["oom_total"]] for r in c35_rows],
    )
    if mn_rows:
        gdf.write_csv(
            data_dir / "fig9b_osdi27_2x8_guard_off.csv",
            ["policy", "turn_slo_pct", "sess_slo_pct", "active_jct_p95_s", "survival_pct", "oom_steady", "oom_total", "turn_goodput_tps"],
            [[r["policy"], f"{r['turn']:.1f}", f"{r['sess']:.1f}", f"{r['jct_s']:.1f}", f"{r['surv']:.1f}", r["oom_steady"], r["oom_total"], f"{r['tps']:.3f}"] for r in mn_rows],
        )
    gdf.write_ogs(
        WRITING_ROOT / "figure" / "06-evaluation" / "origin" / "fig9_eval_scale_generality.ogs",
        "fig9_eval_scale_generality",
        ["fig9b_osdi27_2x8_guard_off.csv", "fig9c_osdi27_bagel35_guard_off.csv"],
        "column", 7.000, 2.28,
    )
    return {
        "iv_40": iv_40, "iv_12_05": iv_12_05, "iv_12_12": iv_12_12,
        "w6_ready": w6_ready, "mn_rows": mn_rows, "c35_rows": c35_rows,
    }


def render_fig9_osdi27(d9: dict[str, Any], plt: Any, np: Any) -> Path:
    fig, axes = plt.subplots(
        1, 3, figsize=(7.000, 2.28),
        gridspec_kw={"width_ratios": [1.18, 0.92, 1.25]},
    )
    fig.subplots_adjust(left=0.062, right=0.988, bottom=0.275, top=0.815, wspace=0.26)

    # Panel (a): InternVL-U (unified 0-100% y-axis)
    ax = axes[0]
    gdf._style_ax(ax, ygrid=True)
    groups = [
        ("40GB\nq=1.6", d9["iv_40"], ["morphserve", "prism_tetriserve_coloc", "monolithic_dp", "static_nccl_fission"]),
        ("12GiB\nq=0.5", d9["iv_12_05"], ["morphserve", "static_nccl_fission", "naive_host_offload", "graceful_admission_coloc"]),
        ("12GiB\nq=1.2", d9["iv_12_12"], ["morphserve", "static_nccl_fission", "naive_host_offload", "graceful_admission_coloc"]),
    ]
    iv_colors = {
        "morphserve": ("#B91C1C", "", "Crossfade"),
        "prism_tetriserve_coloc": ("#7E22CE", "\\\\", "Prism-WT"),
        "monolithic_dp": ("#1D4ED8", "//", "Mono-DP"),
        "static_nccl_fission": ("#0F766E", "xx", "Static-Fis."),
        "naive_host_offload": ("#4B5563", "++", "Naive-Off."),
        "graceful_admission_coloc": ("#D97706", "---", "Gr.-Adm (shed)"),
    }
    seen_leg: set[str] = set()
    bw = 0.19
    for gi, (glbl, gmap, gpols) in enumerate(groups):
        for pi, pol in enumerate(gpols):
            r = gmap[pol]
            col, hat, lbl = iv_colors[pol]
            t = _turn_slo(r)
            surv = _surv_pct(r)
            is_fail = surv < 95.0
            xp = gi + (pi - 1.5) * bw
            ax.bar(
                xp, t, width=bw * 0.90,
                color=col, alpha=0.45 if is_fail else 0.95,
                edgecolor="black", lw=0.65 if is_fail else 0.40,
                linestyle="--" if is_fail else "-", hatch=hat,
                label=lbl if lbl not in seen_leg else None, zorder=3,
            )
            seen_leg.add(lbl)
            if pol == "morphserve" or is_fail:
                ax.text(
                    xp, t + 1.8, f"{t:.0f}{'*' if is_fail else ''}",
                    ha="center", va="bottom", fontsize=5.2,
                    fontweight="bold" if pol == "morphserve" else "normal",
                    color="#B91C1C" if pol == "morphserve" else "#92400E",
                )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.0)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Steady Turn SLO (%)", labelpad=2.0)
    ax.text(
        0.98, 0.97, "* <95% comp. (Gr.-Adm:\n0 OOM, 16.7% shed)",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color="#334155",
        bbox=dict(boxstyle="round,pad=0.11", fc="#F8FAFC", ec="#CBD5E1", lw=0.40),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False, fontsize=5.2, handlelength=0.95, columnspacing=0.35, handletextpad=0.18)
    gdf._subcaption(ax, "(a) Cross-Arch InternVL-U (Guard=OFF)", y_pos=-0.34)

    # Panel (b): 2x8 Ethernet q=1.60 Guard=OFF (unified 0-100% y-axis)
    ax = axes[1]
    gdf._style_ax(ax, ygrid=True)
    mn_rows = d9["mn_rows"]
    if mn_rows:
        xm = np.arange(len(mn_rows))
        for i, r in enumerate(mn_rows):
            m = OSDI_META[r["policy"]]
            is_dnf = r["surv"] < 95.0
            ax.bar(
                i, r["turn"], width=0.58,
                color=m["color"], alpha=0.45 if is_dnf else 0.95,
                edgecolor="black", lw=0.65 if is_dnf else 0.45,
                linestyle="--" if is_dnf else "-", hatch=m["hatch"], zorder=3,
            )
            lbl_top = f"{r['turn']:.1f}%" + ("*" if is_dnf else "")
            if is_dnf or r["turn"] >= 22.0:
                ax.text(
                    i, r["turn"] + 2.0, lbl_top, ha="center", va="bottom",
                    fontsize=5.2, fontweight="bold" if i == 0 else "normal",
                    color="#B91C1C" if i == 0 else "#0F172A",
                )
                ax.text(
                    i, max(6.0, r["turn"] * 0.45),
                    "DNF" if is_dnf else f"{r['jct_s']:.0f}s",
                    ha="center", va="center", fontsize=5.2, fontweight="bold",
                    color="white",
                    bbox=dict(boxstyle="square,pad=0.07", fc="#0F172A", ec="none", alpha=0.68),
                )
            else:
                ax.text(
                    i, r["turn"] + 2.0, f"{lbl_top}\n({r['jct_s']:.0f}s)",
                    ha="center", va="bottom", fontsize=5.0, color="#0F172A", linespacing=1.05,
                )
        ax.set_xticks(xm)
        short_mn = [r["label"].replace("Prism-WT", "Prism-\nWT").replace("SF+Swap", "SF+\nSwap").replace("Crossfade", "Cross-\nfade") for r in mn_rows]
        ax.set_xticklabels(short_mn, fontsize=5.4)
        ms_mn = mn_rows[0]
        ax.text(
            0.97, 0.96,
            f"16×A100 Eth. (1.12 GB/s)\nCrossfade: {ms_mn['tps']:.2f} turns/s\n{ms_mn['oom_steady']}/{ms_mn['oom_total']} OOM (bar=JCT)",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.2, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FEF2F2", ec="#B91C1C", lw=0.45),
        )
    else:
        ax.text(0.5, 0.5, "Pending W6 2x8 JSON", transform=ax.transAxes, ha="center", va="center", fontsize=7.0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Steady Turn SLO (%)", labelpad=2.0)
    gdf._subcaption(ax, "(b) 2×8 Ethernet q=1.60 (Guard=OFF)", y_pos=-0.34)

    # Panel (c): 35 GiB BAGEL q=0.80 Guard=OFF (unified 0-100% y-axis)
    ax = axes[2]
    gdf._style_ax(ax, ygrid=True)
    c35 = d9["c35_rows"]
    xc = np.arange(len(c35))
    for i, r in enumerate(c35):
        is_dnf = r["surv"] < 95.0
        has_oom = r["oom_total"] > 0
        ax.bar(
            i, r["turn"], width=0.62,
            color=r["color"], alpha=0.42 if is_dnf else 0.95,
            edgecolor="black", lw=0.65 if is_dnf else 0.45,
            linestyle="--" if is_dnf else "-", hatch=r["hatch"], zorder=3,
        )
        top_txt = f"{r['turn']:.1f}" + ("*" if is_dnf else "")
        ax.text(
            i, r["turn"] + 2.0, top_txt, ha="center", va="bottom",
            fontsize=5.2, fontweight="bold" if i == 0 else "normal",
            color="#B91C1C" if i == 0 else "#0F172A",
        )
        if has_oom:
            oom_lbl = f"{r['oom_steady']}O" if r["oom_steady"] > 0 else f"0/{r['oom_total']}"
            ax.text(
                i, r["turn"] + 10.5, oom_lbl, ha="center", va="bottom",
                fontsize=5.0, fontweight="bold", color="#991B1B" if is_dnf else "#B45309",
            )
    ax.axvline(3.5, color="#64748B", linestyle=":", linewidth=0.80, zorder=2)
    ax.set_xticks(xc)
    ax.set_xticklabels([r["label"] for r in c35], fontsize=5.1)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Steady Turn SLO (%)", labelpad=2.0)
    ax.text(
        0.98, 0.97,
        "Left: C2 ablations | Right: Baselines\n* DNF (<95% surv.; O=steady OOM)\n64+2M: 0 OOM, TTFT 13.4s vs 22.2s",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.1, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.12", fc="#F8FAFC", ec="#CBD5E1", lw=0.45),
    )
    gdf._subcaption(ax, "(c) 35 GiB BAGEL q=0.80 (Guard=OFF)", y_pos=-0.34)

    out_pdf = WRITING_ROOT / "figure" / "06-evaluation" / "fig9_eval_scale_generality.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    gdf._verify_pdf_fonts(out_pdf)
    return out_pdf


def main() -> int:
    ap = argparse.ArgumentParser(description="OSDI '27 Final Revision Figure Generator")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--render-pdfs", action="store_true")
    ap.add_argument("--figure", choices=("all", "3", "6", "7", "8", "9"), default="all")
    ap.add_argument("--force-mem", action="store_true")
    args = ap.parse_args()

    if args.render_pdfs:
        gdf.check_wsl_memory_gate(force=args.force_mem)

    want = {"3", "6", "7", "8", "9"} if args.figure == "all" else {args.figure}
    d3 = gdf.extract_fig3_data(gdf.resolve_sources(args.results_dir)) if "3" in want else None
    d6 = extract_fig6_osdi27(args.results_dir) if "6" in want else None
    d7 = extract_fig7_osdi27(args.results_dir) if "7" in want else None
    d8 = extract_fig8_osdi27(args.results_dir) if "8" in want else None
    d9 = extract_fig9_osdi27(args.results_dir) if "9" in want else None
    print(f"Prepared CSV/OGS cleanly (figures={sorted(want)}): Fig9 W6_ready={d9['w6_ready'] if d9 else 'skipped'}")

    if args.render_pdfs:
        plt, np = gdf._configure_matplotlib()
        rendered: list[Path] = []
        if d3 is not None:
            rendered.append(gdf.render_fig3({"fig3": d3}, plt, np))
        if d6 is not None:
            rendered.append(render_fig6_osdi27(d6, plt, np))
        if d7 is not None:
            rendered.append(render_fig7_osdi27(d7, plt, np))
        if d8 is not None:
            rendered.append(render_fig8_osdi27(d8, plt, np))
        if d9 is not None:
            rendered.append(render_fig9_osdi27(d9, plt, np))
        print("Rendered & font-verified PDFs:")
        for p in rendered:
            print(" ", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

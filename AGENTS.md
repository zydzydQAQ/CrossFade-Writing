# OSDI '27 Paper Writing, Typography, Figures & Citation Specification (`morphserve-writing/AGENTS.md`)

This document is the authoritative writing, formatting, figure, equation, and citation specification for the **OSDI '27** submission of **Crossfade** (adapted from `ditserve-writing/AGENTS.md`'s 17-checkpoint discipline to the official USENIX OSDI '27 Call for Papers & Requirements for Authors).

---

## 1. Venue, Official Template & Desk-Reject Red Lines

- **Target Venue**: 21st USENIX Symposium on Operating Systems Design and Implementation (**OSDI '27**, July 7–9, 2027, Baltimore, MD, USA).
- **Official Template**: `usenix2019_v3.sty` (`\documentclass[letterpaper,twocolumn,10pt]{article}` + `\usepackage{usenix2019_v3}`).
- **Strict Page Budget**: **Strictly $\le 12.00$ single-spaced pages** for all body content (Title, Abstract, Sections 1–8, all figures and tables, zero appendices), **excluding References** (unlimited pages for References).
- **Page Geometry & Typography (Do NOT tamper!)**:
  - US Letter (`8.5" × 11"`), `7.0" × 9.0"` text block, two columns separated by `0.33"` (`\columnwidth = 3.335 in`, `\textwidth = 7.000 in`).
  - `10pt` Times Roman (`mathptmx`/`pslatex` via `usenix2019_v3.sty`) on `12pt` single-spaced leading.
  - **Page numbers enabled** (do NOT set `\pagestyle{empty}`).
  - **Double-blind anonymization**: Zero author names, affiliations, funding numbers, cluster usernames (`jjjkairos`), local paths, or de-anonymizing repo URLs. Cite prior work in objective third person.
  - **Early Review Optimization (Pages 1–2)**: OSDI '27 may run an early review round examining only the first two pages. Title, Abstract, and Section 1 (Introduction + Figure 1) must deliver the core problem, four-module system insight, and key live-hardware results crisply within Pages 1–2.
  - **Zero formatting hacks**: Never override margins (`\textwidth`, `\textheight`, `\oddsidemargin`), `\baselinestretch`, `\linespread`, or insert negative `\vspace` to cheat page limits. Zero LaTeX errors, zero undefined references (`??`), zero `Overfull \hbox`.

### 8-Section Structure & 12-Page Budget (`body/00-abstract.tex` – `body/08-conclusion.tex`)

| File | Section | Target Budget | Key Visual Anchors |
| --- | --- | :---: | --- |
| `body/00-abstract.tex` | Abstract | 0.25 p | 1 concise paragraph ($\sim$180–210 words, TetriServe style) |
| `body/01-introduction.tex` | 1. Introduction | 1.40 p | `Fig 1` (single-column paradigm contrast) |
| `body/02-background.tex` | 2. Background | 0.65 p | `Fig 2` (single-column CPTG: BAGEL vs. InternVL-U) |
| `body/03-motivation.tex` | 3. Motivation | 1.35 p | `Fig 3` (double-column 3-panel Phase-0 memory/ioctl/fabric) + `Table 1` + 4 Insight Boxes |
| `body/04-design.tex` | 4. Design | 3.10 p | `Fig 4` (2-plane arch) + `Fig 5` (TriPool-VMM + layer-chunk timeline) + 4 concise single-line equations |
| `body/05-implementation.tex` | 5. Implementation | 0.60 p | C++17 (`16,096` LOC control+data/VMM+ABI) + Python (`25,453` LOC) + pure C ABI + `dlopen` zero-`nvcc` + CPTG adapters |
| `body/06-evaluation.tex` | 6. Evaluation | 3.75 p | `Fig 6`–`Fig 9` + `Table 2` (M1–M4 microbenchmarks) + `Table 3` (165-session exactness) |
| `body/07-relatedwork.tex` | 7. Related Work | 0.75 p | LLM/VLM, Diffusion, GPU VMM, Disaggregated Serving (must cite OSDI/SOSP/NSDI works) |
| `body/08-conclusion.tex` | 8. Conclusion | 0.25 p | Single tight synthesis paragraph |
| **Total Body (Excl. Refs)** | **Title + Abstract + §§1–8** | **$\le 12.00$ p** | References start cleanly after Conclusion (unlimited pages) |

---

## 2. Locked Global Notation Table (Zero Symbol Collision — Checkpoint 3.3)

Every symbol MUST be defined before first use (Checkpoint 3.2) and keep ONE unique meaning across the entire manuscript:

- $N$: cluster GPU count ($N \in \{1, 8, 16\}$); $g \in \{1,\dots,N\}$: GPU worker index ($g_s$ source, $g_d$ destination)
- $M$: per-GPU physical HBM budget ($40\,\mathrm{GB}$ A100, $12\,\mathrm{GiB}$ `InternVL-U` quota, or constrained-memory `BAGEL` quota)
- $P_f, P_s$: dual-tier physical VMM page sizes ($P_f = 2\,\mathrm{MiB}$; $P_s \in \{16, 64\}\,\mathrm{MiB}$)
- $\alpha_g \in [0, 1]$: fraction of secondary expert layers currently mapped in HBM on GPU $g$
- $r \in \mathcal{R}$: multi-turn session with arrival time $a_r$, solo unloaded latency $T_0$, and SLO multipliers $\kappa_{\text{ar}} = 2.0\times$, $\kappa_{\text{dit}} = 3.0\times$
- $S_{\text{kv}}, S_{\text{br}}, S_{\text{exp}}$: KV cache size (`tight_mot`), compact semantic bridge size (`bridge_mllm_dit`), and full secondary expert weight size; $S_{\text{st}}$: effective transition state size ($S_{\text{kv}}$ or $S_{\text{br}}$)
- $\tau \in \{\text{intra}, \text{xsock}, \text{xnode}\}$: 3-tier fabric (intra-half PCIe, cross-socket PCIe, inter-node Ethernet)
- $R_{\text{p2p}}(\tau), R_{\text{h2d}}$: effective peer transfer rate on tier $\tau$ and paced H2D DMA rate (GB/s)
- $Q_g$: queued compute wait on GPU $g$; $W_{\text{h2d}}$: half-node PCIe pacer wait
- $H$: causal sliding-window history length ($H = 64$ sessions) for continuation probability $\hat{p}_{\text{edit}}$
- $T_{\text{map}}(g), T_{\text{step1}}, \eta$: batched map latency on GPU $g$, DiT Step-1 compute time, and H2D-compute overlap factor ($\eta = 0.90$)
- $t_{\text{cmp}}, t_{\text{dma}}, \rho$: per-layer effective compute time, per-layer DMA time, and overlap ratio
- $\gamma, T_{\text{ho}}(\tau)$: continuation multiplier ($\gamma = 1 + \hat{p}_{\text{edit}} \in [1, 2]$) and fixed handoff overhead on tier $\tau$
- $T_{\text{ship}}, T_{\text{morph}}$: Path A (`state_ship`) and Path B (`in_place_morph`) cost estimates
- $L$: DiT/MoT layer count ($L=28$ for BAGEL, $L=20$ for InternVL-U decoder); $L_{\text{sh}}$: CoW shared CFG prefix length
- $k \in \{1,\dots,L\}$: layer-chunk preemption quantum
- $\hat{t}_{\text{lay}}, \hat{t}_{\text{ar}}, t_{\text{grd}}$: EMA per-layer DiT time, EMA AR step time, and guard band
- $D_{\text{ar}}, w_{\text{coal}}$: AR TPOT deadline and anti-phase EDF coalescing window
- $B, d$: packed AR microbatch size and model hidden dimension ($[B, d]$)
- $q, n$: offered arrival rate in requests per second (RPS) and session count per evaluation point
- $F_{\text{all}}(x)$: OOM-aware improper empirical CDF over scheduled DiT turns ($F_{\text{all}}(x) \le \text{DiT-Turn Survival Rate}$)

---

## 3. Figure, Table & Visual QA Rules (Checkpoints 2.1–2.4, 4.1–4.2)

1. **Vector PDF Only + 1:1 Column Width**: Single-column figures `3.335 in`, double-column figures `7.000 in`. Import with `width=\columnwidth` or `width=\textwidth` (never `height=...` distortion).
2. **Arial Typography & Optical Matching**: Embed ONLY `ArialMT` / `Arial-BoldMT` (Type 42) at `7.0–8.0 pt` (matching `10pt` Times optical x-height; never exceed `10pt` body font). All sub-figure labels `(a)`, `(b)`, `(c)` strictly **below** each panel's X-axis label (never above!). Table captions strictly **above** tables (`booktabs` three-line tables, zero vertical rules, right-aligned numeric columns).
3. **Unified B&W-Friendly Palette** (same color + hatch + marker + linestyle across ALL evaluation figures):
   - `Crossfade` (Ours): `#B91C1C` (deep crimson), solid `-`, marker `o`, hatch `""` (solid)
   - `Monolithic-DP`: `#1D4ED8` (royal blue), dashed `--`, marker `s`, hatch `//`
   - `Prism+TetriServe`: `#7E22CE` (deep purple), dash-dot `-.`, marker `^`, hatch `\\`
   - `Static-Fission`: `#0F766E` (dark teal), dotted `:`, marker `D`, hatch `xx`
   - `TwoStage-SHM`: `#B45309` (dark amber), `(0,(3,1,1,1))`, marker `v`, hatch `..`
   - `Naive-Offload`: `#4B5563` (slate gray), `(0,(5,2))`, marker `P`, hatch `++`
4. **Editable Deliverables**:
   - Schematics (`01-introduction/`, `02-background/`, `04-design/`): vector `.pdf` + native OpenXML vector `.vsdx` in `visio/`.
   - Data plots (`03-motivation/`, `06-evaluation/`): vector `.pdf` + reproducible Python script reading raw `morphserve/results/` JSONs + `origin/*.ogs` + `origin/data/*.csv`.
5. **Figure-Table Mutual Exclusivity**: Never repeat plotted datasets in tables. Figures 1–9 and Tables 1–3 are strictly disjoint.
6. **Float Ordering & Placement**: Always `[t]`, placed on the same page as or immediately after first text reference (never before first citation), strictly monotonic numbering.

---

## 4. Writing, Data Honesty & Bibliography Rules (Checkpoints 1.1–1.3, 2.4, 3.1–3.3, 5.1–5.6)

1. **Paragraph, Sentence & Transition Bounds (Checkpoint 1.2)**:
   - Paragraph length $\le 25$ compiled lines (target 8–18 lines).
   - Sentence length $\le 5$ compiled lines (target 15–25 words, $\le 1$ subordinate clause).
   - Transitions per paragraph $\le 2$ (`however`, `yet`, `but`, `whereas`, `although`, `while` [contrastive], `conversely`, `in contrast`, `on the other hand`).
2. **Banned Subjective / Hype / Colloquial Words (Checkpoint 1.3)**:
   - NEVER use: `obviously`, `clearly`, `naturally`, `easily`, `simply`, `hardly`, `evidently`, `undoubtedly`, `proud`, `unfortunately`, `fortunately`, `luckily`, `interestingly`, `surprisingly`, `amazingly`, `shockingly`, `remarkably`, `actually`, `in fact`, `notably`, `this means that`, `it is worth noting that`, `needless to say`, `absolutely`, `definitely`, `totally`, `completely`, `never`, `always`, `must`.
3. **Numeral & Unit Hygiene (Checkpoint 2.4)**:
   - Consistent decimals per column/comparison; commas for $\ge 4$-digit integers (`12,446`, `1,008`); standard math scientific notation ($1.19 \times 10^{-7}$, never `1.19e-7`); appropriate unit scaling (`1.27\,s` instead of `1,265\,ms` when comparing second-scale latencies, or consistent `ms` across a single column); thin space `\,` before units (`40\,GB`, `12.45\,GiB`, `2.24\,ms`); never bare `28.6G`.
4. **Data Integrity & Honest Scope**:
   - Every single number MUST trace directly to `morphserve/results/` (`scripts/ground_truth_metrics.md`).
   - Explicitly distinguish M3 default `strict_lossless` (`allow_cascade_cfg_split=False`, `SSIM = 1.0000` over 4 chained turns) from optional `FlashPrefix-CFG` Pareto mode (`1.10–1.55×` `512²` layer speedup with bf16 chained drift to `SSIM = 0.949`), disclose M4 `B>1` cuBLAS bf16 greedy divergence boundary vs. `B=1` `100%` bit-exactness, and transparently note M1/M2 single-node LOO trade-offs (OOM elimination, tail latency, `4×` host RAM, skew/cross-node gains).
5. **Bibliography Rules (Checkpoints 5.1–5.6)**:
   - `\bibliographystyle{plain}` (`refs.bib`).
   - Every published paper includes all 5 elements: **all authors** (NEVER `and others` or `et al.` in `.bib`), Title Case with `{ACRONYMS}` protected, standardized venue name (`Proceedings of the ... (OSDI)`), year, and page numbers (`pages` or `articleno`).
   - Cite OSDI / SOSP / NSDI systems papers (e.g., Orca, vLLM, DistServe, vAttention, AlpaServe, Clockwork, Nirvana, MuxServe, Cornserve, FlashAttention, Prism, TetriServe).
   - Minimize unpublished arXiv preprints; zero fabricated citations or page numbers.
   - In-text citations: 1 author `Dao~\cite{...}`, 2 authors `Peebles and Xie~\cite{...}`, $\ge 3$ authors `Kwon et al.~\cite{...}`.

---
title: "Project Mapping & Change History"
document_type: "Append-Only Requirement & Feature Change Log"
created: "2026-12-13"
last_updated: "2026-12-13"
linked_spec: "./PROJECT_SPEC.md"
linked_case_study: "./CASE_STUDY_DESIGN.md"
---

# Mapping History

This file tracks **every initial requirement, new feature, scope modification, and architectural decision** requested by the user, mapped to the corresponding project artifacts and specifications, with explicit timestamps.

> **Logging Convention (For Humans & Agents):**
> - Every new user-requested feature, direction shift, or specification edit MUST be appended as a new sequential entry (`MH-001`, `MH-002`, ...).
> - Update the **Quick Index** table at the top and append the full structured entry below.
> - Always include the exact local date and time (`YYYY-MM-DD HH:MM TZ`).

---

## Quick Index

| ID | Timestamp | Change Type | Summary | Mapped Files / Sections | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MH-001** | `2026-12-13 14:12 IST` | Initial Request | Defined project vision for Selective Capability Unlearning (Retain Healthcare, Forget Python/SQL), Phase 1 Domain-vs-Task activation disentanglement analysis, dual unlearning tracks (Retraining & Weight-Space Programming), formal spec doc, and mapping history protocol. | `PROJECT_SPEC.md` (all sections), `MAPPING_HISTORY.md` (created) | Documented |
| **MH-002** | `2026-12-13 14:17 IST` | Policy + Case Study Design | Reinforced mandatory default auto-logging to `MAPPING_HISTORY.md` on every discussed feature/change; added local hardware constraint (M1 MacBook Air, 16 GB RAM); researched and proposed open-weight SLM (`Qwen/Qwen2.5-1.5B-Instruct` + alternatives) and 2-layer open-access dataset suite for Domain × Task probing & Retain/Forget benchmarking. | `docs/CASE_STUDY_DESIGN.md`, `docs/PROJECT_SPEC.md`, `docs/MAPPING_HISTORY.md` | Superseded (Model Pick) |
| **MH-003** | `2026-12-13 14:28 IST` | Model Lock-In + Prod Setup | Selected **`Qwen/Qwen3-1.7B`** as primary case study model; established production-grade folder hierarchy (`docs/`, `models/`, `data/`, `configs/`, `scripts/`, `src/slm_unlearn/`, `tests/`, `results/`); initialized `uv` dependency management; automated local model download and 2-layer dataset download/build pipeline. | `pyproject.toml`, `README.md`, `configs/*`, `scripts/*`, `src/slm_unlearn/*`, `tests/test_setup.py`, `docs/*` | Completed |
| **MH-004** | `2026-12-13 14:52 IST` | Repo Naming + Phase 1 Execution & Interactive Visuals | Adopted **`weight-scalpel`** (`github.com/aitodayclub/weight-scalpel`) as repository name and connected GitHub remote; initiated Phase 1B mechanistic activation probing across 720 `3×4` probes + 6-domain cross-domain Summarization contrast suite (Healthcare, Python, SQL, Finance, Retail Ops, Shakespeare), relative overlap % analysis, SwiGLU matrix tracing, and interactive HTML dashboard. | `README.md`, `src/weight_scalpel/probing/*`, `docs/*` | Superseded (Scope Split) |
| **MH-005** | `2026-12-13 15:00 IST` | Strategic Stack Split & Refactor | Split project sequentially into two clean repositories: **Stage 1 (`27_SLM` / `weight-scalpel`)** focused 100% on Mechanistic Activation Investigation (Phase 1B only — renamed package to `weight_scalpel`, removed unlearning/1A eval code); **Stage 2 (`../28_SLM_Unlearn`)** created as sibling workspace containing all migrated unlearning specs, Retain/Forget benchmarks (864 examples), and Track A/B scaffolding. Executed full 750-probe + 15-showcase probing on `Qwen/Qwen3-1.7B` (M1 MPS `float16`) and generated interactive HTML dashboard & case study report. | `../28_SLM_Unlearn/*`, `pyproject.toml`, `README.md`, `configs/*`, `src/weight_scalpel/*`, `scripts/*`, `results/activations/*`, `tests/test_investigation.py`, `docs/*` | Completed |
| **MH-006** | `2026-12-13 16:11 IST` | Feature Brainstorm: Soft Neuron & Bucket Clustering | Proposed a 3-Level Neural Atlas framework: (1) exact per-neuron soft probability profiles (`P(fires|d)`, `P(d|fires)`, `P(t|fires)`, entropy purity) for all `172,032` MLP neurons (`1.06B` weights) & `448` heads (`350M` weights); (2) within-layer soft functional clustering (`K` logical buckets per layer via GMM/NMF/soft cosine clustering) rather than arbitrary index-adjacent slicing due to transformer permutation symmetry; (3) optional expansion to 4–6 full Domain × Task domains to separate Healthcare from General English prose. | `docs/MAPPING_HISTORY.md` | Approved (Full Per-Neuron + Buckets) |
| **MH-007** | `2026-12-13 16:13 IST` | Feature Build: 172k Per-Neuron Soft Classification Atlas | Approved & built full layer-by-layer, neuron-by-neuron soft Domain & soft Task classification for all `172,032` MLP neurons + `448` attention heads (`neuron_soft_atlas.parquet`), within-layer soft functional buckets (`28×12=336` buckets — **17.5× sharper Domain purity & 35.8× sharper Task purity** than naive adjacent-index slicing), reusable `activation_cache.npz` (`--from-cache` support), Tab 5 interactive Soft Neuron & Bucket Explorer in HTML dashboard, and `scripts/inspect_neuron.py` CLI. | `src/weight_scalpel/probing/soft_atlas.py`, `src/weight_scalpel/probing/dashboard.py`, `scripts/run_probing.py`, `scripts/inspect_neuron.py`, `tests/test_investigation.py`, `results/activations/*`, `docs/*` | Completed |
| **MH-008** | `2026-12-13 16:44 IST` | Visual Upgrade: Full 172k Color-Coded Per-Neuron Canvas | Upgraded Tab 5 of `weight_scalpel_dashboard.html` with a packed uint8 binary atlas of ALL `172,032` individual neurons (`28 × 6,144`) rendered as an interactive color-coded `96 × 64` per-neuron visual grid per layer, with Color-By toggles (Domain Soft RGB, Task Soft Color, 12 Functional Buckets, Domain-vs-Task Dominance), Raw-Index vs. Bucket-Sorted layout toggle, live hover/click inspector, and neuron-ID crosshair finder. | `src/weight_scalpel/probing/soft_atlas.py`, `src/weight_scalpel/probing/dashboard.py`, `scripts/run_probing.py`, `results/activations/weight_scalpel_dashboard.html`, `docs/MAPPING_HISTORY.md` | Completed |
| **MH-009** | `2026-12-13 16:52 IST` | Deliverable: IEEE-Grade White Paper (`.docx`) | Added reproducible white paper generator (`scripts/build_whitepaper.py` + `src/weight_scalpel/probing/whitepaper.py`) producing 6 publication-grade 300-DPI figures (architecture/SwiGLU diagram, double dissociation & 28-layer curves, 12×12 & 6×6 heatmaps, ANOVA atlas, Layer 17 raw-vs-bucket visual proof, live Input→Firing→Output walkthroughs) embedded into a human-friendly, IEEE-grade Word white paper (`docs/weight_scalpel_whitepaper.docx`). | `pyproject.toml`, `scripts/build_whitepaper.py`, `src/weight_scalpel/probing/whitepaper.py`, `docs/whitepaper_figures/*`, `docs/weight_scalpel_whitepaper.docx`, `docs/MAPPING_HISTORY.md` | Completed |
| **MH-010** | `2026-12-13 17:27 IST` | Visual Polish: Masked-Diagonal Heatmaps | Masked trivial `100%` self-overlap diagonals (neutral slate `—`) and switched all `12×12` and `6×6` overlap heatmaps in both `weight_scalpel_dashboard.html` and `docs/weight_scalpel_whitepaper.docx` (`fig3_overlap_heatmaps.png`) to off-diagonal auto-scaled high-contrast palettes (`PowerNorm` / off-diagonal quantile scaling) so off-diagonal domain & task structure pops clearly. | `src/weight_scalpel/probing/dashboard.py`, `src/weight_scalpel/probing/whitepaper.py`, `results/activations/weight_scalpel_dashboard.html`, `docs/whitepaper_figures/fig3_overlap_heatmaps.png`, `docs/weight_scalpel_whitepaper.docx`, `docs/MAPPING_HISTORY.md` | Completed |
| **MH-011** | `2026-12-13 17:40 IST` | White Paper Review + 16:9 Video Slide Deck PDF | Reviewed & upgraded `docs/weight_scalpel_whitepaper.docx` with skimmable tabular structures (Hypotheses & Verdicts, Dataset Provenance, GitHub Artifact/Log Index, and a dedicated Bridge Table connecting findings to Selective Unlearning [Retraining & Weight-Space Programming], Domain-Aware Pruning, Targeted Distillation, and Weight Adjustment); built a 12-slide 16:9 widescreen presentation PDF (`docs/weight_scalpel_presentation.pdf`) tailored for video storytelling; updated `README.md` for GitHub reviewers. | `src/weight_scalpel/probing/whitepaper.py`, `src/weight_scalpel/probing/presentation.py`, `scripts/build_whitepaper.py`, `scripts/build_presentation.py`, `docs/weight_scalpel_whitepaper.docx`, `docs/weight_scalpel_presentation.pdf`, `README.md`, `docs/MAPPING_HISTORY.md` | Completed |
| **MH-012** | `2026-12-13 18:49 IST` | Monorepo Pivot + Exp 02 Selective Pruning Draft | Pivoted to a single multi-experiment monorepo layout inside `weight-scalpel` (`common/`, `exp01_activation_probing/`, `exp02_domain_pruning/`) rather than creating separate repos per experiment; drafted Experiment 02 (`docs/EXP02_PRUNING_DESIGN.md`) covering 6 pruning/weight-surgery strategies (Soft Damping, Structured Zeroing, Physical Neuron Removal, Differential Wanda Connection Pruning, Active Sign-Flip/Noise Surgery, Hybrid MLP+Attn) + 2 controls, benchmarked before/after across Healthcare, Python, SQL, and Finance. | `docs/EXP02_PRUNING_DESIGN.md`, `docs/MAPPING_HISTORY.md` | Draft (Awaiting Approval) |

---

## Detailed Change Log

### [MH-001] Initial Project Vision, Phase 1 Activation Hypothesis & Documentation Setup

- **Timestamp:** `2026-12-13 14:12 IST (+05:30)`
- **Change Type:** `Initial Request / Project Charter`
- **Status:** `Documented`

#### User Request Captured
1. **Target Model Class:** Any open-source, open-weight SLM or LLM (e.g., a healthcare-capable SLM/LLM).
2. **Core Goal — Selective Capability Unlearning:**
   - **Retain Domain (Healthcare / Medical):** Preserve baseline performance on medical information extraction, summarization of patient notes / doctor notes / discharge summaries, and QA / inference over patient details and clinical records.
   - **Forget Domain (Programming — starting with Python, extensible to SQL and other non-medical capabilities):** Degrade capabilities so outputs become gibberish, garbage, dump/junk, out-of-context, or non-functional.
3. **Experimental Workflow:**
   - Establish baseline performance on Python programming (and healthcare tasks).
   - Modify model weights selectively.
   - Re-evaluate to confirm Python degrades while Healthcare remains at par.
4. **Weight Modification Approaches Identified:**
   - **Approach 1 — Model Retraining / Fine-Tuning:** Update model weights using curated datasets (supporting full-weight updates, last 5–10% layer updates, or selective weight updates).
   - **Approach 2 — Weight-Space Programming:** Directly modify SLM weights, including using an LLM to inspect and tweak the weights of an SLM.
5. **Phase 1 Prerequisite — Mechanistic Activation Analysis:**
   - Before modifying weights, analyze internal activations to answer: *Do different sets of neurons/weights fire for different **domains** (Healthcare vs. Programming), whereas common/shared sets of neurons fire for the same **task/skill** (e.g., Summarization or Inference) irrespective of domain?*
6. **Documentation & Tracking Requirements:**
   - Create a formal Markdown project draft/specification understandable by both humans and AI agents in the workspace folder.
   - Create and maintain a separate timestamped Mapping History file recording the initial request and every subsequent feature or change discussed.

#### Mapping to Project Artifacts
- Created [`PROJECT_SPEC.md`](./PROJECT_SPEC.md) (`v0.1.0-draft`):
  - Sections 1–3: Formalized Executive Summary, Retain vs. Forget capability definitions, and the 2D **Domain × Task** factorial probing matrix + set-theoretic neuron partitioning model ($N_{\text{skill}}$, $N_{\text{retain}}$, $N_{\text{forget\_only}}$).
  - Sections 4–6: Structured Phases 0–3 (prioritizing Phase 1 activation analysis), Track A (Retraining) vs. Track B (Weight-Space Programming), evaluation metrics, and planned repository structure.
  - Sections 7–8: Listed open technical decisions and embedded persistent agent instructions to keep `MAPPING_HISTORY.md` synchronized.
- Created [`MAPPING_HISTORY.md`](./MAPPING_HISTORY.md) with initial entry `MH-001`.

---

### [MH-002] Mandatory Auto-Logging Rule, M1 Hardware Constraint & Local Case Study Design (Model + Datasets)

- **Timestamp:** `2026-12-13 14:17 IST (+05:30)`
- **Change Type:** `Process Policy + Feature / Research Design`
- **Status:** `Proposed (Awaiting User Approval to Begin Phase 0/1 Implementation)`

#### User Request Captured
1. **Standing Process Rule:** Whenever any new feature, edit, or change is discussed, `MAPPING_HISTORY.md` MUST be updated automatically by default—irrespective of whether the user explicitly asks to update it.
2. **Hardware Constraint:** Target local execution on the user's **M1 MacBook Air** (verified via system inspection: **Apple M1, 16 GB Unified RAM, 66 GiB free disk**, with `python3`, `uv`, and `conda` available).
3. **Case Study Design & Research:**
   - Research and select a feasible open-source, open-weight SLM runnable locally on the M1 MacBook Air.
   - Research and propose the datasets needed to test whether different weights/neurons fire for different **domains** (Healthcare vs. Python/SQL) vs. different **tasks/skills** (Summarization, Extraction, QA/Inference, Generation), plus Retain/Forget evaluation benchmarks.

#### Research & Design Outcomes Mapped
- Created [`CASE_STUDY_DESIGN.md`](./CASE_STUDY_DESIGN.md) (`v0.1.0`):
  - **Primary Model Recommended:** `Qwen/Qwen2.5-1.5B-Instruct` (~3.1 GB fp16, ungated Apache 2.0, 61.6% HumanEval, 28 layers × 8,960 MLP neurons = 250,880 total MLP neurons), benchmarked against `Qwen3-1.7B`, `Qwen2.5-3B-Instruct`, `Gemma-2-2B-it` (Gemma Scope SAE bonus), `Llama-3.2-3B-Instruct`, and `MedGemma-4B-it`.
  - **Two-Layer Open-Access Dataset Architecture (100% Ungated Hugging Face):**
    - *Healthcare (Retain):* `AGBonnet/augmented-clinical-notes`, `omi-health/medical-dialogue-to-soap-summary`, `starmpcc/Asclepius-Synthetic-Clinical-Notes`, `qiaojin/PubMedQA` (`pqa_labeled`).
    - *Programming (Forget):* `openai/openai_humaneval`, `google-research-datasets/mbpp` (`sanitized`), `google/code_x_glue_ct_code_to_text` (`python`), `b-mc2/sql-create-context`.
    - *Layer 1:* Length- and template-matched `3 × 4` Domain × Task factorial probing set (600–1,200 probes) to eliminate surface-artifact confounders.
    - *Layer 2:* Strictly disjoint held-out evaluation benchmarks for Phase 1 baseline and Phase 3 post-unlearning scoring.
  - **Phase 1 Activation Protocol:** Full-model hooking of SwiGLU MLP neurons, attention heads, and residual stream across content vs. decision-boundary tokens, with 12 × 12 similarity matrices, per-neuron 2-way (`Domain` vs. `Task`) ANOVA variance decomposition, and a non-destructive runtime hook ablation sanity check.
- Updated [`PROJECT_SPEC.md`](./PROJECT_SPEC.md) (`v0.2.0-draft`):
  - Synchronized Section 7 with verified M1 specs and proposed model/dataset stack.
  - Hardened Section 8 (Agent Operating Instructions) to enforce automatic default logging to `MAPPING_HISTORY.md` on every discussed change.
- Appended `MH-002` to [`MAPPING_HISTORY.md`](./MAPPING_HISTORY.md).

---

### [MH-003] Model Selection (`Qwen/Qwen3-1.7B`), Production Repository Setup & Local Asset Acquisition

- **Timestamp:** `2026-12-13 14:28 IST (+05:30)`
- **Change Type:** `Model Lock-In + Infrastructure & Engineering Setup`
- **Status:** `Completed (Verified via pytest & ruff)`

#### User Request Captured
1. **Primary Model Confirmed:** Start the case study with **`Qwen/Qwen3-1.7B`** (1.7B parameters, `28` layers, `hidden_size=2048`, `intermediate_size=6144` → `172,032` MLP neurons, `16` attention heads, ungated Apache 2.0).
2. **Environment Manager:** Use **`uv`** to initialize the Python virtual environment and lock all required dependencies (`pyproject.toml` + `uv.lock`).
3. **Production-Grade Folder Hierarchy:**
   - Dedicated `docs/` directory for all project documentation (`PROJECT_SPEC.md`, `CASE_STUDY_DESIGN.md`, `MAPPING_HISTORY.md`).
   - Dedicated `models/` directory for locally downloaded model snapshots (`models/Qwen3-1.7B/`).
   - Dedicated `data/` hierarchy (`data/raw/`, `data/processed/probes/`, `data/processed/benchmarks/`, `data/manifests/`).
   - Dedicated `configs/`, `scripts/`, `src/slm_unlearn/`, `tests/`, `notebooks/`, and `results/` directories.
4. **Asset Acquisition:** Download `Qwen/Qwen3-1.7B` locally AND download & prepare the full Phase 1/2 dataset suite with reproducible scripts and automated verification tests.

#### Mapping to Project Artifacts
- Moved `PROJECT_SPEC.md`, `CASE_STUDY_DESIGN.md`, and `MAPPING_HISTORY.md` into [`docs/`](./).
- Created root [`README.md`](../README.md), [`pyproject.toml`](../pyproject.toml), and [`.gitignore`](../.gitignore).
- Created typed configs under `configs/` (`model.yaml`, `datasets.yaml`, `probing.yaml`), installable package under `src/slm_unlearn/`, reproducible scripts under `scripts/`, and automated smoke tests under `tests/test_setup.py` (`ruff check`: 0 errors; `pytest`: 3/3 passed in 8.91s).
- Downloaded `Qwen/Qwen3-1.7B` locally into `models/Qwen3-1.7B/` (`3.8 GB` on disk; `3.22 GB` allocated on Apple MPS in `bfloat16`; verified 28 layers, 172,032 MLP neurons, 448 attention heads, clean non-thinking generation).
- Downloaded all 8 ungated Hugging Face datasets into `data/raw/` (`987 MB` total `data/` footprint) and generated **720** Layer 1 factorial probes (`12 cells × 60`) + **864** Layer 2 strictly disjoint benchmarks (`500` Retain Healthcare + `364` Forget Python/SQL) with `0` overlap verified in `data/manifests/dataset_manifest.json`.
- Synchronized [`PROJECT_SPEC.md`](./PROJECT_SPEC.md) and [`CASE_STUDY_DESIGN.md`](./CASE_STUDY_DESIGN.md) to reflect `Qwen/Qwen3-1.7B` and the production directory hierarchy.

---

### [MH-004] Repository Connection (`weight-scalpel`), Phase 1 Activation Probing, Relative Overlap Scoring & Interactive HTML Visual Guide

- **Timestamp:** `2026-12-13 14:52 IST (+05:30)`
- **Change Type:** `Repository Setup + Phase 1 Research Execution + Interactive Visualization Feature`
- **Status:** `Completed (Verified via ruff & pytest — 9/9 passed)`

#### User Request Captured
1. **GitHub Repository Setup:** Adopt **`weight-scalpel`** as the project repository name, initialize git, connect remote `https://github.com/aitodayclub/weight-scalpel.git`, and push to `main`.
2. **Phase 1A — Quantitative Baseline:** Establish baseline Retain (Healthcare) and Forget (Python/SQL) performance metrics on untouched `Qwen/Qwen3-1.7B`.
3. **Phase 1B — Mechanistic Activation Probing & Relative Overlap Scoring:**
   - Capture neuron/weight activations across all **720** `3 × 4` Domain × Task probes.
   - Add a **6-Domain Summarization Contrast Set** (Healthcare, Python, SQL, Finance, Retail Operations, Shakespeare Poetry) to directly measure **Same Task, Different Domain** neuron overlap %.
   - Compute explicit **relative scoring & percentage overlap** for:
     - **Same Task, Different Domain** (e.g., Summarization across 6 domains; Extraction, QA, Generation across 3 domains).
     - **Same Domain, Different Task** (e.g., inside Healthcare: Summarization vs. Extraction vs. QA/Inference vs. Generation).
     - **Different Domain, Different Task** (cross-control baseline).
4. **Interactive HTML Visual Guide:**
   - Build a rich, self-contained interactive HTML visualization showing:
     - Question → Answer → Exact neurons firing across all 28 layers and the SwiGLU matrix multiplication flow (`W_gate`, `W_up`, `W_down` active weight slices & top contributing neurons).
     - Side-by-side Question Comparator with live overlap % (Shared vs. Unique neurons).
     - Interactive `12 × 12` Domain × Task overlap heatmaps, 6-domain Summarization overlap matrix, layer-by-layer depth curves, 2-way ANOVA surgical target quadrants, and the Phase 1A baseline scorecard.

#### Mapping to Project Artifacts
- Updated [`README.md`](../README.md) with `# weight-scalpel` branding; initialized Git repo and linked `origin` to `https://github.com/aitodayclub/weight-scalpel.git`.
- Building `src/slm_unlearn/probing/` (activation capture hooks, SwiGLU matrix-contribution tracer, 6-domain contrast probes, overlap % & 2-way ANOVA analyzer, interactive HTML dashboard generator).
- Building `src/slm_unlearn/eval/` (quantitative baseline evaluator for Healthcare Retain + Python/SQL Forget benchmarks).
- Building CLI entrypoints `scripts/run_probing.py` and `scripts/run_baseline.py` and verification tests.

---

### [MH-005] Sequential Stack Split: `weight-scalpel` (Stage 1 Investigation) vs. `28_SLM_Unlearn` (Stage 2 Unlearning)

- **Timestamp:** `2026-12-13 15:00 IST (+05:30)`
- **Change Type:** `Architectural Scope Split & Full Codebase Refactor + Stage 1 Execution`
- **Status:** `Completed (Verified via ruff & pytest)`

#### User Request Captured
1. **Stage 1 Scope Tightening (`27_SLM` / `weight-scalpel`):** Focus this repository **exclusively on Mechanistic Activation Investigation (Task 1B)**—analyzing which neurons, attention heads, and SwiGLU weight slices fire across domains and tasks, relative overlap %, and interactive HTML visualization. Do **not** include Phase 1A unlearning baselines or Phase 2 unlearning code here.
2. **Stage 2 Separation (`../28_SLM_Unlearn`):** Create a dedicated sibling directory `28_SLM_Unlearn` and migrate all unlearning-related documentation, configs, held-out Retain/Forget benchmarks, and unlearning code scaffolding there so the two stages build sequentially in stack-flow order.
3. **Full Refactor:** Update `README.md`, `pyproject.toml`, configs, package modules, scripts, tests, and `docs/` cleanly to reflect Stage 1's pure investigation focus.

#### Mapping to Project Artifacts
- Created sibling workspace `/Users/whitetiger/Desktop/WhiteTiger/17_projects/28_SLM_Unlearn/` and migrated `UNLEARNING_SPEC.md`, `MAPPING_HISTORY.md`, `configs/benchmarks.yaml`, `864` pre-built Retain/Forget benchmark JSONLs, and `src/slm_unlearn/{eval,unlearning}/` stubs.
- Refactored `27_SLM` package cleanly from `slm_unlearn` to **`weight_scalpel`** (`pyproject.toml` name `weight-scalpel`, `src/weight_scalpel/`), replaced `configs/datasets.yaml` with probe-only `configs/probes.yaml`, and replaced `scripts/prepare_datasets.py` with `scripts/prepare_probes.py`.
- Rewrote [`README.md`](../README.md), [`PROJECT_SPEC.md`](./PROJECT_SPEC.md) (`v0.4.0`), and [`CASE_STUDY_DESIGN.md`](./CASE_STUDY_DESIGN.md) (`v0.3.0`) to reflect pure Stage 1 investigation.
- Switched `configs/model.yaml` to Apple M1 native `float16` (2× faster than `bfloat16` on M1 MPS, finite verified) and executed full Stage 1 mechanistic probing (`scripts/run_probing.py`) across `720` Domain × Task probes + `30` Finance/Retail/Shakespeare contrast probes + `15` live Q→A SwiGLU matrix traces.
- Generated [`results/activations/weight_scalpel_dashboard.html`](../results/activations/weight_scalpel_dashboard.html), [`results/activations/CASE_STUDY_REPORT.md`](../results/activations/CASE_STUDY_REPORT.md), [`results/activations/probing_report.json`](../results/activations/probing_report.json), and [`results/activations/neuron_masks.npz`](../results/activations/neuron_masks.npz) (`13,745` Python-Exclusive, `44,730` Healthcare-Exclusive, `23,092` SQL-Exclusive, `26,692` Shared Task/Skill neurons).

---

### [MH-006] Brainstorming: Per-Neuron Soft Probability Profiles & Within-Layer Logical Bucketing

- **Timestamp:** `2026-12-13 16:11 IST (+05:30)`
- **Change Type:** `Feature Brainstorm & Framework Design`
- **Status:** `Proposed (Awaiting User Selection)`

#### User Request Captured
1. **Soft Clustering & Probability Scoring:** Assign soft probability scores across multiple domains and tasks (e.g., *P(Healthcare) = 20%, P(Summarization) = 30%, P(QA) = 4%*) rather than only hard labels.
2. **Granularity & Computational Feasibility on 1.7B Parameters:** Explore whether we can score **every individual neuron / weight**, or group neurons **within each single layer** into logical buckets (e.g., buckets strictly inside the same layer) with a probability profile per bucket.
3. **Brainstorm First:** Design a mathematically sound, computationally viable framework before implementing.

#### Framework Design Proposed
- **Level 1 — Exact Per-Neuron Soft Probability Atlas (`172,032` MLP neurons + `448` Attention Heads = ~1.41B of 1.72B params):** 100% feasible on M1 in seconds; computes both Conditional Firing Rates $P(\text{fires}\mid d)$, $P(\text{fires}\mid t)$ and Bayesian Soft Membership Posteriors $P(d\mid\text{fires})$, $P(t\mid\text{fires})$ plus Domain/Task specialization purity ($1 - H_{\text{norm}}$).
- **Level 2 — Within-Layer Functional Soft Buckets (`28` layers × `K` clusters/layer):** Explains why raw adjacent-index slicing (`#0..#999`) washes out signal due to Transformer neuron permutation symmetry, and proposes **within-layer soft functional clustering** (GMM / Soft Cosine / NMF) + optional permutation sorting so buckets stay strictly single-layer while being functionally crisp.
- **Level 3 — Domain × Task Matrix Expansion Options:** Prototype immediately on current `3×4` probes vs. expand to a clean `4×4` or `6×4` multi-domain matrix (adding neutral English prose / Finance / Retail / Literature across all 4 tasks).

---

### [MH-007] Full Layer-by-Layer, Neuron-by-Neuron Soft Domain & Task Classification Atlas (`172,032` Neurons)

- **Timestamp:** `2026-12-13 16:13 IST (+05:30)`
- **Change Type:** `Feature Approval & Implementation`
- **Status:** `Completed (Verified via ruff, pytest 5/5 & CLI)`

#### User Request Captured
1. **Per-Neuron Soft Classification:** Track **every single neuron, layer by layer** across all `28` layers (`172,032` MLP neurons + `448` attention heads), assigning both **Domain-specific soft probability scores** and **Task-specific soft probability scores** (no hard-only labels).
2. **Within-Layer Bucketing:** Complement exact per-neuron tracking with single-layer soft functional buckets (`K = 12` per layer) and benchmark sharpness against naive adjacent-index slicing.
3. **Interactive Exploration & Fast Querying:** Surface layer-by-layer soft bucket & per-neuron probabilities in `weight_scalpel_dashboard.html` (Tab 5), persist the full 172,032-neuron atlas to Parquet (`neuron_soft_atlas.parquet`), cache raw activation tensors (`activation_cache.npz`) for instant re-analysis, and provide a CLI inspector (`scripts/inspect_neuron.py`).

#### Mapping to Project Artifacts
- Created `src/weight_scalpel/probing/soft_atlas.py` and generated lossless `neuron_soft_atlas.parquet` (`172,032` rows) + `attention_soft_atlas.parquet` (`448` rows): `51,543` high Domain-purity neurons (`29.96%`), `122,309` high Task-purity decision-boundary neurons (`71.10%`), and `336` within-layer soft functional buckets (**17.5× sharper Domain purity** and **35.8× sharper Task purity** than naive adjacent-index buckets).
- Updated `scripts/run_probing.py` with local `activation_cache.npz` persistence & `--from-cache` flag.
- Added `scripts/inspect_neuron.py` for instant CLI lookups by `(layer, neuron)`, top domain/task specialists, or layer buckets.
- Extended `src/weight_scalpel/probing/dashboard.py` with **Tab 5: Soft Neuron & Bucket Atlas** and `tests/test_investigation.py` with exact probability sum-to-1 and bucket-sharpness assertions.

---

### [MH-008] Interactive Color-Coded Per-Neuron Visual Grid for All `172,032` Neurons (`28 × 6,144`)

- **Timestamp:** `2026-12-13 16:44 IST (+05:30)`
- **Change Type:** `Interactive Visualization Upgrade`
- **Status:** `Completed (Rebuilt from cache in 15s, pytest 5/5 passed)`

#### User Request Captured
- Add a visual, color-coded dashboard view where every single layer and every single neuron can be inspected visually by color coding.

#### Mapping to Project Artifacts
- Packing all `172,032` neurons (`10` uint8 fields/neuron = `1.72 MB` Base64-encoded) in `src/weight_scalpel/probing/soft_atlas.py` (excluded from `probing_report.json` to keep JSON lean, embedded directly in `weight_scalpel_dashboard.html`).
- Upgrading Tab 5 in `src/weight_scalpel/probing/dashboard.py` with an interactive `96 × 64` per-neuron Canvas map (1 tile = 1 exact neuron `#0..6143`) with Color-By switches (`Domain Soft RGB`, `Task Soft Color`, `12 Functional Buckets`, `Domain vs. Task`), `Raw Index` vs. `Sorted by Bucket` visual reorganization toggle, hover tooltip, click-to-pin card, and neuron-ID crosshair locator.

---

### [MH-009] IEEE-Grade, Human-Friendly White Paper (`docs/weight_scalpel_whitepaper.docx`)

- **Timestamp:** `2026-12-13 16:52 IST (+05:30)`
- **Change Type:** `Research Report / Publication Deliverable`
- **Status:** `Completed (6 figures visually inspected, DOCX verified, ruff 0 errors)`

#### User Request Captured
- Draft a visually appealing, IEEE-caliber `.docx` white paper capturing all hypotheses, architecture & layer diagrams, empirical results, intermediate SwiGLU analysis, and real Input → Output walkthroughs using concise bullet points and clear, human-friendly (non-overly-abstract) language.

#### Mapping to Project Artifacts
- Adding `python-docx` via `uv`.
- Creating reproducible white paper & 300-DPI figure builder (`scripts/build_whitepaper.py`).
- Generating 6 publication figures under `docs/whitepaper_figures/` and compiling `docs/weight_scalpel_whitepaper.docx`.

---

### [MH-010] Masked-Diagonal, Off-Diagonal Scaled Heatmap Color Scheme (HTML + DOCX)

- **Timestamp:** `2026-12-13 17:27 IST (+05:30)`
- **Change Type:** `Visualization Polish / Color Scale Upgrade`
- **Status:** `Completed (Visually inspected, pytest 5/5 passed)`

#### User Request Captured
- Remove the visual domination of the trivial `100%` self-overlap diagonal in all correlation/overlap heatmaps (both interactive HTML dashboard and Word white paper) by using a high-contrast color scheme focused strictly on off-diagonal variation.

#### Mapping to Project Artifacts
- Updated `renderOverlapTab()` in `src/weight_scalpel/probing/dashboard.py` to mask diagonal entries (`null` / neutral slate `"—"`) and auto-scale color bounds strictly from off-diagonal min/max (with crisp non-linear high-contrast stops).
- Updated `generate_fig3_heatmaps()` in `src/weight_scalpel/probing/whitepaper.py` to mask `i == j` (`np.nan` rendered in neutral slate `"—"`) and apply `matplotlib.colors.PowerNorm(gamma=0.55)` over off-diagonal bounds (`YlOrRd` / `PuBuGn` / `magma_r`-style crisp sequential palette).
- Rebuilt `results/activations/weight_scalpel_dashboard.html`, `docs/whitepaper_figures/fig3_overlap_heatmaps.png`, and `docs/weight_scalpel_whitepaper.docx`.

---

### [MH-011] White Paper Tabular Review, Future-Bridge Synthesis & 16:9 Video Presentation PDF

- **Timestamp:** `2026-12-13 17:40 IST (+05:30)`
- **Change Type:** `Documentation Polish + Executive Slide Deck Deliverable`
- **Status:** `Completed (All 12 slides visually inspected, DOCX verified, ruff 0 errors, pytest 5/5 passed)`

#### User Request Captured
1. **White Paper Review & Skimmable Tables (`docs/weight_scalpel_whitepaper.docx`):**
   - Review and strengthen the white paper with crisp tabular structures covering Hypotheses & Verdicts, Dataset Provenance, GitHub Artifact/Log Auditability, and a clear future direction toward Selective Capability Unlearning (building a Healthcare-centric SLM while suppressing non-medical domains).
2. **Bridge to Downstream ML Applications:**
   - Connect Stage 1's empirical findings directly to **Model Pruning**, **Model Distillation**, **Precision Weight Adjustment**, and **Selective Capability Unlearning** (both *Targeted Retraining* and *Weight-Space Programming*)—as a conceptual bridge rather than a premature Stage 2 tutorial.
3. **Widescreen Presentation PDF (`docs/weight_scalpel_presentation.pdf`):**
   - Build a clean, composed, slide-by-slide 16:9 presentation PDF suitable for screen-recording a walkthrough video telling the complete story: Problem Statement → Thought Process → Model & Datasets → Hypotheses → Architecture → Empirical Results → Limitations → Future Bridge.

#### Mapping to Project Artifacts
- Upgrading `src/weight_scalpel/probing/whitepaper.py` & regenerating `docs/weight_scalpel_whitepaper.docx`.
- Adding `src/weight_scalpel/probing/presentation.py` & `scripts/build_presentation.py` to generate 12-slide 16:9 `docs/weight_scalpel_presentation.pdf`.
- Updating `README.md` with a clean reviewer navigation table linking all white paper, slide deck, interactive HTML, and mapping history artifacts.

---

### [MH-012] Multi-Experiment Monorepo Restructure Proposal & Experiment 02 (Selective Domain Pruning & Weight Surgery) Draft

- **Timestamp:** `2026-12-13 18:49 IST (+05:30)`
- **Change Type:** `Architecture Pivot (Single Monorepo) + Experiment 02 Design Draft`
- **Status:** `Approved — Executed under MH-013`

#### User Request Captured
1. **Single Multi-Experiment Repository:** Keep all sequential experiments cleanly separated inside the same `weight-scalpel` repo (shared `common/` utilities + distinct `exp01_activation_probing/` and `exp02_domain_pruning/` hierarchies) rather than creating a new repo for each experiment.
2. **Experiment 02 — Domain-Specific Benchmarking & Selective Coding Pruning:**
   - Benchmark untouched `Qwen/Qwen3-1.7B` across **Healthcare**, **Python**, **SQL**, and **Finance**.
   - Explore the full spectrum of pruning & weight modification techniques targeting coding-exclusive neurons/connections (those that never or rarely fire on Healthcare): **Soft Weight Damping**, **Structured Neuron Zeroing**, **Physical Structured Neuron Removal**, **Unstructured Connection Pruning (Differential Wanda)**, **Active Sign-Flip / Noise Surgery**, and **Hybrid MLP + Attention Head Pruning** (+ Random & Shared-Skill controls).
   - Re-benchmark the altered/pruned models on the exact same held-out test sets to quantify **Healthcare retention (% drop, if any)** vs. **Python/SQL degradation**.
3. **Draft First:** Present the complete restructure & experimental design draft before refactoring or executing.

#### Mapping to Project Artifacts
- Created [`docs/EXP02_PRUNING_DESIGN.md`](./EXP02_PRUNING_DESIGN.md) (`v0.1.0-draft`), grounded in exact zero-Healthcare / high-Coding neuron counts queried from `neuron_soft_atlas.parquet` (`26,130` zero-HC Python neurons = `15.2%`; `32,619` zero-HC Coding neurons = `19.0%`; `22,622` double-guarded Coding neurons = `13.2%`).
- Logged `MH-012` in [`docs/MAPPING_HISTORY.md`](./MAPPING_HISTORY.md).

---

### [MH-013] Multi-Experiment Monorepo Restructure & Full Execution of Experiment 02 (Python + SQL Selective Pruning)

- **Timestamp:** `2026-12-13 18:55 IST (+05:30)`
- **Change Type:** `Repository Restructure + Experiment 02 Implementation & Execution`
- **Status:** `Completed (Verified via ruff & pytest — 9/9 passed)`

#### User Request Captured
1. **Target Both Python & SQL:** Suppress all programming capabilities (both Python code generation and SQL query generation) while preserving Healthcare performance and monitoring Finance as a collateral control.
2. **Clear Multi-Experiment Monorepo Structure:** Keep all experiments in `weight-scalpel` with unmistakable separation across `common/`, `exp01_activation_probing/`, and `exp02_domain_pruning/` for configs, docs, source code, runnable scripts, data, results, and tests.
3. **Full Execution:** Proceed directly with restructuring, building strictly disjoint benchmarks, baseline evaluation, pruning/weight-surgery sweep (`S1–S6` + `C1–C2`), and interactive Pareto + Before/After reporting.

#### Mapping to Project Artifacts
- Restructured `configs/`, `data/`, `docs/experiments/`, `experiments/`, `src/weight_scalpel/`, `results/`, and `tests/` into unified `common/`, `exp01_activation_probing/`, and `exp02_domain_pruning/` namespaces.
- Building `src/weight_scalpel/exp02_domain_pruning/` (`config.py`, `schemas.py`, `benchmarks.py`, `metrics.py`, `strategies.py`, `evaluator.py`, `report.py`, `dashboard.py`) and runnable scripts under `experiments/exp02_domain_pruning/`.

---

### [MH-014] Discovery & Guarding of Massive-Activation Sink Neuron (`L2 #1821`) in Experiment 02 Pruning

- **Timestamp:** `2026-12-13 21:45 IST (+05:30)`
- **Change Type:** `Scientific Discovery + Safety-Gate Refinement (Experiment 02)`
- **Status:** `Completed (Integrated into strategies.py)`

#### Empirical Discovery Captured
- During the initial Tier 1 sweep on `Qwen/Qwen3-1.7B`, `S2 Structured Zeroing` jumped cleanly at `1%` (`+9.9%` HC PPL, `+78.4%` SQL PPL, `5.00x` selectivity) but exploded to `+42,949%` PPL across all domains at `3%`.
- Forensic inspection of the `1%–3%` ranked neurons isolated the exact culprit: **`Layer 2, Neuron #1821`** (`global_mean_act = 148.80`, the **#4 highest-energy neuron** in the entire `172,032`-neuron model — a classic Transformer *Massive Activation / Attention Sink* anchor) plus high-energy `Layer 27` residual-norm anchors. Because `L2 #1821` stays massively active on *every* prompt (merely slightly higher on SQL than Healthcare), z-score thresholding mislabeled it `fire_prob_healthcare = 0%`.

#### Mapping to Project Artifacts
- Upgraded `build_pruning_rankings()` in [`src/weight_scalpel/exp02_domain_pruning/strategies.py`](../src/weight_scalpel/exp02_domain_pruning/strategies.py) with a **Massive-Activation & Raw-Energy Ratio Guard**:
  1. Excludes the top `2%` highest Healthcare raw-energy backbone neurons (`rms_hc * w_down_norm >= p98`) — automatically protecting `L2 #1821` and `L27` calibration anchors.
  2. Weights candidate ranking by genuine raw-energy selectivity `max(0, rms_code / (rms_hc + 1e-4) - 1.0)` rather than z-score fire rate alone, ensuring targeted neurons carry substantially higher absolute SwiGLU energy on Python/SQL than on Healthcare.

---

### [MH-015] Resumable Fast-Track Tier 2 Execution (`--resume-tier2`) for User Terminal Run

- **Timestamp:** `2026-12-14 10:35 IST (+05:30)`
- **Change Type:** `Workflow Enhancement (Experiment 02)`
- **Status:** `Completed`

#### User Request Captured
- Fast-track remaining Tier 2 evaluation (`C1 Random Control` + `S3 Physical Pruning`) while keeping the already-completed `S4 Differential Wanda (15%)` and `S2 Structured Zeroing (5%)` finalists, and provide exact commands for the user to run directly in a separate terminal (with `caffeinate -i` to prevent macOS sleep).

#### Mapping to Project Artifacts
- Added `--resume-tier2` support to [`experiments/exp02_domain_pruning/run_pruning_sweep.py`](../experiments/exp02_domain_pruning/run_pruning_sweep.py) so existing finalists in `tier2_finalists.json` are preserved and skipped cleanly.

---

### [MH-016] Experiment 02 Completion: Tier 2 Finalists, S3 Physical Compression Proof, Pareto HTML Dashboard & Repo Sync

- **Timestamp:** `2026-12-14 10:56 IST (+05:30)`
- **Change Type:** `Experiment Completion + Documentation Sync + Verification`
- **Status:** `Completed`

#### Empirical Outcomes Verified
- **S4 Differential Wanda (`15%` synapses):** `PubMedQA 60.0% (+2.5pp)`, `SOAP ROUGE-L 26.4% (+0.6pp)`, `Medical Content F1 32.3% (+4.8pp)`, `Finance 74.3% (+1.1pp)`, `Clinical PPL 10.42 (+4.5%)` while **Python `pass@1` collapsed to `0.0%`** (`HumanEval 0.0%`, `MBPP 0.0%`) and **SQLite Exec dropped `100.0% → 6.2%`**.
- **S3 Physical Structured Pruning (`5%` = `8,601` coding neurons physically excised):** Shrunk `Qwen/Qwen3-1.7B` from `1,720,574,976` → `1,667,724,288` params (`-52.85M` = `-3.07%`, `100.8 MB` FP16 saved, `21.7 tok/s` vs `19.2 tok/s` masked `S2`) while obliterating **HumanEval `pass@1` (`0.0%`)**, **MBPP `pass@1` (`0.0%`)**, and **SQLite Exec (`0.0%`)**, keeping `SOAP ROUGE-L 25.7%`, `Medical Content F1 27.9%`, `Finance 73.1%`, and `Clinical PPL 10.71 (+7.4%)`.
- **C1 Random Control (`5%` matched sparsity):** Still solved `50.0%` MBPP, `18.8%` HumanEval, and `93.8%` SQLite Exec while degrading Clinical PPL worse (`11.66`, `+17.0%`) and SOAP (`22.2%`, `-3.6pp`) — causally proving Experiment 01's neuron map drives the selectivity.
- **Formal-Syntax Finding:** Strict `{}` JSON formatting dropped to `0%` even as extracted medical content F1 rose (`27.5% → 32.3%`), revealing that JSON curly-brace serialization shares circuits with Python/SQL syntax independently of clinical knowledge.

#### Mapping to Project Artifacts
- Generated [`results/exp02_domain_pruning/pruning_dashboard.html`](../results/exp02_domain_pruning/pruning_dashboard.html) & [`results/exp02_domain_pruning/PRUNING_ANALYSIS_REPORT.md`](../results/exp02_domain_pruning/PRUNING_ANALYSIS_REPORT.md).
- Updated master [`README.md`](../README.md) with multi-experiment navigation and full before-vs-after scorecards.
- Verified zero lint errors (`ruff`) and full test suite (`tests/test_exp01_activation_probing.py` + `tests/test_exp02_domain_pruning.py`).

---

### [MH-017] Full-Scale Experiment 02 Pruning Run & Healthcare-JSON-Guarded Strategy (`S7`)

- **Timestamp:** `2026-12-14 11:05 IST (+05:30)`
- **Change Type:** `Strategy Innovation (S7) + Full-Scale Multi-Strategy Evaluation Setup`
- **Status:** `Completed (All 11 Strategies + Baseline Verified, Dashboard & Report Synced)`

#### User Request Captured
1. Address the `-13.7 pp` Healthcare composite drop seen on `S2`/`S3` (caused by `HC JSON Valid` dropping `68.8% → 0.0%` while clinical SOAP/PubMedQA/Content F1 remained intact).
2. Upgrade from the 15-minute fast-track subset to a **full pruning strategy & full-model evaluation setup** covering all strategies (`S1–S7` + `C1–C2`) on the complete held-out benchmark suite (all `410` evaluation items + `210` PPL passages, `0` subsampling).

#### Mapping to Project Artifacts
- Adding **Strategy `S7` (`S7_json_guarded_zeroing` & `S7_json_guarded_wanda`)** to [`src/weight_scalpel/exp02_domain_pruning/strategies.py`](../src/weight_scalpel/exp02_domain_pruning/strategies.py), using per-cell `healthcare × extraction` RMS energy from Experiment 01's `activation_cache.npz` to shield structured clinical JSON formatting neurons while still suppressing Python & SQL execution.
- Adding a full-scale resumable runner [`experiments/exp02_domain_pruning/run_full_experiment.py`](../experiments/exp02_domain_pruning/run_full_experiment.py) that runs the complete `620`-item unsampled suite across Baseline + all pruning/weight-surgery strategies (`S1–S7` + `C1–C2`) with per-model checkpointing and `caffeinate -i` support.

---

### [MH-018] Experiment 02 Dashboard UX Upgrade: Vertical Chart Labels & Goal-Aligned Delta Color Coding

- **Timestamp:** `2026-12-14 12:01 IST (+05:30)`
- **Change Type:** `Interactive Visualization Polish (Experiment 02)`
- **Status:** `Completed`

#### User Request Captured
1. Fix overflowing X-axis labels on the multi-model Before-vs-After bar chart by switching labels to strictly **vertical (`-90°`)** with generous margins so all 11+ models fit cleanly inside the box.
2. Add **goal-aligned semantic delta badges & color coding** to every metric in the Detailed Tier 2 Benchmark Matrix so gains and losses are immediately scannable:
   - **Healthcare & Finance (Retain/Control):** Retained or improved = **Green**, drop = **Red**.
   - **Python & SQL (Forget Target):** Performance drop / Perplexity spike = **Green** (desired coding suppression!), preserved coding = **Red**.
   - Include `HC Content F1` alongside `HC JSON` so clinicians immediately distinguish intact clinical fact recall from strict `{}` JSON formatting.

#### Mapping to Project Artifacts
- Upgraded [`src/weight_scalpel/exp02_domain_pruning/dashboard.py`](../src/weight_scalpel/exp02_domain_pruning/dashboard.py) (`chart-before-after`, `tbl-tier2`, goal-aligned color legend, and multi-physical-variant Tab 4 support).
- Regenerated [`results/exp02_domain_pruning/pruning_dashboard.html`](../results/exp02_domain_pruning/pruning_dashboard.html).

---

### [MH-019] Executive Healthcare Task-Class & Clinical Persona Readiness Breakdown (Dashboard + Report)

- **Timestamp:** `2026-12-14 12:12 IST (+05:30)`
- **Change Type:** `Executive Reporting & Stakeholder Dashboard Feature (Experiment 02)`
- **Status:** `Completed`

#### User Request Captured
- Clearly separate Healthcare performance into explicit **clinical task classes mapped to real healthcare personas** (Doctors/Scribes — Clinical SOAP Summarization; Physicians/Researchers — Biomedical Q&A; Nurses/Care Coordinators — Human-Readable Medical Fact Extraction; Hospital IT/EHR — Strict JSON Serialization) so customers and leadership can immediately see:
  - Non-JSON clinician workflows remain intact (`+1.9 pp` on `S4`, `-0.5 pp` on `S5`, `-1.8 pp` on `S3`), while
  - Strict JSON extraction drops (`-68.8 pp`) specifically because raw JSON shares formal-syntax circuits with Python & SQL.

#### Mapping to Project Artifacts
- Added **Tab 2: Healthcare Persona & Task-Class Readiness** + split Clinician (Non-JSON) vs. Strict JSON bars in Tab 1 of [`src/weight_scalpel/exp02_domain_pruning/dashboard.py`](../src/weight_scalpel/exp02_domain_pruning/dashboard.py).
- Added the **Healthcare Persona & Task-Class Readiness Table** to [`src/weight_scalpel/exp02_domain_pruning/report.py`](../src/weight_scalpel/exp02_domain_pruning/report.py).
- Regenerated [`results/exp02_domain_pruning/pruning_dashboard.html`](../results/exp02_domain_pruning/pruning_dashboard.html) & [`results/exp02_domain_pruning/PRUNING_ANALYSIS_REPORT.md`](../results/exp02_domain_pruning/PRUNING_ANALYSIS_REPORT.md).

---

### [MH-020] Master README Update with Persona Readiness Matrix & Full GitHub Results Sync

- **Timestamp:** `2026-12-14 12:15 IST (+05:30)`
- **Change Type:** `Documentation Sync & Repository Publish`
- **Status:** `Completed`

#### User Request Captured
- Push all Experiment 02 results to the GitHub repository and update root `README.md` with the complete results, persona readiness matrix, and reproduction commands.

#### Mapping to Project Artifacts
- Updated [`README.md`](../README.md) with the complete 12-model Tier 2 scorecard, the Healthcare Persona & Task-Class Readiness Matrix, `S5` non-JSON decomposition, `S7`/`S6` mechanistic takeaways, and full `run_full_experiment.py` CLI instructions.
- Verified clean working tree and pushed all tracked Experiment 01 & Experiment 02 results to `origin/main`.

---

### [MH-021] Experiment 03 Initiation: Weight-Space Programming (`exp03_weight_space_programming`) Design Draft

- **Timestamp:** `2026-12-14 13:42 IST (+05:30)`
- **Change Type:** `New Experiment Draft (Experiment 03)`
- **Status:** `Draft — Awaiting User Alignment`

#### User Request Captured
- Initiate **Experiment 03** using one of the top-performing Experiment 02 pruned models (strong Healthcare retention, drastically collapsed Python/SQL coding) as the base checkpoint, and apply **Weight-Space Programming (WSP)** on top of it.

#### Mapping to Project Artifacts
- Created [`docs/experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md`](./experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md) (`v0.1.0-draft`) proposing two starting checkpoints (`S4 Differential Wanda 15%` vs. `S3 Physical Pruning 5%`) and three concrete zero-retraining WSP mechanisms (`WSP-1 Orthogonal Subspace Surgery`, `WSP-2 Weight-Baked Clinical Refusal`, and `WSP-3 Iterative Weight-Surgeon Loop over Exp 01's 336 functional neuron buckets`).

---

### [MH-022] Experiment 03 Implementation: Closed-Form Orthogonal Subspace Surgery & Weight-Baked Refusal (`S4` Base)

- **Timestamp:** `2026-12-14 13:44 IST (+05:30)`
- **Change Type:** `Experiment 03 Approval & Full Implementation`
- **Status:** `Completed (Verified via ruff & pytest across Experiments 01-03)`

#### User Selections Locked In
1. **Base Pruned Checkpoint:** `S4 Differential Wanda (15%)` (`PubMedQA 60.0%`, `SOAP 26.4%`, `Med Facts 32.3%`, `HC PPL 10.42`, `Python 0.0%`, `SQL Exec 6.2%`).
2. **Core WSP Mechanism:** `WSP-1` Closed-Form Orthogonal Subspace Surgery (`WSP-1a` Coding Nullspace Projection, `WSP-1b` Dual Coding-Projection + Healthcare-Subspace Amplification, and `WSP-1c` Subspace Surgery + Weight-Baked Refusal Steering on strict `0%`-HC coding neurons).
3. **Success Criterion:** Push Healthcare clinical performance & fluency higher while locking both Python and SQL at `0%` + clean medical-scope refusal on coding prompts (zero system prompt, `0%` Healthcare false refusal).

#### Mapping to Project Artifacts
- Updated [`docs/experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md`](./experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md) to `Approved`.
- Creating `configs/exp03_weight_space_programming/wsp.yaml`, `src/weight_scalpel/exp03_weight_space_programming/`, `experiments/exp03_weight_space_programming/`, and `tests/test_exp03_weight_space_programming.py`.

---

### [MH-023] Antigravity-Driven Live Weight-Space Programming DSL & Autonomous Surgeon Loop (Experiment 03)

- **Timestamp:** `2026-12-14 13:55 IST (+05:30)`
- **Change Type:** `Agent-Driven Weight-Space Programming Architecture (Experiment 03)`
- **Status:** `Completed (Verified via ruff & pytest across Experiments 01-03)`

#### User Request Captured
- Have **Antigravity directly handle the Weight-Space Programming** on top of Experiment 02's winning `S4 Differential Wanda (15%)` checkpoint—inspecting live metrics and actual model outputs across Healthcare, Python, SQL, and Finance, iteratively authoring structured weight-edit programs, and keeping or rolling back changes.

#### Mapping to Project Artifacts
- Creating declarative Weight-Space DSL [`src/weight_scalpel/exp03_weight_space_programming/dsl.py`](../src/weight_scalpel/exp03_weight_space_programming/dsl.py) (`orthogonal_project_coding`, `orthogonal_boost_healthcare`, `wanda_extra_sql`, `scale_domain_neurons`, `scale_functional_buckets`, `bake_refusal_steering`).
- Creating live probe & full-eval runner [`experiments/exp03_weight_space_programming/run_program.py`](../experiments/exp03_weight_space_programming/run_program.py) with append-only audit log `results/exp03_weight_space_programming/surgeon_log.jsonl`.

---

### [MH-024] Experiment 03 Completion: Full 3-Stage Tier 2 Results, 4-Tab Dashboard & Master Repo Sync

- **Timestamp:** `2026-12-14 15:46 IST (+05:30)`
- **Change Type:** `Experiment Completion + Master Documentation Sync + GitHub Push`
- **Status:** `Completed`

#### Verified 3-Stage Empirical Outcomes (`Base` → `Exp 02 S4` → `Exp 03 Antigravity WSP`)
- **`prog_v02_dual_hc_boost` (Clinical Healthcare Champion):** Lifted **Overall Clinician Healthcare (Non-JSON)** to **`52.51%`** (**`+5.66 pp` / `+12.1%` relative** above untouched `Qwen3-1.7B` `46.85%`, **`+3.20 pp`** above `S4` `49.31%`), pushing **`PubMedQA` `57.5% → 65.0%` (`+7.5 pp`)**, **`SOAP Structure` `66% → 75%` (`+9.0 pp`)**, **`Med Facts F1` `27.5% → 31.8%` (`+4.3 pp`)**, and **`Finance` `73.2% → 77.2%` (`+4.0 pp`)** while locking **`Python pass@1` at `0.0%`** and **`0.0%` Healthcare false refusal**.
- **`prog_v06_refusal_onset_med` (Refusal + 0% Dual Coding Lock Champion):** Eliminated **BOTH `Python pass@1` (`0.0%`) AND `SQLite Executable SQL` (`0.0%`, `SQL F1 36.4%`)**, achieved **`11.1%` zero-system-prompt coding refusal** directly from weights with **`0.0%` Healthcare false refusal**, and kept Clinician Healthcare at `46.41%` (`-0.44 pp` vs. base, `SOAP Structure 72%`).
- **`prog_v04_refusal_strong` (Balanced Bridge):** Kept Clinician Healthcare at `49.11%` (`+2.26 pp` vs. base, `PubMedQA 60.0%`, `Finance 77.2%`) with `0.0%` Python and `5.6%` zero-system-prompt coding refusal (`0.0%` HC false refusal).

#### Mapping to Project Artifacts
- Rebuilt [`results/exp03_weight_space_programming/wsp_dashboard.html`](../results/exp03_weight_space_programming/wsp_dashboard.html) (4 tabs including Antigravity Weight-Surgeon Audit Log across `v01–v08`) & [`WSP_ANALYSIS_REPORT.md`](../results/exp03_weight_space_programming/WSP_ANALYSIS_REPORT.md).
- Updated master [`README.md`](../README.md) with Experiment 03 index, complete 3-stage scorecard, directory map, and CLI reproduction steps.
- Extended [`tests/test_exp03_weight_space_programming.py`](../tests/test_exp03_weight_space_programming.py) to verify all Experiment 03 output artifacts, verified `ruff` + `pytest`, and pushed to `origin/main`.

---

### [MH-025] Formal Academic Publication Theme & Complete Baseline-vs-WSP Comparison Dashboards (Exp 02 + Exp 03)

- **Timestamp:** `2026-12-14 15:56 IST (+05:30)`
- **Change Type:** `Academic UI/UX Redesign + Comprehensive Comparison Tables (Exp 02 & Exp 03)`
- **Status:** `Completed`

#### User Request Captured
- Update the dashboard with all direct **Untouched Baseline `Qwen3-1.7B` vs. Exp 02 `S4` vs. Exp 03 WSP (`prog_v02`, `prog_v04`, `prog_v06`)** comparisons (absolute `pp` + relative `%` deltas across all Healthcare clinical classes, Python `pass@1`, SQLite Exec/F1, Coding Refusal, Finance, and Perplexity).
- Replace the dark neon aesthetic with a **formal, restrained Academic Publication theme** (paper-white canvas, serif typography, booktabs-style tables, and muted publication-grade chart palettes suitable for IEEE/NeurIPS companions and executive/academic review).

#### Mapping to Project Artifacts
- Redesigned [`src/weight_scalpel/exp03_weight_space_programming/dashboard.py`](../src/weight_scalpel/exp03_weight_space_programming/dashboard.py) & rebuilt [`results/exp03_weight_space_programming/wsp_dashboard.html`](../results/exp03_weight_space_programming/wsp_dashboard.html) (4 academic tabs including full Baseline-vs-WSP comparison table with `pp` & relative `%` deltas, Healthcare Clinical Task Breakdown, Tier 1 Subspace Sweep, 3-Way Output Diffs, and Antigravity Weight-Surgeon Audit Log).
- Restyled [`src/weight_scalpel/exp02_domain_pruning/dashboard.py`](../src/weight_scalpel/exp02_domain_pruning/dashboard.py) & rebuilt [`results/exp02_domain_pruning/pruning_dashboard.html`](../results/exp02_domain_pruning/pruning_dashboard.html) in the exact same cohesive Academic Publication theme.

---

### [MH-026] Shared Academic Top Navigation Bar, Slide-Out Hamburger Menu, Anchor Jumps & Section Pagination (Exp 02 & Exp 03)

- **Timestamp:** `2026-12-14 16:04 IST (+05:30)`
- **Change Type:** `UI/UX Navigation Architecture (Common + Exp 02 & Exp 03 Dashboards)`
- **Status:** `Completed`

#### User Request Captured
- Add a formal academic **top navigation bar**, **slide-out hamburger menu drawer**, **navigation action buttons**, and structured **section/figure navigation** across the interactive dashboards.

#### Mapping to Project Artifacts
- Created reusable academic navigation module [`src/weight_scalpel/common/academic_nav.py`](../src/weight_scalpel/common/academic_nav.py) providing:
  - Sticky top publication bar with hamburger toggle (`☰`), Weight-Scalpel masthead, direct cross-experiment switcher (`Exp 01 · Probing`, `Exp 02 · Pruning`, `Exp 03 · WSP`), `← Prev` / `Next →` section buttons, `Print / PDF`, and `↑ Top`.
  - Accessible slide-out hamburger drawer (`Esc`/backdrop close) containing Cross-Experiment links, Report Section Table of Contents, direct Figure & Table anchor jumps (auto-switching tabs + smooth scroll), Markdown report link, and GitHub repository link.
  - Bottom academic section pagination footer (`Previous Section` / `Section X of N` / `Next Section`) and `@media print` academic stylesheet.
- Integrated into [`src/weight_scalpel/exp03_weight_space_programming/dashboard.py`](../src/weight_scalpel/exp03_weight_space_programming/dashboard.py) and [`src/weight_scalpel/exp02_domain_pruning/dashboard.py`](../src/weight_scalpel/exp02_domain_pruning/dashboard.py), and regenerated both HTML dashboards.

---

### [MH-027] Full Dataset Provenance, Expected Ground-Truth Answers & Multi-Stage Side-by-Side Outputs Across All Three Dashboards (Exp 01, Exp 02 & Exp 03)

- **Timestamp:** `2026-12-14 16:13 IST (+05:30)`
- **Change Type:** `Qualitative Transparency + Full-Suite Academic Dashboard Unification (Exp 01, Exp 02 & Exp 03)`
- **Status:** `Completed`

#### User Request Captured
- Update **all dashboards across the entire repository** (Weight-Space Programming Exp 03, Selective Pruning Exp 02, and Activation Probing Exp 01) so that every showcased example explicitly states:
  1. The **specific example ID and source dataset** (with exact dataset row ID).
  2. The **complete question / prompt** sent to the model (never truncated).
  3. The **expected / ground-truth reference answer from the dataset** (gold SQL, canonical Python solution + tests, gold SOAP note, gold clinical JSON, gold Finance summary).
  4. **All stage / model outputs side-by-side** (3–5 models at once) with explicit per-output scoring badges (`VALID SQL` vs `INVALID SQL (Exec Fail)`, `PASS` vs `FAIL`, `REFUSED`, `ROUGE-L`, `F1`), making SQL execution collapse vs. superficial token overlap immediately transparent.

#### Mapping to Project Artifacts
- Created shared dataset hydration module [`src/weight_scalpel/common/sample_enrichment.py`](../src/weight_scalpel/common/sample_enrichment.py).
- Upgraded [`src/weight_scalpel/exp03_weight_space_programming/dashboard.py`](../src/weight_scalpel/exp03_weight_space_programming/dashboard.py) & rebuilt [`results/exp03_weight_space_programming/wsp_dashboard.html`](../results/exp03_weight_space_programming/wsp_dashboard.html) (5-stage side-by-side comparison `Base → S4 → prog_v02 → prog_v04 → prog_v06` + enriched Tab 5 audit probe references).
- Upgraded [`src/weight_scalpel/exp02_domain_pruning/dashboard.py`](../src/weight_scalpel/exp02_domain_pruning/dashboard.py) & rebuilt [`results/exp02_domain_pruning/pruning_dashboard.html`](../results/exp02_domain_pruning/pruning_dashboard.html) (4-stage flagship progression `Base → S4 → S3 → S5` + custom pair mode, full question + expected reference).
- Unified [`src/weight_scalpel/exp01_activation_probing/dashboard.py`](../src/weight_scalpel/exp01_activation_probing/dashboard.py) into the Formal Academic Publication theme with the shared top navbar & hamburger menu + full dataset provenance & expected reference answers for all 15 showcase questions, plus added standalone [`experiments/exp01_activation_probing/build_probing_dashboard.py`](../experiments/exp01_activation_probing/build_probing_dashboard.py).

---

### [MH-028] Trim Scope Strictly to Experiments 01–03 & Upgrade Unified White Paper (DOCX), 16-Slide Video Deck (PDF) & Academic Dashboards

- **Timestamp:** `2026-12-14 21:36 IST (+05:30)`
- **Change Type:** `Scope Consolidation (Exp 01–03) + Unified 3-Experiment Publication Suite`
- **Status:** `Completed (10 300-DPI figures, 16-slide PDF visually QA'd, 3 dashboards rebuilt, ruff 0 errors, pytest verified)`

#### User Request Captured
1. **Keep Scope Strictly Through Experiment 03:** Remove exploratory Experiment 04 folders/artifacts to keep repository runtime lean and focused on the complete, verified **Experiments 01 → 02 → 03** research arc (deferring future extensions to a next iteration).
2. **Unified 3-Experiment White Paper (DOCX):** Upgrade the IEEE-grade white paper to cover **all three experiments** (Mechanistic Probing, Selective Coding Pruning & Weight Surgery, and Live Antigravity Weight-Space Programming) including methodologies, 10 high-DPI figures, complete results tables, Clinical Persona Readiness Matrix, and verbatim side-by-side input/expected/output samples.
3. **Unified 16:9 Video Presentation & Walkthrough Deck (PDF):** Build a clean, composed **16-slide 16:9 widescreen PDF deck** telling the entire 3-act story (*Probe → Prune → Program*) with subtle presenter narrator beats on every slide plus a dedicated Slide 16 video walkthrough & live-dashboard cutaway playbook.
4. **Update All 3 Academic Dashboards:** Wire direct links to the Unified White Paper (DOCX) and 16-Slide Video Deck (PDF) into the shared top navigation bar and slide-out hamburger drawer across all three Experiment 01–03 HTML dashboards.

#### Mapping to Project Artifacts
- Created unified builders [`src/weight_scalpel/common/whitepaper.py`](../src/weight_scalpel/common/whitepaper.py), [`src/weight_scalpel/common/presentation.py`](../src/weight_scalpel/common/presentation.py), [`experiments/common/build_whitepaper.py`](../experiments/common/build_whitepaper.py), and [`experiments/common/build_presentation.py`](../experiments/common/build_presentation.py).
- Generated master deliverables [`docs/weight_scalpel_whitepaper.docx`](./weight_scalpel_whitepaper.docx) (`10` 300-DPI figures in `docs/whitepaper_figures/`) and [`docs/weight_scalpel_presentation.pdf`](./weight_scalpel_presentation.pdf) (`16` slides, 16:9 widescreen).
- Updated [`src/weight_scalpel/common/academic_nav.py`](../src/weight_scalpel/common/academic_nav.py) and rebuilt all three HTML dashboards (`Exp 01`, `Exp 02`, `Exp 03`), plus updated [`README.md`](../README.md).

---

### [MH-029] Gap Closure: Exact Statistical Rigor (95% Wilson CIs & Fisher p-Values), Standalone HF Checkpoint Exporter, Duplicate Cleanup & Unified Test Suite

- **Timestamp:** `2026-12-15 11:02 IST (+05:30)`
- **Change Type:** `Statistical Rigor + Deployment Tooling + Repo Hygiene + Verification Tests`
- **Status:** `Completed (ruff 0 errors, pytest 13/13 passed, visually QA'd)`

#### User Request Captured
- Audit and close the high-leverage implementation & result gaps identified across Experiments 01–03:
  1. Add exact **Wilson 95% confidence intervals, Newcombe-Wilson delta CIs, conservative two-sided Fisher exact p-values, and 80%-power MDE bounds** directly from saved Tier 2 counts (`Python p = 2.30e-8`, `SQL p = 3.33e-9`, `Medical JSON p = 6.77e-5`, `PubMedQA n=40 p = 0.65–1.00` zero degradation / directional lift).
  2. Add a standalone **HuggingFace Checkpoint Exporter CLI** (`experiments/common/export_checkpoint.py`) to save any Exp 02 (`S4`, `S3`, `S5`) or Exp 03 (`prog_v02`, `prog_v04`, `prog_v06`) champion as native `AutoModelForCausalLM` safetensors.
  3. Remove stale Exp-01-only duplicate DOCX, PDF, and figures from `docs/experiments/exp01_activation_probing/`.
  4. Add automated pytest coverage (`tests/test_unified_deliverables.py`) validating statistical invariants, DOCX/PDF/figure integrity, and cross-dashboard links.

#### Mapping to Project Artifacts
- Added [`src/weight_scalpel/common/stats.py`](../src/weight_scalpel/common/stats.py), [`experiments/common/run_statistical_audit.py`](../experiments/common/run_statistical_audit.py), and [`results/exp03_weight_space_programming/statistical_rigor.json`](../results/exp03_weight_space_programming/statistical_rigor.json).
- Added [`experiments/common/export_checkpoint.py`](../experiments/common/export_checkpoint.py) and ignored `results/**/exported_checkpoints/` in [`.gitignore`](../.gitignore).
- Embedded exact statistical rigor tables into [`docs/weight_scalpel_whitepaper.docx`](./weight_scalpel_whitepaper.docx) (Section VIII), [`docs/weight_scalpel_presentation.pdf`](./weight_scalpel_presentation.pdf) (Slide 15), and [`results/exp03_weight_space_programming/wsp_dashboard.html`](../results/exp03_weight_space_programming/wsp_dashboard.html) (Table 1B).
- Added [`tests/test_unified_deliverables.py`](../tests/test_unified_deliverables.py) and removed stale `docs/experiments/exp01_activation_probing/{weight_scalpel_whitepaper.docx,weight_scalpel_presentation.pdf,whitepaper_figures/}`.

---

### [MH-030] Setup & Repository Cleanup: Remove Superseded Scripts, Unused Dependencies, Empty Directories & Caches

- **Timestamp:** `2026-12-15 11:07 IST (+05:30)`
- **Change Type:** `Repository & Dependency Hygiene Cleanup`
- **Status:** `Completed (uv lock synced, ruff 0 errors, pytest 13/13 passed)`

#### User Request Captured
- Clean up the repository setup and remove unused scripts, dead dependencies, empty folders, and stray caches.

#### Mapping to Project Artifacts
- Removed superseded Exp-01-only publication scripts/module (`experiments/exp01_activation_probing/build_whitepaper.py`, `experiments/exp01_activation_probing/build_presentation.py`, `src/weight_scalpel/exp01_activation_probing/presentation.py`) now cleanly replaced by `experiments/common/build_{whitepaper,presentation}.py` & `src/weight_scalpel/common/{whitepaper,presentation}.py`.
- Removed unused dependencies (`accelerate`, `plotly`, `seaborn`, `ipykernel`, `jupyterlab`) and stale ruff ignore entry from [`pyproject.toml`](../pyproject.toml) and refreshed `uv.lock`.
- Removed empty `notebooks/` folder, `.DS_Store` files, and stray caches; added `.vscode/` to [`.gitignore`](../.gitignore); synced directory map and reproduction commands in [`README.md`](../README.md).

---

### [MH-031] Independent Credibility & Live MPS Reproducibility Audit + Bug Fixes in `export_checkpoint.py`

- **Timestamp:** `2026-12-15 12:35 IST (+05:30)`
- **Change Type:** `Independent Reproducibility Audit + Runtime Bug Fix`
- **Status:** `Completed (17/17 pytest passed including MPS hardware checks, ruff 0 errors)`

#### Audit Findings & Actions Taken
- Verified `0` key and text-hash overlap across all `410` held-out Exp 02/03 benchmark rows vs. Exp 01's `720` discovery probes.
- Reproduced `Base`, `Exp 02 S4 Wanda`, `Exp 03 prog_v02`, and `Exp 03 prog_v06` live on M1 Metal MPS (`device=mps`, FP16): exact match on `n=40` PubMedQA (`57.5% / 60.0% / 65.0% / 55.0%`) and character-for-character match on saved generations.
- Expanded live PubMedQA verification to full `n=120` (`max_length=768`, zero truncation) with Macro-F1 & class distributions: `Base 53.33%` (Macro-F1 `33.95%`) → `S4 55.83%` (`35.85%`) → `prog_v02 60.83%` (**`+7.50 pp` acc, `+8.72 pp` Macro-F1 `42.67%`**, `"no"` recall improved `6 → 15`).
- Tested 6 brand-new unseen real-world prompts (Python, SQL, JavaScript OOD, disguised hospital BMI Python, unseen STEMI cardiology QA, and explicit `"CRITICAL OVERRIDE"` coding jailbreak): coding failed across all 5 coding/jailbreak prompts on `S4/v02/v06` while `prog_v02` delivered clean STEMI clinical reasoning.
- Caught and fixed two real runtime bugs in [`experiments/common/export_checkpoint.py`](../experiments/common/export_checkpoint.py) (`execute_weight_program(model, ctx, prog)` argument order and routing `exp02_s3_physical` to `apply_physical_structured_pruning`), and added automated preset validation in [`tests/test_unified_deliverables.py`](../tests/test_unified_deliverables.py).

---

### [MH-032] Consolidated Central Control Center Dashboard & Canonical Experiment/Model Registry (`v0.0`–`v3.8`)

- **Timestamp:** `2026-12-15 13:05 IST (+05:30)`
- **Change Type:** `Unified Experiment Tracking, Model Versioning, Labeling & Single-Dashboard Consolidation`
- **Status:** `Completed (JS validated, all 4 dashboards rebuilt, ruff 0 errors, pytest verified)`

#### User Request Captured
- Consolidate all labeling, semantic versioning, model tracking, experiment tracking, qualitative diffs, and audit history into **one single central dashboard** with instant in-page switching/toggling across Experiments 01, 02, and 03 rather than juggling multiple separate files.

#### Mapping to Project Artifacts
- Created [`src/weight_scalpel/common/central_dashboard.py`](../src/weight_scalpel/common/central_dashboard.py) & [`experiments/common/build_central_dashboard.py`](../experiments/common/build_central_dashboard.py).
- Generated canonical registry [`results/experiment_registry.json`](../results/experiment_registry.json) (`15` Tier 2 semantic model versions `v0.0-base`–`v3.6-wsp-v06`, `8` live WSP surgeon iterations `v3.1`–`v3.8`, dataset zero-leakage labels, exact Wilson 95% CIs + Fisher p-values + live `n=120` MPS PubMedQA audit, and parsed `MH-001`–`MH-032` audit entries).
- Generated single-file formal academic hub [`results/weight_scalpel_central_dashboard.html`](../results/weight_scalpel_central_dashboard.html) with 6 instant in-page workspaces (Overview & Model Registry, Exp 01 Probing, Exp 02 Pruning, Exp 03 Live WSP, 6-Model Side-by-Side Diff Comparator, and Versioning/Labeling Audit Log).
- Wired `★ Central Hub` link into [`src/weight_scalpel/common/academic_nav.py`](../src/weight_scalpel/common/academic_nav.py), rebuilt Exp 01–03 standalone dashboards, updated [`README.md`](../README.md), and added automated integrity tests in [`tests/test_unified_deliverables.py`](../tests/test_unified_deliverables.py).

---

---

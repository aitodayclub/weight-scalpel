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
| **MH-004** | `2026-12-13 14:52 IST` | Repo Naming + Phase 1 Execution & Interactive Visuals | Adopted **`weight-scalpel`** (`github.com/aitodayclub/weight-scalpel`) as repository name and connected GitHub remote; initiated Phase 1A quantitative baseline evaluation + Phase 1B mechanistic activation probing across all 720 `3×4` probes plus a 6-domain cross-domain Summarization contrast suite (Healthcare, Python, SQL, Finance, Retail Ops, Shakespeare); added relative scoring, Same-Task/Diff-Domain & Same-Domain/Diff-Task overlap % analysis, matrix-multiplication neuron contribution tracing, and an interactive HTML visualization dashboard. | `README.md`, `src/slm_unlearn/probing/*`, `src/slm_unlearn/eval/*`, `scripts/run_probing.py`, `scripts/run_baseline.py`, `results/activations/weight_scalpel_dashboard.html`, `docs/*` | In Progress |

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
- **Status:** `In Progress`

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

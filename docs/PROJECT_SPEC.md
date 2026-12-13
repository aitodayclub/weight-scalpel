---
title: "weight-scalpel — Mechanistic Activation Investigation (Stage 1)"
document_type: "Project Specification"
version: "0.5.0"
status: "Active — Stage 1 Investigation + 172k Soft Neuron Atlas (Qwen3-1.7B)"
created: "2026-12-13"
last_updated: "2026-12-13"
change_log: "./MAPPING_HISTORY.md"
case_study: "./CASE_STUDY_DESIGN.md"
downstream_stage: "../../28_SLM_Unlearn/docs/UNLEARNING_SPEC.md"
audience: ["human-researchers", "ai-agents"]
---

# Project Specification: `weight-scalpel` (Stage 1 — Activation Investigation)

> **Maintenance Rule (For Humans & Agents):** This document is the living source of truth for Stage 1 (**Mechanistic Activation Investigation**). **Every new feature, scope adjustment, or design decision discussed MUST automatically be logged as a timestamped entry in [MAPPING_HISTORY.md](./MAPPING_HISTORY.md)** without waiting to be asked.

> **Sequential Stack Architecture (`MH-005`):**
> - **Stage 1 (`27_SLM` — `weight-scalpel`, this repository):** Pure **Mechanistic Activation Investigation** — mapping which neurons, attention heads, and SwiGLU weight slices fire across domains and tasks, quantifying relative overlap %, and building an interactive HTML visual guide.
> - **Stage 2 (`../28_SLM_Unlearn` — separate downstream workspace):** **Selective Capability Unlearning** (Retain Healthcare, Forget Python/SQL via Retraining & Weight-Space Programming) built sequentially on top of Stage 1's exported attribution maps (`results/activations/neuron_masks.npz`).

---

## 1. Executive Summary

`weight-scalpel` investigates **how open-weight Small Language Models (SLMs) internally separate Domain knowledge from Task/Skill computation**.

Using [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) running locally on Apple M1 (`bfloat16` MPS, `enable_thinking=False`), we instrument all **28 transformer layers** (**172,032 SwiGLU MLP neurons**, **448 attention heads**, and **2,048-dim residual states**) to answer two foundational empirical questions:

1. **Same Task, Different Domain:** When a model performs the *exact same skill* (e.g., **Summarization**) across maximally different domains—**Healthcare, Python, SQL, Finance, Retail Operations, and Shakespeare Poetry**—what percentage of firing neurons overlap?
2. **Same Domain, Different Task:** When a model performs *different tasks* (**Summarization**, **Information Extraction**, **QA & Inference**, **Domain Generation**) inside the *same domain* (e.g., **Healthcare**), what percentage of firing neurons overlap?

The output of Stage 1 is a **complete statistical attribution package** (`results/activations/probing_report.json`, `neuron_masks.npz`, `CASE_STUDY_REPORT.md`) and a **self-contained interactive HTML Visual Guide** (`results/activations/weight_scalpel_dashboard.html`) illustrating real `Question → Answer → Layer-by-Layer Neuron Firing & SwiGLU Matrix Multiplication` traces.

---

## 2. Core Research Questions & Hypotheses

| ID | Hypothesis | Description |
| :--- | :--- | :--- |
| **H1** | **Domain Specialization** | Distinct subsets of MLP neurons and attention heads fire preferentially for specific semantic domains (**Healthcare** vs. **Python** vs. **SQL** vs. **Finance** / **Retail** / **Shakespeare**). |
| **H2** | **Cross-Domain Skill Sharing** | Core tasks—**Summarization**, **Information Extraction**, **QA/Inference**, **Generation**—activate shared task/skill circuits across domains, measurable via elevated Same-Task/Diff-Domain overlap % relative to Diff-Domain/Diff-Task control. |
| **H3** | **Clean Disentanglement** | Exact 2-Way ANOVA ($\eta^2_{\text{domain}}$ vs. $\eta^2_{\text{task}}$ vs. $\eta^2_{\text{interaction}}$) across a balanced **Domain × Task** factorial suite partitions all `172,032` MLP neurons into separable **Domain-Exclusive** vs. **Shared Task/Skill** vs. **General/Entangled** buckets. |

### 2.1 Set-Theoretic Partitioning Model
Let $A(d, t)$ denote the active selective neurons for domain $d$ and task $t$:
- **Shared Task/Skill Circuits:** $N_{\text{skill}}(t) = \bigcap_{d} A(d, t)$ (high $\eta^2_{\text{task}}$, low $\eta^2_{\text{domain}}$)
- **Healthcare-Exclusive Circuits:** $N_{\text{healthcare}}$ (high Healthcare selectivity, dominant $\eta^2_{\text{domain}}$)
- **Python-Exclusive Circuits:** $N_{\text{python}}$ (high Python selectivity, dominant $\eta^2_{\text{domain}}$, low Healthcare & Task variance)
- **SQL-Exclusive Circuits:** $N_{\text{sql}}$ (high SQL selectivity, dominant $\eta^2_{\text{domain}}$)

---

## 3. Experimental Design

### 3.1 Controlled Probing Suites (`configs/probes.yaml`)
1. **Primary 3 × 4 Factorial Probe Suite (`720` examples, `60`/cell):**
   - **3 Domains:** `healthcare`, `python`, `sql`
   - **4 Tasks (identical prompt templates across domains):** `T1_summarization`, `T2_extraction`, `T3_qa_inference`, `T4_generation`
2. **6-Domain Cross-Domain Summarization Contrast Suite (`60` examples, `10`/domain):**
   - **Same Task (`T1_summarization`)** across **Healthcare, Python, SQL, Finance, Retail Operations, and Shakespeare Poetry** — directly testing how much of the Summarization circuit persists when the topic shifts dramatically.

### 3.2 Internal Signals & Matrix-Multiplication Tracing (`configs/probing.yaml`)
- **SwiGLU MLP Neurons (`28 × 6,144 = 172,032`):** Input to `mlp.down_proj` = $\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)$, paired with exact column weight norms $\|W_{\text{down}}[:, i]\|_2$ to compute each neuron's residual contribution $|a_i| \cdot \|W_{\text{down}}[:, i]\|_2$.
- **Attention Heads (`28 × 16 = 448`):** Per-head $L_2$ norms at the input to `self_attn.o_proj`.
- **Residual Stream (`28 × 2,048`):** Final-token hidden state per layer for 5-fold CV linear probing (`Domain` 3-way vs. `Task` 4-way accuracy across Layers `0 → 27`).
- **Dual Token Windows:** `content_mean` (domain recognition across prompt body) vs. `decision_last3` (task planning at the final 3 boundary tokens before generation).
- **Dual Firing Metrics:** Both **Raw Top-k Overlap %** (includes ubiquitous housekeeping neurons) and **Relative Z-Scored Top-k Overlap %** (isolates neurons firing *above* their global corpus baseline).

---

## 4. Deliverables (Stage 1 Outputs)

1. **`results/activations/weight_scalpel_dashboard.html`** — Interactive HTML visual guide with:
   - **Live Neural Firing & Matrix Multiplication X-Ray:** Pick any of 18 real showcase questions (across all 12 `Domain × Task` cells + Finance, Retail Ops, Shakespeare), inspect its actual `Qwen3-1.7B` answer, click any of the 28 layers to inspect the SwiGLU matrix flow (`x → W_gate ⊙ W_up → SiLU·Up → W_down → ΔResidual`) and top contributing neurons.
   - **Side-by-Side Question Comparator:** Compare any two questions to view live Top-k selective neuron overlap %, Shared vs. Unique counts, and a 28-layer overlap curve.
   - **Domain vs. Task Overlap Matrices:** Interactive `12 × 12` heatmap (switchable across `Relative vs. Raw`, `Top 1%/5%/10%`, `Content vs. Decision-Last3`) + **`6 × 6` Cross-Domain Summarization Heatmap**.
   - **Layer Depth Profile & 2-Way ANOVA Quadrant Map:** Layer `0 → 27` Domain vs. Task dominance curves, `28 × 16` Attention Head selectivity heatmap, and per-layer breakdown of `Python-Exclusive`, `Healthcare-Exclusive`, `SQL-Exclusive`, and `Shared-Skill` neurons.
   - **Soft Neuron & Bucket Atlas (Tab 5 — `MH-007`):** Layer-by-layer (`0 → 27`) within-layer soft functional buckets (`12`/layer = `336` buckets) benchmarked against naive adjacent-index buckets, plus a searchable per-neuron soft Domain & Task probability inspector.
2. **`results/activations/neuron_soft_atlas.parquet`** — Lossless 172,032-row table with exact conditional firing rates $P(\text{fires}\mid d)$, $P(\text{fires}\mid t)$, Bayesian soft posteriors $P(d\mid \text{fires})$, $P(t\mid \text{fires})$ (both `content_mean` & `decision_last3`), 6-domain Summarization posteriors, normalized-entropy purity scores, and within-layer soft bucket memberships.
3. **`results/activations/probing_report.json`** — Complete structured quantitative metrics.
4. **`results/activations/neuron_masks.npz`** — Full-model 172,032-neuron ANOVA scores, selectivity scores, and surgical class IDs ready for Stage 2 (`../28_SLM_Unlearn`).
5. **`results/activations/CASE_STUDY_REPORT.md`** — Formal written summary of all Stage 1 empirical findings.
6. **`scripts/inspect_neuron.py`** — Fast CLI for querying any specific `(layer, neuron)`, top Domain/Task soft specialists, or layer bucket summaries.

---

## 5. Agent Operating Instructions

Any AI agent working in this repository MUST follow these conventions:
1. **Read First:** Load `docs/PROJECT_SPEC.md`, `docs/CASE_STUDY_DESIGN.md`, and `docs/MAPPING_HISTORY.md` before proposing changes.
2. **Automatic Mapping History Updates (Mandatory Default):** Whenever the user requests a new feature, discusses a change, or modifies scope—**even without explicitly asking**—append a sequential timestamped entry (`MH-XXX`) to `docs/MAPPING_HISTORY.md` and synchronize `docs/PROJECT_SPEC.md`.
3. **Keep Stage 1 Pure:** Keep all unlearning, retraining, and Retain/Forget benchmark code inside Stage 2 (`../28_SLM_Unlearn`). `weight-scalpel` remains focused on mechanistic activation investigation, attribution, and visualization.

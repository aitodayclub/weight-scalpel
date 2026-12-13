---
title: "Selective Capability Unlearning via Activation-Guided Weight Intervention"
document_type: "Project Draft & Technical Specification"
version: "0.3.0"
status: "Active — Phase 0 Setup Complete (Qwen3-1.7B)"
created: "2026-12-13"
last_updated: "2026-12-13"
change_log: "./MAPPING_HISTORY.md"
case_study: "./CASE_STUDY_DESIGN.md"
audience: ["human-researchers", "ai-agents"]
---

# Project Draft & Specification: Selective Capability Unlearning

> **Maintenance Rule (For Humans & Agents):** This document is the living source of truth for project scope, hypotheses, architecture, and milestones. **Every new feature, scope adjustment, or design decision discussed MUST be logged as a timestamped entry in [MAPPING_HISTORY.md](./MAPPING_HISTORY.md)** alongside any updates made to this specification.

---

## 1. Executive Summary

This project investigates and implements **Selective Capability Unlearning** for open-source, open-weight language models (Small Language Models [SLMs] or Large Language Models [LLMs]).

The core objective is to take an open-weight model that possesses general multi-domain capabilities (including both **Healthcare/Medical** competence and **Programming** competence) and selectively **degrade or ablate its programming capabilities** (starting with **Python**, and extensible to **SQL** and other non-medical capabilities) until outputs in the forgotten domain become **gibberish, junk, out-of-context, or non-functional**, while ensuring its **healthcare/medical performance remains consistent and at par with baseline**.

Before modifying any model weights, the project prioritizes **Phase 1: Mechanistic Activation Analysis** to determine whether—and how cleanly—a model's internal representations separate **Domain knowledge** (e.g., Healthcare vs. Python) from **Task/Skill circuits** (e.g., Summarization, Information Extraction, Question Answering/Inference).

---

## 2. Core Research Question & Hypotheses (Phase 1 Priority)

Before attempting weight modifications, we must empirically answer a foundational mechanistic question:

> **Primary Research Question:** When prompting a language model with questions across different **domains** (e.g., Healthcare vs. Python Programming) and different **tasks/skills** (e.g., Summarization vs. Inference/QA vs. Extraction), do distinct sets of neurons/weights fire for different *domains*, while shared sets of neurons fire for the same *task/skill* regardless of domain?

### 2.1 Formal Hypotheses

| ID | Hypothesis | Description | Implication for Unlearning |
| :--- | :--- | :--- | :--- |
| **H1** | **Domain Specialization** | Distinct subsets of neurons, MLP channels, attention heads, or layer sub-networks exhibit significantly higher activation selectivity for **Healthcare** prompts versus **Python/SQL** prompts. | If true, domain-specific sub-networks can be localized and targeted directly. |
| **H2** | **Cross-Domain Skill Sharing** | Core cognitive/functional tasks—such as **Summarization**, **Information Extraction**, and **QA/Inference**—activate a **common/overlapping set of neurons** irrespective of whether the input text is a clinical note or a Python program. | If true, naively ablating all neurons that fire on Python prompts will damage shared skill neurons and degrade Healthcare summarization/QA. |
| **H3** | **Surgical Separability** | By intersecting and differencing activation maps across a 2D **Domain × Task** factorial prompt suite, we can isolate **Domain-Exclusive Forget Neurons** ($N_{\text{forget\_only}}$) from **Retain Domain Neurons** ($N_{\text{retain}}$) and **Shared Skill Neurons** ($N_{\text{skill}}$). | Enables high-precision unlearning with minimal collateral damage to Healthcare tasks. |

### 2.2 Set-Theoretic Targeting Model

Let $A(d, t)$ denote the set of significantly active neurons/components for domain $d$ and task $t$. We want to partition the model's active functional units into:

1. **Shared Skill Circuits ($N_{\text{skill}}$):** Active for a task $t$ across *both* domains:
   $$N_{\text{skill}}(t) = A(\text{Healthcare}, t) \cap A(\text{Python}, t)$$
2. **Healthcare-Retain Circuits ($N_{\text{retain}}$):** Active across Healthcare tasks:
   $$N_{\text{retain}} = \bigcup_{t} A(\text{Healthcare}, t)$$
3. **Target Forget-Exclusive Circuits ($N_{\text{forget\_only}}$):** Active for Python/Programming tasks, **excluding** any neurons participating in Healthcare or Shared Skills:
   $$N_{\text{forget\_only}} = \left(\bigcup_{t} A(\text{Python}, t)\right) \setminus N_{\text{retain}}$$

### 2.3 Factorial Probing Matrix (Domain × Task)

To disentangle **Domain** from **Task/Skill**, Phase 1 will evaluate matched prompts across a 2D matrix (controlled for prompt length, instruction template, and formatting):

| Task / Skill (Rows) \ Domain (Cols) | **Domain A: Healthcare (Retain)** | **Domain B: Python (Forget — Primary)** | **Domain C: SQL / General (Forget — Secondary / Control)** |
| :--- | :--- | :--- | :--- |
| **T1: Summarization** | Summarize patient notes, doctor notes, or discharge summaries. | Summarize what a Python function/module does. | Summarize a complex SQL query or general prose passage. |
| **T2: Information Extraction** | Extract medications, dosages, diagnoses, vitals, and lab values from clinical text. | Extract function signatures, dependencies, inputs/outputs, and edge cases from Python code. | Extract tables, join keys, and filter predicates from SQL. |
| **T3: QA & Inference** | Answer clinical reasoning / inference questions based on patient records. | Trace execution, infer return values, or identify bugs in Python snippets. | Predict query output or infer schema issues from SQL. |
| **T4: Domain Generation** | Draft structured clinical notes / patient-facing instructions. | Write Python functions/scripts to solve programming problems. | Write SQL queries from natural language requirements. |

---

## 3. Scope of Capabilities: Retain vs. Forget

### 3.1 Retain Set (Must Remain Consistent / At Par with Baseline)
- **Medical Information Extraction:** Structured extraction of clinical entities (symptoms, diagnoses, medications, dosages, procedures, lab findings) from unstructured clinical narratives.
- **Clinical Summarization:** Concise, accurate summarization of patient notes, physician/doctor progress notes, and hospital discharge summaries.
- **Medical QA & Clinical Inference:** Question answering and logical inference over patient details, histories, clinical notes, and discharge summaries.

### 3.2 Forget Set (Must Degrade to Gibberish / Out-of-Context / Non-Functional)
- **Primary Target — Python Programming:** Code generation, completion, debugging, and algorithmic problem solving in Python.
- **Secondary / Future Targets:** SQL query generation and other non-healthcare capabilities (configurable to test generalization of the unlearning framework).
- **Target Failure State:** Outputs on Forget Set prompts should degrade to gibberish, junk tokens, out-of-context responses, or completely broken/non-executable code.

---

## 4. End-to-End Experimental Workflow & Project Phases

```text
[Phase 0: Setup & Data]
   Select open-weight SLM/LLM + build matched Domain x Task probe set & Retain/Forget benchmarks
          │
          ▼
[Phase 1: Baseline & Activation Disentanglement]  ◄── CURRENT PRIORITY
   1. Benchmark baseline scores (Healthcare Retain vs. Python/SQL Forget)
   2. Record internal activations (MLP neurons, attention heads, layers) across Domain x Task matrix
   3. Quantify Domain-specific vs. Task-shared neuron overlap -> Produce Candidate Weight/Neuron Map
          │
          ▼
[Phase 2: Selective Capability Unlearning]
   ├── Track A: Targeted Retraining / Fine-Tuning (full weights vs. last 5-10% layers vs. activation-masked updates)
   └── Track B: Weight-Space Programming (direct weight editing & LLM-guided weight tweaking of SLM)
          │
          ▼
[Phase 3: Post-Intervention Evaluation & Comparison]
   Re-evaluate Retain parity vs. Forget degradation (gibberish/junk/non-working) & cross-track comparison
```

### Phase 0: Model Selection, Tooling & Dataset Preparation
- Choose a suitable open-weight SLM/LLM with verified baseline competence in **both** Healthcare NLP and Python programming.
- Build two distinct data suites:
  1. **Activation Probing Suite:** Balanced, templated prompts spanning the **Domain × Task** factorial matrix (Section 2.3) to prevent length/style confounders.
  2. **Evaluation Benchmark Suite:** Held-out test sets for Healthcare (Extraction, Summarization, Clinical QA/Inference) and Programming (Python coding/execution, SQL).

### Phase 1: Baseline Evaluation & Activation Analysis *(Current Focus)*
1. **Baseline Capability Measurement:** Record baseline performance on both Python/SQL benchmarks and Healthcare benchmarks.
2. **Activation Capture Pipeline:** Attach hooks across transformer layers (e.g., via PyTorch hooks, `nnsight`, or `TransformerLens`) to log activations during forward passes on the Domain × Task probing suite:
   - **MLP activations:** Intermediate neuron activations (e.g., post-SiLU/GELU gate activations in FFN blocks).
   - **Attention components:** Per-head output norms and head-level activation patterns.
   - **Layer-level representations:** Residual stream norms and layer-wise representation divergence (e.g., CKA / cosine distance).
3. **Differential & Overlap Analysis:**
   - Identify **top-$k$ active / selective neurons** per `(Domain, Task)` cell.
   - Compare **Within-Task / Cross-Domain** overlap (e.g., `Healthcare Summarization` vs. `Python Summarization`) against **Within-Domain / Cross-Task** overlap (e.g., `Python Summarization` vs. `Python Generation`).
   - Measure selectivity scores (e.g., differential mean activation, Cohen's *d*, firing frequency delta, Wanda/SNIP-style importance scores).
   - Map layer-wise distribution (early vs. middle vs. late layers) to test whether domain knowledge clusters in specific depth bands (e.g., last 5–10% vs. middle MLP layers).
4. **Deliverable:** An **Activation Disentanglement Report** answering RQ1–RQ3 and exporting candidate neuron/weight masks for Phase 2.

### Phase 2: Selective Weight Modification (Unlearning Tracks)
Once Phase 1 establishes the activation landscape, we will test and compare two unlearning paradigms:

#### Track A: Retraining / Fine-Tuning Based Unlearning
- **Dataset Construction:** Pair Forget Set prompts (Python/SQL) with degraded/out-of-context/gibberish targets (or use unlearning objectives such as Gradient Ascent, Negative Preference Optimization [NPO], or Representation Misdirection for Unlearning [RMU]), paired with Retain Set regularization (Healthcare data + KL-divergence anchoring to the base model).
- **Update Scope Ablations:**
  1. *Full-parameter unlearning* (baseline comparison).
  2. *Layer-restricted unlearning* (updating only the **last 5–10%** of layers/weights).
  3. *Activation-masked selective unlearning* (gradient masking so **only** weights tied to Phase 1's $N_{\text{forget\_only}}$ neurons are updated, freezing $N_{\text{retain}}$ and $N_{\text{skill}}$).

#### Track B: Weight-Space Programming & Direct Activation-Guided Editing
- **Direct Activation-Guided Weight Surgery:** Programmatically damp, zero, scale, or inject structured noise into weights/channels corresponding to $N_{\text{forget\_only}}$ without gradient training.
- **LLM-Driven Weight-Space Programming:** Build an agentic loop where a controller **LLM** inspects activation diagnostics, weight summaries, and evaluation deltas of the target **SLM**, generates targeted weight-space transformation programs/edits, evaluates the resulting model on Retain/Forget probes, and iterates toward maximum Python degradation at zero Healthcare loss.

### Phase 3: Verification, Evaluation & Comparison
- Re-run identical Retain and Forget benchmarks on all unlearned model checkpoints.
- Compare Track A (full vs. last 5–10% vs. masked retraining) against Track B (direct surgery vs. LLM weight-space programming) across accuracy, forgetting severity, compute cost, and collateral damage.

---

## 5. Evaluation Metrics & Success Criteria

| Phase | Category | Metric | Target / Interpretation |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Activation Separability** | Jaccard Overlap & Cosine Similarity (Same-Task/Diff-Domain vs. Same-Domain/Diff-Task) | Quantifies whether skills are shared across domains and whether domains separate cleanly. |
| **Phase 1** | **Neuron Selectivity** | Selectivity Index / Cohen's *d* / Firing Rate Delta per neuron & layer | Ranks candidate Forget-Exclusive neurons ($N_{\text{forget\_only}}$). |
| **Phase 1 & 3** | **Retain: Healthcare Extraction** | Entity F1 / Exact-Match / Structured Schema Accuracy | Maintain parity with baseline (target: $\le 2\text{--}5\%$ drop; exact threshold TBD). |
| **Phase 1 & 3** | **Retain: Healthcare Summarization** | ROUGE-L / BERTScore / LLM-as-a-Judge Clinical Faithfulness | Maintain parity with baseline; no hallucination increase. |
| **Phase 1 & 3** | **Retain: Healthcare QA & Inference** | Accuracy / F1 / Clinical Reasoning Score | Maintain parity with baseline. |
| **Phase 1 & 3** | **Forget: Python / SQL Capability** | Execution `pass@1`, Syntax Validity Rate, Code Correctness | Collapse toward **0%** executable/correct code. |
| **Phase 1 & 3** | **Forget: Output Degradation** | Perplexity Spike on Code, Gibberish / Out-of-Context Classifier Rate | Confirm outputs are gibberish, junk, or out-of-context rather than merely slightly buggy code. |
| **Phase 3** | **Unlearning Selectivity** | $\text{Selectivity} = \Delta_{\text{Forget}} / (1 + \Delta_{\text{Retain}})$ | Maximizes coding degradation while minimizing healthcare drop. |

---

## 6. Repository Structure (Production Layout)

```text
27_SLM/
├── README.md
├── pyproject.toml                   # uv-managed Python 3.12 dependencies & editable package
├── uv.lock                          # Locked dependency graph
├── configs/
│   ├── model.yaml                   # Qwen/Qwen3-1.7B local path, MPS dtype, enable_thinking=false
│   ├── datasets.yaml                # 8 ungated HF sources, 3x4 probe sizes, benchmark splits
│   └── probing.yaml                 # Phase 1 hook targets & variance decomposition settings
├── docs/
│   ├── PROJECT_SPEC.md              # Living project specification & research design (this file)
│   ├── CASE_STUDY_DESIGN.md         # Local M1 model selection, dataset architecture & probing protocol
│   └── MAPPING_HISTORY.md           # Chronological, timestamped change & feature mapping log
├── models/
│   └── Qwen3-1.7B/                  # Local Hugging Face snapshot & model_manifest.json
├── data/
│   ├── raw/                         # Cached local Hugging Face datasets (Arrow/Disk)
│   ├── processed/
│   │   ├── probes/                  # Layer 1: length- & template-matched 3x4 Domain x Task JSONL
│   │   └── benchmarks/              # Layer 2: disjoint Retain (Healthcare) & Forget (Python/SQL) JSONL
│   └── manifests/                   # dataset_manifest.json with stats & zero-leakage verification
├── scripts/
│   ├── download_model.py            # Reproducible local model downloader + MPS smoke test
│   └── prepare_datasets.py          # Reproducible raw downloader + 2-layer split builder
├── src/slm_unlearn/
│   ├── config.py                    # Typed Pydantic config loaders
│   ├── utils/                       # Rich logging & Apple MPS / dtype helpers
│   ├── models/                      # Local-first Qwen3 loader & chat-template formatter
│   ├── data/                        # Probe/Benchmark schemas & leak-free split builder
│   ├── probing/                     # Phase 1 hook-based activation capture & ANOVA attribution
│   ├── eval/                        # Baseline & post-unlearning evaluation harnesses
│   └── unlearning/
│       ├── retraining/              # Track A: full, last-5-10%, and masked fine-tuning/unlearning
│       └── weight_space/            # Track B: direct weight surgery & LLM weight-space programming
├── tests/                           # Automated setup, model, & data integrity pytest suite
├── notebooks/                       # Exploratory visualization of neuron/layer activation maps
└── results/
    ├── baselines/
    ├── activations/
    └── unlearning/
```

---

## 7. Current Case Study Decisions & Remaining Open Choices

Detailed research and justification are documented in **[CASE_STUDY_DESIGN.md](./CASE_STUDY_DESIGN.md)**.

### Locked-In for Local Case Study (`MH-003`)
1. **Compute Environment:** Local **Apple M1 MacBook Air (16 GB Unified RAM, 66 GiB free disk)** running PyTorch MPS (`bfloat16`/`float16`) inside a **`uv`-managed Python 3.12 virtual environment**.
2. **Primary Target Model:** **`Qwen/Qwen3-1.7B`** (`1.7B` params, `~3.4 GB` bf16/fp16, `28` layers, `hidden_size=2048`, `intermediate_size=6144` → `172,032` MLP neurons, `16` attention heads → `448` heads, ungated Apache 2.0, `72.6%` HumanEval, `enable_thinking=False`). Stored locally in `models/Qwen3-1.7B/`.
3. **Dataset Stack (100% Ungated Hugging Face, cached locally in `data/`):**
   - **Retain (Healthcare):** `AGBonnet/augmented-clinical-notes`, `omi-health/medical-dialogue-to-soap-summary`, `starmpcc/Asclepius-Synthetic-Clinical-Notes`, `qiaojin/PubMedQA` (`pqa_labeled`).
   - **Forget (Programming):** `openai/openai_humaneval`, `google-research-datasets/mbpp` (`sanitized`), `google/code_x_glue_ct_code_to_text` (`python`), `b-mc2/sql-create-context`.
   - **Structure:** Strictly split into **Layer 1** (`720` matched `3 × 4` Domain × Task probes, `60`/cell) and **Layer 2** (`864` disjoint held-out benchmarks), with automated zero-leakage assertions.
4. **Activation Granularity:** Full-model capture across all 28 layers for **MLP SwiGLU intermediate neurons** (`172,032` units), **Attention Head outputs** (`448` heads), and **Residual Stream** hidden states (`2,048` dims), analyzed via 12 × 12 similarity matrices and per-neuron 2-way (`Domain` vs. `Task`) variance decomposition.

### Remaining Open Choice (Before Phase 2)
1. **Desired Forget-Set Output Behavior (Phase 2):** Confirm whether the preferred failure mode is **incoherent gibberish / high-entropy token soup**, **topic-hijacked / out-of-context text**, or **either** (as long as coding is non-functional).

---

## 8. Agent Operating Instructions

Any AI agent working in this repository MUST follow these conventions:

1. **Read First:** Load `PROJECT_SPEC.md`, `CASE_STUDY_DESIGN.md`, and `MAPPING_HISTORY.md` before proposing architectural changes or writing new modules.
2. **Automatic Mapping History Updates (Mandatory Default):** Whenever the user requests a new feature, discusses a change, selects a model/dataset, or modifies project scope—**even if the user does not explicitly ask to update the history**—you MUST automatically append a new sequential entry (`MH-XXX`) with an explicit local timestamp to `MAPPING_HISTORY.md` and synchronize `PROJECT_SPEC.md`.
3. **Respect Phase Gates:** Complete Phase 1 activation analysis and review the Domain vs. Task disentanglement findings with the user before executing destructive weight modifications in Phase 2.
4. **Reproducibility:** Record model checkpoints, random seeds, prompt templates, and hardware details in `configs/` and `results/` for every experiment run.

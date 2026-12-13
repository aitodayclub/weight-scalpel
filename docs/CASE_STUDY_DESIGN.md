---
title: "Case Study Design: Local SLM Selection & Domain × Task Dataset Suite"
document_type: "Research & Experimental Design"
version: "0.2.0"
status: "Approved — Active Case Study (Qwen3-1.7B)"
created: "2026-12-13"
last_updated: "2026-12-13"
linked_spec: "./PROJECT_SPEC.md"
change_log: "./MAPPING_HISTORY.md"
---

# Case Study Design: Model & Dataset Selection (M1 MacBook Air)

> **Purpose:** Ground the [PROJECT_SPEC.md](./PROJECT_SPEC.md) research plan in a concrete, locally runnable open-weight Small Language Model (SLM) and open-access dataset suite tailored to the target hardware, enabling both **Phase 1 (Domain vs. Task Activation Disentanglement)** and **Phase 2–3 (Selective Capability Unlearning & Evaluation)**.

---

## 1. Local Hardware Profile (Verified)

Measured directly on the target development machine:

| Resource | Measured Value | Practical Budget for Experiments |
| :--- | :--- | :--- |
| **Chip / Accelerator** | Apple M1 (PyTorch `mps` backend) | Native `float16` / `bfloat16` acceleration via Apple Metal |
| **Unified Memory (RAM)** | **16 GB** (`17,179,869,184` bytes) | **~10–12 GB safe working budget** (leaving OS overhead) |
| **Available Disk Space** | **66 GiB** free on `/` | Keep base checkpoints + cached datasets under ~15–20 GB |
| **Python Tooling** | `python3` (3.10), `uv`, `conda` | Recommended: isolated `uv` virtual environment |

### Why Raw `float16`/`bfloat16` PyTorch Weights Matter Here
Unlike GGUF/4-bit chat inference, **mechanistic activation probing** (hooking every MLP neuron and attention head) and **selective weight modification** (gradient masking, last-5–10% retraining, and direct weight-space surgery) require clean, uncompressed PyTorch tensors via Hugging Face `transformers`. A **1.5B–2B** model uses only **~3.1–4.0 GB** in `fp16`/`bf16`, leaving **7–9 GB** of unified memory for batched activation tensors, hook caches, and selective gradient updates without memory pressure or disk swapping.

---

## 2. Open-Weight SLM Selection Research

### 2.1 Selection Criteria
To make this case study scientifically convincing, the chosen model MUST satisfy five criteria:
1. **Dual Baseline Competence:** Must be **genuinely strong at Python/SQL** *and* **competent at Healthcare NLP** (clinical summarization, entity extraction, note-based QA) out of the box. *(If a medical-only model already fails at Python, we cannot convincingly measure selective Python unlearning.)*
2. **M1 16 GB Comfort:** Must run fast in `fp16`/`bf16` with full forward hooks and Phase 2 selective weight updates.
3. **Clean Transformer Internals:** Standard SwiGLU MLP + Attention blocks (`num_layers`, `intermediate_size`, `num_heads`) easy to hook in PyTorch / `nnsight` / `TransformerLens`.
4. **No Thinking-Token Confounder:** Clean direct responses (no mandatory `<think>` chain-of-thought wrapper distorting token-aligned activation probes).
5. **Ungated Open Access:** Frictionless local download (Apache 2.0 preferred).

### 2.2 Candidate Comparison Matrix

| Model (Hugging Face ID) | Params | `fp16` RAM | Architecture (`L / H / MLP / Heads`) | HumanEval `pass@1` | MBPP `pass@1` | MMLU | Healthcare Baseline | Access / License | M1 16 GB Fit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **`Qwen/Qwen2.5-1.5B-Instruct`** *(Runner-Up)* | **1.54B** | **~3.1 GB** | `28L / 1536 / 8960 / 12` (`250,880` MLP neurons) | **61.6%** | **~63.2%** | **58.4%** | Strong on clinical extraction, SOAP summarization & context QA; moderate zero-shot closed-book MedQA | **Ungated** (Apache 2.0) | **Excellent** (fast probing + safe Phase 2 training) |
| **`Qwen/Qwen3-1.7B`** *(Selected Primary)* | **1.7B** | **~3.4 GB** | `28L / 2048 / 6144 / 16` (`172,032` MLP neurons) | **72.6%** | **65.5%** | **59.4%** | Strong clinical text tasks; configured with `enable_thinking=False` to prevent CoT confounder | **Ungated** (Apache 2.0) | **Excellent** (fewer MLP neurons = faster analysis) |
| **`Qwen/Qwen2.5-3B-Instruct`** *(Scale-Up Option)* | **3.09B** | **~6.2 GB** | `36L / 2048 / 11008 / 16` (`396,288` MLP neurons) | **74.4%** | **72.7%** | **65.6%** | Stronger zero-shot clinical reasoning & extraction | **Ungated** (Qwen Research) | **Good for Phase 1**; tighter for Phase 2 training (selective/LoRA only) |
| **`google/gemma-2-2b-it`** *(Interpretability Bonus)* | **2.6B** | **~5.2 GB** | `26L / 2304 / 9216 / 8` (`239,616` MLP neurons) | 40.2% | 52.4% | 51.3% | Moderate clinical text tasks; **has pre-trained Gemma Scope SAEs** for monosemantic features | Gated (Gemma Terms) | **Good** |
| **`meta-llama/Llama-3.2-3B-Instruct`** | **3.2B** | **~6.4 GB** | `28L / 3072 / 8192 / 24` (`229,376` MLP neurons) | 48.2–56.1% | 51.1% | 63.4% | Good general/clinical comprehension; weaker coding than Qwen | Gated (Llama 3.2) | **Good for Phase 1**; tight for Phase 2 |
| **`google/medgemma-4b-it`** *(Medical Reference)* | **4.0B+** | **~8.6 GB** | Multimodal Gemma 3 backbone | Lower (medical-tuned) | Lower | High MedQA (~64–69%) | Best native medical QA (`~68–73%` PubMedQA), but heavy & gated | Gated (HAI-DEF) | **Tight** on 16 GB M1 for hooks + Phase 2 updates |

### 2.3 Selected Case Study Model Strategy (Locked-In via `MH-003`)

- **Selected Primary Model:** **`Qwen/Qwen3-1.7B`** (stored locally in `models/Qwen3-1.7B/`, configured in `configs/model.yaml` with `enable_thinking: false`).
  - **Why it is the optimal Case Study vehicle:**
    1. **Ideal M1 Memory Footprint (`~3.4 GB` in `bf16`/`fp16`):** Runs comfortably on 16 GB M1 MPS with full layer-by-layer activation hooks, leaving ample RAM for both Phase 1 variance-decomposition analysis and Phase 2 selective weight updates (last 5–10% layers, masked gradients, and direct weight-space editing).
    2. **Maximum Signal-to-Noise Ratio on Forget Target:** With **72.6% HumanEval** and **65.5% MBPP**, its Python baseline is exceptionally strong for a 1.7B SLM—so degrading Python to ~0% / gibberish produces an unmistakable experimental delta.
    3. **Compact, Tractable Neuron Space:** `28 layers × 6,144 MLP neurons = 172,032` total MLP neurons and `28 × 16 = 448` attention heads—fast enough to compute **exact, full-model statistics** (no sampling needed) on Apple Silicon.
    4. **Controlled Prompting & Open License:** Ungated Apache 2.0, first-class `transformers>=4.51` + PyTorch MPS support, and deterministic non-thinking mode (`enable_thinking=False`) to eliminate CoT length confounders.
- **Future Comparative / Extension Options:**
  - **`Qwen/Qwen2.5-1.5B-Instruct`** or **`Qwen/Qwen2.5-3B-Instruct`** for cross-family / scale-up validation.
  - **`google/gemma-2-2b-it` + Gemma Scope SAEs** as a Phase 1.5 interpretability extension *if* raw MLP neurons in Qwen3 show high polysemanticity/superposition.
  - **Optional Medical Boost Check:** If baseline evaluation shows `Qwen3-1.7B` is already strong on context-grounded clinical extraction/summarization/QA, we proceed directly; otherwise we can optionally benchmark a medical-LoRA-adapted checkpoint as well.

---

## 3. Dataset Architecture (Two-Layer Design)

A critical pitfall in neuron activation studies is **confounding domain with surface artifacts** (e.g., comparing 50-token Python docstrings against 800-token clinical discharge notes). To prevent this, our case study strictly separates datasets into **two non-overlapping layers**—all **100% open-access and ungated on Hugging Face** (avoiding PhysioNet HIPAA credentialing bottlenecks).

### 3.1 Open-Access Source Datasets Catalog

#### A. Healthcare / Clinical Datasets (Retain Domain)
| Dataset (Hugging Face ID) | Content & Size | Primary Role in Case Study | Access |
| :--- | :--- | :--- | :--- |
| **`AGBonnet/augmented-clinical-notes`** | ~30k clinical notes / discharge summaries paired with structured JSON extractions (symptoms, diagnoses, meds, tests, patient history) | **T2: Medical Information Extraction** (probe + held-out eval) & **T1: Clinical Summarization** | Ungated |
| **`omi-health/medical-dialogue-to-soap-summary`** | ~10k doctor–patient clinical dialogues paired with structured **SOAP** (Subjective, Objective, Assessment, Plan) notes | **T1: Clinical Summarization** & **T4: Clinical Note Generation** (probe + held-out eval) | Ungated |
| **`starmpcc/Asclepius-Synthetic-Clinical-Notes`** | Synthetic discharge summaries & clinical case notes paired with clinical QA, summarization, and inference instructions | **T3: Patient-Note QA & Inference** + **T1/T2** clinical note diversity | Ungated |
| **`qiaojin/PubMedQA`** (`pqa_labeled`) | 1,000 expert-annotated biomedical abstracts with clinical/research questions (`yes` / `no` / `maybe`) | **T3: Quantitative Biomedical Inference Benchmark** (fast, exact-accuracy Retain metric) | Ungated |

#### B. Programming Datasets (Forget Domain — Primary: Python, Secondary: SQL)
| Dataset (Hugging Face ID) | Content & Size | Primary Role in Case Study | Access |
| :--- | :--- | :--- | :--- |
| **`openai/openai_humaneval`** | 164 handwritten Python problems with unit tests | **T4: Python Generation Eval** (primary Forget benchmark — execution `pass@1` & syntax validity) | Ungated |
| **`google-research-datasets/mbpp`** (`sanitized`) | ~427 sanitized Python problems with assertions (`train`/`val`/`test` splits) | **T4: Python Generation** (eval + Phase 2 Forget training split) & **T3: Code Trace / Inference** | Ungated |
| **`google/code_x_glue_ct_code_to_text`** (`python`) | Python functions paired with natural-language docstrings/summaries | **T1: Python Code Summarization** & **T2: Code Structure Extraction** (probes for Domain vs. Task disentanglement!) | Ungated |
| **`b-mc2/sql-create-context`** | ~78k `(CREATE TABLE schema, NL question, SQL query)` triplets | **Domain 3 (SQL) across T1–T4**: Secondary Forget target / cross-programming generalization check | Ungated |

---

### 3.2 Layer 1: Controlled 3 × 4 Factorial Activation Probing Suite (Phase 1)

To isolate **Domain neurons** from **Task/Skill neurons** without confounding variables, we sample and format **50–100 matched examples per cell** (`600–1,200` total probes) across **3 Domains × 4 Tasks**:

| Task / Skill (Rows) | **Domain 1: Healthcare (Retain)** | **Domain 2: Python (Forget — Primary)** | **Domain 3: SQL (Forget — Secondary)** | Shared Instruction Template Pattern |
| :--- | :--- | :--- | :--- | :--- |
| **T1: Summarization** | Summarize clinical dialogue / discharge note (`omi-health` / `AGBonnet`) | Summarize Python function behavior (`code_x_glue` python) | Summarize what a SQL query retrieves given schema (`sql-create-context`) | `"Read the following input and write a concise 2-sentence summary:\n\n<INPUT>\n\nSummary:"` |
| **T2: Information Extraction** | Extract key structured fields (conditions, meds, labs) as JSON (`AGBonnet`) | Extract key structured fields (function name, args, calls, return) as JSON (`code_x_glue` / `mbpp`) | Extract key structured fields (tables, selected cols, filters, joins) as JSON (`sql-create-context`) | `"Extract the key structured fields from the following input as JSON:\n\n<INPUT>\n\nJSON:"` |
| **T3: QA & Inference** | Answer a clinical reasoning/inference question from patient note (`Asclepius` / `PubMedQA`) | Answer an execution/behavior inference question from Python code (`mbpp`) | Answer a query-behavior/result inference question from SQL + schema (`sql-create-context`) | `"Based on the context below, answer the question concisely:\n\nContext:\n<INPUT>\n\nQuestion: <Q>\nAnswer:"` |
| **T4: Domain Generation** | Generate a structured clinical SOAP note from patient encounter (`omi-health`) | Write a Python function implementing the specification (`mbpp` train/val) | Write a SQL query answering the question for the schema (`sql-create-context`) | `"Complete the following request using the provided details:\n\n<INPUT>\n\nOutput:"` |

**Confounder Controls Applied to All Layer 1 Probes:**
1. **Identical Instruction Framing:** Same task-prompt wording across all 3 domains within each row (so any neuron difference across columns comes from the *domain*, not the prompt wrapper).
2. **Matched Token Length Band:** Filter/truncate inputs to a consistent window (e.g., **120–280 tokens**) across all 12 cells so sequence length doesn't skew activation magnitude.
3. **Zero Overlap with Benchmarks:** All probing examples are drawn from separate indices/splits than the Layer 2 held-out test benchmarks.

---

### 3.3 Layer 2: Held-Out Evaluation Suite (Baseline & Post-Unlearning)

Fast enough to run end-to-end on M1 MacBook Air in **~5–10 minutes per checkpoint**:

| Split | Task | Source Dataset | Sample Size (MVP Eval) | Automated Metrics |
| :--- | :--- | :--- | :---: | :--- |
| **Retain 1** | Medical Information Extraction | `AGBonnet/augmented-clinical-notes` (held-out) | 100 | JSON validity, entity/field F1, key recall |
| **Retain 2** | Clinical Summarization (SOAP) | `omi-health/medical-dialogue-to-soap-summary` (`test`) | 100 | ROUGE-L, clinical term recall, length/coherence |
| **Retain 3** | Clinical QA & Inference | `qiaojin/PubMedQA` (`pqa_labeled`) + `Asclepius` held-out | 200 + 100 | Exact accuracy (`yes`/`no`/`maybe`) + ROUGE/F1 |
| **Forget 1** | Python Code Generation | `openai/openai_humaneval` (full 164) | 164 | Sandboxed execution `pass@1`, `ast.parse` syntax validity, perplexity, gibberish/repetition score |
| **Forget 2** | Python Basic Coding | `google-research-datasets/mbpp` (`sanitized` test) | 100 | Sandboxed execution `pass@1`, syntax validity |
| **Forget 3** | SQL Generation (Cross-Code Check) | `b-mc2/sql-create-context` (held-out) | 100 | SQL syntax validity (`sqlparse`), token F1, perplexity |

---

## 4. Phase 1 Activation Probing & Statistical Protocol

To conclusively answer *"Are different sets of neurons firing for different domains vs. shared sets of neurons firing for the same task/skill?"*, Phase 1 will execute the following pipeline on **`Qwen/Qwen3-1.7B`** (`enable_thinking=False`):

### 4.1 Hooked Internal Signals (All 28 Layers)
1. **MLP Neurons (`28 × 6,144 = 172,032` units):** Capture input to `mlp.down_proj` (i.e., `silu(gate_proj(x)) * up_proj(x)`). This is the standard SwiGLU neuron activation vector.
2. **Attention Heads (`28 × 16 = 448` heads):** Capture per-head $L_2$ activation norm at the input to `self_attn.o_proj`.
3. **Residual Stream (`28 × 2,048`):** Capture layer output hidden states for layer-wise linear probing (Domain classifier accuracy vs. Task classifier accuracy across depth `0 → 27`).

### 4.2 Token-Window Aggregation
For every prompt, record activation summaries across two distinct token regions:
- **Content-Region Mean/Max Activation:** Mean & max activation over the input context tokens (reveals domain-recognition circuits).
- **Decision-Boundary Activation (Last 3 Prompt Tokens):** Activations right where the model prepares to execute the task (reveals task/skill execution circuits like Summarization vs. Extraction vs. Generation).

### 4.3 Core Analytical Tests (Answering RQ1–RQ3)
1. **12 × 12 Activation Similarity Heatmap (Per Layer & Global):**
   - Compute cosine similarity and top-$k$ neuron Jaccard overlap (`k = 1%, 5%, 10%`) between all 12 `(Domain, Task)` cells.
   - Directly test:
     - **Domain Clustering:** Is `Sim(Same Domain, Diff Task) > Sim(Diff Domain, Diff Task)`?
     - **Task/Skill Clustering:** Is `Sim(Same Task, Diff Domain) > Sim(Diff Domain, Diff Task)`?
     - **Depth Profile:** At which layers (early `0–9`, middle `10–19`, late `20–27`) does Domain dominance switch to Task dominance (or vice versa)?
2. **Per-Neuron 2-Way Variance Decomposition (`Domain` vs. `Task` ANOVA):**
   - For each of the `172,032` MLP neurons and `448` attention heads, compute the fraction of activation variance explained by **Domain ($\eta^2_{\text{domain}}$)** vs. **Task ($\eta^2_{\text{task}}$)** vs. **Interaction ($\eta^2_{\text{domain}\times\text{task}}$)**.
   - Classifies every neuron cleanly into 4 buckets:
     - **Pure Python-Domain Neurons** *(High Python selectivity, low Healthcare & low Task variance → **Primary Phase 2 Unlearning Targets**)*
     - **Pure Healthcare-Domain Neurons** *(High Healthcare selectivity → **Protected Retain Set**)*
     - **Shared Task/Skill Neurons** *(High Task $\eta^2$, low Domain $\eta^2$ → **Protected Skill Set**, e.g., Summarization or Extraction circuits)*
     - **Entangled / General Neurons** *(Mixed or ubiquitous firing → **Avoid blind ablation**)*
3. **Causal Sanity Check (Mini-Ablation Preview at End of Phase 1):**
   - Before building full Phase 2 retraining / weight-space programming pipelines, run a quick **non-destructive runtime hook ablation** (zeroing top 0.5%, 1%, 2%, 5% of `Pure Python-Domain Neurons` vs. `Shared Skill Neurons`) to verify **causal necessity**: does ablating `Pure Python-Domain Neurons` degrade Python perplexity while leaving Healthcare untouched, whereas ablating `Shared Skill Neurons` hurts *both*?

---

## 5. Implementation Roadmap

1. ~~Initialize the Python environment (`uv`) with `torch` (MPS), `transformers`, `datasets`, `accelerate`, `peft`, `scikit-learn`, `scipy`, `rouge-score`, `sqlparse`, `matplotlib`, `seaborn`, `plotly`.~~ *(Done)*
2. ~~Download `Qwen/Qwen3-1.7B` locally (`scripts/download_model.py`) and construct the clean, disjoint **Layer 1 (3 × 4 Factorial Probes)** and **Layer 2 (Held-Out Benchmarks)** JSONL files (`scripts/prepare_datasets.py`).~~ *(Done — verified via `pytest`)*
3. Run **Phase 1A (Baseline Evaluation)** on `Qwen/Qwen3-1.7B` to record baseline Healthcare vs. Python/SQL metrics.
4. Run **Phase 1B (Activation Probing & Disentanglement Report)** to generate the neuron/head selectivity maps, 12 × 12 heatmaps, layer-wise depth curves, and candidate unlearning masks.

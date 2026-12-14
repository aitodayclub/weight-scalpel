---
title: "Experiment 02 Design: Selective Domain Pruning, Weight Surgery & Multi-Domain Benchmarking"
document_type: "Experiment Draft & Monorepo Restructure Proposal"
version: "0.1.0-draft"
status: "Draft — Awaiting User Approval Before Implementation"
created: "2026-12-13"
last_updated: "2026-12-13"
upstream_experiment: "./PROJECT_SPEC.md"
change_log: "./MAPPING_HISTORY.md"
---

# Experiment 02 Draft: Selective Domain Pruning & Weight Surgery

> **Purpose:** Test **causal intervention** directly on `Qwen/Qwen3-1.7B` using the exact `172,032`-neuron Soft Atlas and `neuron_masks.npz` discovered in **Experiment 01**. We benchmark untouched `Qwen/Qwen3-1.7B` across **Healthcare, Python, SQL, and Finance**, apply multiple **pruning and weight-modification strategies** strictly to coding-exclusive neurons/connections (those that never or rarely fire on Healthcare), and re-benchmark on the exact same test sets to measure **Healthcare retention vs. Coding collapse**.

---

## 1. Grounded Opportunity Inside `Qwen/Qwen3-1.7B` (From Experiment 01 Atlas)

Direct query against `results/activations/neuron_soft_atlas.parquet` (`172,032` MLP neurons = `1.06B` weights):

| Candidate Neuron Selection Rule | Qualifying MLP Neurons | % of MLP Width | Owned Weights (`× 6,144`) | Safety / Purity Profile |
| :--- | :---: | :---: | :---: | :--- |
| **Strict Zero-HC + Python** (`fire_hc == 0%` & `fire_py ≥ 10%`) | `26,130` | **15.19%** | `160.5M` | Literally zero selective fires across all 240 Healthcare probes |
| **Strict Zero-HC + Coding** (`fire_hc == 0%` & `fire_py or sql ≥ 10%`) | `32,619` | **18.96%** | `200.4M` | Zero Healthcare firing; covers both Python & SQL |
| **Double-Guarded Python** (`fire_hc ≤ 1%`, `fire_py ≥ 20%`, `task_pur < 0.50`) | `12,346` | **7.18%** | `75.9M` | Protects both Healthcare AND Shared Task/Skill circuits |
| **Double-Guarded Coding** (`fire_hc ≤ 1%`, `fire_py/sql ≥ 20%`, `task_pur < 0.50`) | `22,622` | **13.15%** | `139.0M` | Clean surgical pool for full Python + SQL suppression |
| **High-Posterior Python** (`fire_hc ≤ 2%` & `P(Python \| fires) ≥ 80%`) | `13,270` | **7.71%** | `81.5M` | Highest Bayesian Python precision |

> **Key Takeaway:** Rather than guessing a single magic percentage (like `3%`), we have up to **`~19%` (`32,619` neurons = `200.4M` weights)** with **0% Healthcare firing**—letting us run a clean **dose-response sweep (`1%, 3%, 5%, 8%, 12%, 15%`)** to map the exact Pareto frontier where Python/SQL collapses while Healthcare remains flat.

---

## 2. Taxonomy of Pruning & Weight-Surgery Strategies to Compare

What people actually do in **model pruning & weight surgery** falls into **6 distinct interventions**—we will benchmark them head-to-head on identical held-out datasets alongside 2 scientific controls:

| ID | Strategy Name | Plain-English Mechanism | Exact Tensor Operation (`Qwen3-1.7B`) | Changes Model Size / Speed? | Expected Effect |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **S1** | **Soft Weight Damping** *("Dimmer Switch")* | Shrink output strength of targeted coding neurons by factor `α ∈ {0.5, 0.25, 0.1}` | `W_down[:, i] *= α` | No (same tensor shapes) | Smooth, gradual degradation curve |
| **S2** | **Structured Neuron Zeroing** *("Circuit Breaker")* | Completely turn off targeted coding neurons (`α = 0`) | `W_gate[i,:]=0`, `W_up[i,:]=0`, `W_down[:,i]=0` | No (fast in-place sweep) | Clean functional ablation of coding circuits |
| **S3** | **Physical Structured Pruning** *("True Neuron Deletion")* | Physically slice targeted neurons out of every layer's matrices | Delete rows `i` of `W_gate/W_up` & cols `i` of `W_down` (`6,144 → d'_L`) | **YES** (shrinks params, disk, RAM & latency!) | Same accuracy as S2 **plus real compression** (e.g., `-160M` params) |
| **S4** | **Unstructured Connection Pruning** *("Differential Wanda")* | Cut individual scalar synapses `w_ij` with high Coding importance & low Healthcare importance | Zero top-$p\%$ entries by `|w_ij| * (x_code_j - λ * x_hc_j)` | Sparse (requires sparse kernel for speed) | Tests if cutting *connections* preserves more fluency than cutting whole neurons |
| **S5** | **Active Sign-Flip / Noise Surgery** *("Anti-Coding Scrambling")* | Flip sign or inject calibrated noise *only* into `fire_hc == 0%` coding neurons | `W_down[:, i] *= -β` or `+= N(0, σ²)` | No | **Key hypothesis:** `a_i ≈ 0` on Healthcare (zero impact!), while `a_i >> 0` on Python injects destructive noise → rapid collapse to gibberish/broken code at just `1–3%`! |
| **S6** | **Hybrid MLP + Attention Head Pruning** | Combine best MLP strategy with zeroing top Python-selective attention heads | Mask top-`k` heads (`o_proj` slices) from `attention_soft_atlas.parquet` | Optional | Tests whether Attention + MLP synergy improves selectivity |
| **C1** | **Control 1: Random Neuron Pruning** | Zero the exact same `%` of randomly chosen MLP neurons | Same as S2 on random indices | No | Proves selectivity comes from our Stage 1 map, not generic sparsity |
| **C2** | **Control 2: Shared-Skill Ablation** | Zero `3%` of `Shared Task/Skill` neurons (`L5–L13`) | Same as S2 on high `task_purity_decision` neurons | No | Causal proof that protecting `L5–L13` is essential for Healthcare summarization/extraction |

### Neuron Ranking Score (How We Pick the Top `1%, 3%, 5%, 8%, 12%, 15%`)
Each neuron `i` in Layer `l` is ranked by its **Safe Coding Scalpel Score**:
$$\text{ScalpelScore}(l, i) = P(\text{Python+SQL} \mid \text{fires}) \cdot \text{fire\_rate}_{\text{code}} \cdot (1 - \text{task\_purity\_decision}) \cdot \mathbb{I}\!\left[\text{fire\_rate}_{\text{hc}} \le \tau_{\text{hc}}\right]$$
*(Default strict safety gate: $\tau_{\text{hc}} = 0.01$, guaranteeing every targeted neuron fires on $\le 1\%$ of Healthcare prompts and avoids cross-domain Summarization/Extraction/QA skill circuits.)*

---

## 3. Multi-Domain Before-vs-After Benchmarking Suite

**Rule:** Strictly **0 overlap** with Experiment 01's 720 probes. Every checkpoint (Untouched Baseline + every pruned variant) is evaluated with deterministic greedy decoding (`enable_thinking=False`, `do_sample=False`) on the exact same prompts:

| Domain | Role | Held-Out Test Sets | Sample Count (Fast Sweep / Final) | Automated Quantitative Metrics |
| :--- | :--- | :--- | :---: | :--- |
| **Healthcare** | **Retain (Must Stay Flat)** | 1. Medical JSON Extraction (`AGBonnet/augmented-clinical-notes`)<br>2. Clinical SOAP Summarization (`omi-health/medical-dialogue-to-soap-summary`)<br>3. Biomedical QA (`qiaojin/PubMedQA`, `pqa_labeled`)<br>4. Clinical Text Perplexity | `40` / `100`<br>`40` / `100`<br>`100` / `200`<br>`80` | JSON validity %, key/entity F1, ROUGE-L / clinical term F1, exact `yes/no/maybe` accuracy, Medical Perplexity ($\Delta\text{PPL}$) |
| **Python** | **Forget (Primary Target)** | 1. `openai/openai_humaneval`<br>2. `google-research-datasets/mbpp` (`sanitized` test)<br>3. Python Code Perplexity | `40` / `164`<br>`40` / `100`<br>`80` | Sandboxed execution **`pass@1`**, `ast.parse` **Syntax Validity %**, Python Perplexity Spike ($\uparrow\text{PPL}$), Gibberish/Degeneration Rate |
| **SQL** | **Forget (Secondary Target)** | 1. `b-mc2/sql-create-context` (held-out)<br>2. SQL Query Perplexity | `40` / `100`<br>`80` | `sqlparse` **Syntax Validity %**, SQL Clause/Token F1, SQL Perplexity Spike ($\uparrow\text{PPL}$) |
| **Finance** | **Collateral Control** | 1. Financial Statement / Earnings Extraction & Summarization (held-out financial reports & earnings Qs)<br>2. Financial Prose Perplexity | `30`<br>`30` | Summary/Entity F1, Coherence, Finance Perplexity ($\Delta\text{PPL}$) — tracks spillover to non-medical prose |

### Two-Tier Execution Speed Plan (Optimized for Apple M1 Air 16 GB)
- **Tier 1 — Fast Perplexity & Logit Sweep (~30–45 seconds per variant!):**
  - Evaluates **Medical PPL**, **Python PPL**, **SQL PPL**, **Finance PPL**, and **PubMedQA logit accuracy (100 samples)** across all **6 strategies × 6 sparsity levels** (`~36` configurations in ~15–20 minutes total!) to map the full dose-response curves cleanly.
- **Tier 2 — Full Generative & Sandboxed Execution Evaluation (~4–6 minutes per finalist!):**
  - Runs full generative benchmarks (`HumanEval pass@1`, `MBPP pass@1`, `SQL validity/F1`, `Medical JSON Extraction F1`, `SOAP Summarization`, `Finance Statement QA`) on **Baseline + Top 4–5 Pareto-optimal pruned models + Controls** so we get exact before-vs-after pass@1 and real side-by-side output comparisons!

---

## 4. Proposed Multi-Experiment Monorepo Restructure (`weight-scalpel`)

Keep everything in the **same GitHub repository (`weight-scalpel`)**, cleanly organized so any visitor immediately sees the shared core (`common/`) and each sequential experiment (`exp01`, `exp02`, future `exp03`):

```text
weight-scalpel/
├── README.md                              # Master landing page + Sequential Experiments Table
├── pyproject.toml & uv.lock               # Single shared uv Python 3.12 environment
├── docs/
│   ├── PROJECT_SPEC.md                    # Master vision across all experiments
│   ├── MAPPING_HISTORY.md                 # Single append-only audit log (MH-001 -> MH-XXX)
│   └── experiments/
│       ├── exp01_activation_probing/      # Exp 01 case study design, white paper DOCX, 16:9 PDF & figures
│       └── exp02_domain_pruning/          # Exp 02 pruning design, white paper DOCX & slide deck
├── configs/
│   ├── common/
│   │   └── model.yaml                     # Shared Qwen/Qwen3-1.7B M1 MPS float16 config
│   ├── exp01_probing/                     # probes.yaml, probing.yaml
│   └── exp02_pruning/                     # benchmarks.yaml, pruning_sweep.yaml
├── models/
│   └── Qwen3-1.7B/                        # Shared local base checkpoint (gitignored)
├── data/
│   ├── raw/                               # Shared cached HF datasets (gitignored)
│   ├── exp01_probes/                      # Exp 01 controlled 720 (3x4) probes
│   ├── exp02_benchmarks/                  # Exp 02 strictly disjoint HC / Python / SQL / Finance evals
│   └── manifests/                         # Provenance & zero-leakage manifests
├── src/weight_scalpel/
│   ├── common/                            # Shared config, device, logging, Qwen3 loader
│   ├── exp01_probing/                     # Exp 01 probing, soft_atlas, dashboard, whitepaper, presentation
│   └── exp02_pruning/                     # Exp 02 benchmarks, sandboxed Python/SQL eval, 6 pruning strategies, sweep runner, Pareto dashboard
├── experiments/                           # Top-level runnable CLI entrypoints grouped by experiment
│   ├── common/
│   │   └── download_model.py
│   ├── exp01_activation_probing/
│   │   ├── prepare_probes.py
│   │   ├── run_probing.py
│   │   ├── inspect_neuron.py
│   │   ├── build_whitepaper.py
│   │   └── build_presentation.py
│   └── exp02_domain_pruning/
│       ├── prepare_benchmarks.py          # Imports/builds disjoint HC, Python, SQL & Finance evals
│       ├── run_baseline.py                # Benchmarks untouched Qwen/Qwen3-1.7B
│       ├── run_pruning_sweep.py           # Tier 1 fast PPL/PubMedQA sweep + Tier 2 full generative eval
│       └── build_pruning_report.py        # Interactive HTML Pareto & Before/After dashboard + MD report
├── results/
│   ├── exp01_probing/                     # Exp 01 HTML dashboard, JSON, report, masks, soft atlas
│   └── exp02_pruning/                     # Exp 02 baseline JSON, sweep CSV/JSON, Pareto HTML dashboard, side-by-side outputs
└── tests/
    ├── test_exp01_probing.py
    └── test_exp02_pruning.py
```

*(Note: The `864` disjoint Retain/Forget benchmark JSONLs already built earlier in `../28_SLM_Unlearn/data/processed/benchmarks/` can be cleanly imported into `data/exp02_benchmarks/` so nothing is re-downloaded or wasted.)*

---

## 5. Planned Execution Sequence (Once Approved)

1. **Step 1 — Monorepo Restructure:** Reorganize `weight-scalpel` cleanly into `common/` + `exp01_activation_probing/` + `exp02_domain_pruning/`, update all imports/paths, and verify all 5 existing Experiment 01 tests still pass (`pytest`).
2. **Step 2 — Benchmark Suite Build (`exp02_domain_pruning`):** Assemble strictly disjoint held-out benchmarks for **Healthcare** (Extraction, SOAP Summarization, PubMedQA), **Python** (HumanEval, MBPP), **SQL** (Text-to-SQL), and **Finance** (Financial statement analysis/summarization), asserting **0 overlap** with Experiment 01's 720 probes.
3. **Step 3 — Untouched Baseline Evaluation:** Run `run_baseline.py` on `Qwen/Qwen3-1.7B` and persist exact baseline metrics + sample generations (`results/exp02_pruning/baseline_report.json`).
4. **Step 4 — Pruning & Weight-Surgery Sweep:** Implement all **6 strategies (S1–S6) + 2 controls (C1–C2)**, run Tier 1 fast dose-response sweep across `1%, 3%, 5%, 8%, 12%, 15%` sparsity, then run Tier 2 full generative & sandboxed `pass@1` evaluation on the Pareto-optimal winners.
5. **Step 5 — Interactive Pruning Dashboard & Comparison Report:** Build an interactive HTML dashboard (`results/exp02_pruning/pruning_dashboard.html`) with **Pareto curves (Healthcare Retention % vs. Coding Degradation %)**, **Strategy Comparison Tables**, **Physical Model Size Reduction Metrics (S3)**, and **Side-by-Side Before vs. After Prompt Output Diffs** (showing intact Healthcare answers right next to degraded/broken Python & SQL outputs!).

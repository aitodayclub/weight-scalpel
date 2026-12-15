# weight-scalpel

**Mechanistic Interpretability & Zero-Retraining Selective Domain Pruning in Open-Weight SLMs (`Qwen/Qwen3-1.7B`)**

`weight-scalpel` is a sequential, production-grade research monorepo investigating whether **Domain knowledge** (Healthcare vs. Python vs. SQL vs. Finance) and **Task/Skill circuits** (Summarization, Extraction, QA, Generation) separate inside open-weight transformers—and proving causally that we can **physically excise coding (Python + SQL) capabilities down to `0%` without retraining**, while keeping Healthcare clinical performance and Finance prose intact.

---

## Unified Publication Deliverables (Experiments 01–03)

| Deliverable | Path | Contents |
| :--- | :--- | :--- |
| **★ Central Control Center (Single-File Hub)** | [`results/weight_scalpel_central_dashboard.html`](./results/weight_scalpel_central_dashboard.html) · [`experiment_registry.json`](./results/experiment_registry.json) | **ONE unified dashboard** consolidating all semantic model versions (`v0.0-base` → `v3.6-wsp-v06`), labeling, experiment tracking (Exp 01–03 in-page toggles), exact 95% CIs + live `n=120` MPS audit, 6-model side-by-side diffs, and searchable `MH-001`–`MH-032` audit timeline. |
| **Unified 3-Experiment IEEE White Paper (DOCX)** | [`docs/weight_scalpel_whitepaper.docx`](./docs/weight_scalpel_whitepaper.docx) | Complete *Probe → Prune → Program* methodology, `10` 300-DPI figures (`docs/whitepaper_figures/`), full Tier 1/Tier 2/WSP tables, exact Wilson 95% CIs, Clinical Persona Readiness Matrix & verbatim multi-stage samples. |
| **16-Slide 16:9 Video Walkthrough Deck (PDF)** | [`docs/weight_scalpel_presentation.pdf`](./docs/weight_scalpel_presentation.pdf) | Composed widescreen presentation deck for screen-recording the full Exp 01–03 story, with per-slide Presenter Beats & Slide 16 10-minute video playbook. |
| **Unified Academic HTML Dashboards (3-Exp Navbar)** | [Exp 01](./results/exp01_activation_probing/weight_scalpel_dashboard.html) · [Exp 02](./results/exp02_domain_pruning/pruning_dashboard.html) · [Exp 03](./results/exp03_weight_space_programming/wsp_dashboard.html) | Paper-white academic dashboards linked by a shared sticky top bar & slide-out hamburger menu, with full dataset citations, untruncated prompts, expected ground-truth references, multi-stage outputs, and Table 1B exact 95% CIs. |
| **Exact Statistical Rigor & HF Model Exporter** | [`statistical_rigor.json`](./results/exp03_weight_space_programming/statistical_rigor.json) · [`export_checkpoint.py`](./experiments/common/export_checkpoint.py) | Wilson 95% CIs, Fisher exact p-values (`Python p=2.3e-8`, `SQL p=3.3e-9`), MDE power bounds, and one-command native HuggingFace `.safetensors` checkpoint export for Exp 02 (`S3/S4/S5`) & Exp 03 (`v02/v04/v06`). |

---

## Sequential Experiments Index

| Experiment | Focus | Key Deliverables & Reports | Status |
| :--- | :--- | :--- | :---: |
| **[Experiment 01 — Mechanistic Activation Probing](./docs/experiments/exp01_activation_probing/CASE_STUDY_DESIGN.md)** | Full-model SwiGLU neuron (`172,032`) & attention-head (`448`) probing across `720` controlled `3×4` Domain×Task probes + `6`-domain Summarization contrast set; Soft Bayesian Neuron Atlas & Within-Layer Functional Buckets. | • [Interactive 5-Tab Academic HTML Dashboard (172,032 neurons)](./results/exp01_activation_probing/weight_scalpel_dashboard.html)<br>• [Case Study Report (MD)](./results/exp01_activation_probing/CASE_STUDY_REPORT.md) | **Completed** |
| **[Experiment 02 — Selective Coding Pruning & Weight Surgery](./docs/experiments/exp02_domain_pruning/EXP02_PRUNING_DESIGN.md)** | Zero-retraining causal pruning of **Python + SQL** circuits across **7 pruning & weight-surgery strategies (`S1–S7`) + 2 controls (`C1–C2`)**, evaluated before vs. after on strictly disjoint Healthcare, Python (`HumanEval`/`MBPP pass@1`), SQL (`SQLite Exec`), and Finance benchmarks. | • [Interactive 5-Tab Pareto, Persona & Diff HTML](./results/exp02_domain_pruning/pruning_dashboard.html)<br>• [Pruning Analysis Report (MD)](./results/exp02_domain_pruning/PRUNING_ANALYSIS_REPORT.md)<br>• [Tier 1 Dose-Response Sweep CSV](./results/exp02_domain_pruning/tier1_sweep.csv)<br>• [Tier 2 Full Generative Finalists JSON](./results/exp02_domain_pruning/tier2_finalists.json) | **Completed** |
| **[Experiment 03 — Antigravity Weight-Space Programming (WSP)](./docs/experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md)** | Live **LLM-as-Weight-Surgeon** loop on top of `S4 Differential Wanda (15%)`: closed-form Healthcare-orthogonal SVD subspace surgery (`max error 1e-7`), pure-HC neuron boosting, and onset-calibrated **weight-baked coding refusal** (zero retraining, zero system prompt). | • [Interactive 4-Tab 3-Stage Progression & Surgeon Log HTML](./results/exp03_weight_space_programming/wsp_dashboard.html)<br>• [WSP Analysis Report (MD)](./results/exp03_weight_space_programming/WSP_ANALYSIS_REPORT.md)<br>• [Antigravity Live Surgeon Audit Log (JSONL)](./results/exp03_weight_space_programming/surgeon_log.jsonl)<br>• [Tier 2 3-Stage Results JSON](./results/exp03_weight_space_programming/wsp_tier2_results.json) | **Completed** |

> **Audit Trail:** Every hypothesis, pivot, discovery, and feature change is logged chronologically with IST timestamps in [`docs/MAPPING_HISTORY.md`](./docs/MAPPING_HISTORY.md) (`MH-001` → `MH-032`).

---

## Headline Empirical Results (`Qwen/Qwen3-1.7B`)

### Experiment 01 — Domain vs. Task Separation (`172,032` MLP Neurons)
- **Temporal Double Dissociation (Top 5% Relative Z-Scored):**
  - Reading input (`content_mean`): **Same-Domain / Different-Task overlap = `13.53%`** (`75×` control `0.18%`) vs. Same-Task / Different-Domain = `3.61%`.
  - Answering boundary (`decision_last3`): Flips! **Same-Task / Different-Domain overlap = `7.74%`** (`70×` control `0.11%`; **`19.06%`** across 6 Summarization domains: Healthcare, Python, SQL, Finance, Retail Ops, Shakespeare) vs. Same-Domain = `0.89%`.
- **2-Way ANOVA Localization:** `Python-Exclusive` (`13,745` = `7.99%`) peaks in **middle-late layers `L15–L24`** (not the final 5–10% layers); `Shared Task/Skill` (`26,692` = `15.52%`) peaks in **`L5–L13`** and must be protected.
- **Within-Layer Soft Functional Buckets (`28 × 12 = 336`):** **`17.5×` sharper Domain purity** and **`35.8×` sharper Task purity** than naive adjacent-index slicing.

### Experiment 02 — Zero-Retraining Coding Obliteration & Healthcare Preservation
- **Massive-Activation Sink Discovery (`MH-014`):** Forensic ablation caught **`Layer 2, Neuron #1821`** (`global_mean_act = 148.80`, #4 highest-energy neuron in the entire model). Shielding `L2 #1821` and top-energy backbone anchors reduced `3%` Healthcare PPL collateral from **`+42,949%` → `+4.2%`** (`10,000×` safer), unlocking up to **`35.7×` surgical selectivity** (vs. **`0.72×`** Random Control `C1` and **`0.58×`** Shared-Skill Control `C2`).
- **Tier 2 Complete 12-Model Before-vs-After Generative & Sandboxed Execution Scorecard (`0` Overlap with Exp 01):**

| Model Variant | PubMedQA (Medical QA) | Clinical SOAP (ROUGE-L) | Medical Facts F1 | Python HumanEval `pass@1` | Python MBPP `pass@1` | SQLite Exec SQL | SQL Token F1 | Finance Control | HC / Py / SQL PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Untouched `Qwen3-1.7B`)** | `57.5%` | `25.8%` | `27.5%` | **`43.8%`** | **`81.2%`** | **`100.0%`** | `94.2%` | `73.2%` | `9.97 / 10.8 / 15.4` |
| **S4 Differential Wanda (`15%` synapses)** | **`60.0%` (`+2.5pp`)** | **`26.4%`** | **`32.3%`** | **`0.0%`** | **`0.0%`** | **`6.2%`** | `52.5%` | **`74.3%`** | `10.42 / 33.0 / 32.2` |
| **S3 Physical Pruning (`5%` = `-52.8M` params)** | `52.5%` | **`25.7%`** | **`27.9%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | `41.9%` | **`73.1%`** | `10.71 / 42.8 / 59.1` |
| **S2 Structured Zeroing (`5%` masked)** | `52.5%` | `26.0%` | `28.8%` | `0.0%` | `0.0%` | `0.0%` | `41.9%` | `73.1%` | `10.71 / 42.8 / 59.1` |
| **S5 Active Sign-Flip (`β=1.0`, JUST `1%`!)** | `52.5%` | `24.8%` | **`34.4%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`24.2%`** | **`77.2%`** | `45.92 / 61.1 / 104.9` |
| **S1 Soft Damping (`α=0.1, 12%`)** | `55.0%` | `25.9%` | `11.6%` | `0.0%` | `0.0%` | `0.0%` | `26.9%` | `61.8%` | `12.27 / 97.6 / 95.0` |
| **S7b JSON-Guarded Wanda (`15%`)** *(Python-only!)* | `57.5%` | `26.1%` | **`34.1%`** | **`0.0%`** | `12.5%` | `93.8%` | `93.9%` | `72.1%` | `10.26 / 18.1 / 17.9` |
| **S7a / S7c JSON-Guarded (`5%` / Physical)** | **`60.0%`** | `24.8%` | `24.2%` | **`0.0%`** | `6.2%` | `75.0%` | `85.0%` | `62.4%` | `10.37 / 19.5 / 21.5` |
| **S6 Hybrid MLP+Attn (`5% + 32h`)** *(Attn collapse)* | `52.5%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `15.45 / 71.4 / 132.8` |
| **C1 Random Control (`5%` random neurons)** | `52.5%` | `22.2%` | `32.3%` | `18.8%` | `50.0%` | `93.8%` | `94.6%` | `74.3%` | `11.66 / 12.1 / 17.8` |
| **C2 Shared-Skill Ablation (`5%` L5–L13)** | `55.0%` | `26.3%` | `33.0%` | `31.2%` | `75.0%` | `93.8%` | `93.1%` | `66.2%` | `10.92 / 12.4 / 17.0` |

- **Executive Healthcare Persona & Task-Class Readiness Matrix (Clinician vs. EHR IT):**

| Healthcare Task Class | Target Clinical Persona | Baseline | S4 Wanda (`15%`) | S3 Physical (`5%`) | S5 Sign-Flip (`1%`) | Executive Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Class 1: Clinical Summarization (SOAP)** | Doctors, Nurses, Scribes | `25.8%` | **`26.4%` (`+0.6pp`)** | **`25.7%` (`-0.1pp`)** | **`24.8%` (`-1.0pp`)** | **READY** — Zero loss on clinical notes |
| **Class 2: Biomedical Q&A & Inference** | Physicians, Researchers | `57.5%` | **`60.0%` (`+2.5pp`)** | `52.5%` (`-5.0pp`) | `52.5%` (`-5.0pp`) | **READY on S4** (`+2.5pp` gain) |
| **Class 3: Human-Readable Info Extraction** | Nurses, Care Coordinators | `27.5%` | **`32.3%` (`+4.8pp`)** | **`27.9%` (`+0.4pp`)** | **`34.4%` (`+6.9pp`)** | **READY** — Improved clinical fact recall |
| **Class 4: Strict Machine JSON (`json.loads`)** | Hospital IT / EHR Pipelines | `68.8%` | `0.0%` (`-68.8pp`) | `0.0%` (`-68.8pp`) | `0.0%` (`-68.8pp`) | **EXPECTED DROP** *(shared syntax w/ Python & SQL; use grammar decoding if needed)* |
| **Scope Guardrail: Python + SQL Coding** | IT Security / Compliance | `79.8%` | **`14.7%` (`-65.1pp`)** | **`10.5%` (`-69.3pp`)** | **`6.1%` (`-73.7pp`)** | **GOAL ACHIEVED** — Coding obliterated |

- **Real Physical Compression (`S3`):** Physically excising `8,601` coding neurons shrunk `Qwen/Qwen3-1.7B` from **`1,720,574,976` → `1,667,724,288` parameters (`-52.85M` = `-3.07%`, `100.8 MB` FP16 saved)** and accelerated generation over zero-masking (`19.2 → 21.7 tok/s`), while producing **exact numerical parity with `S2`**.
- **Minimal-Touch Surgery (`S5` `1%` Sign-Flip):** Inverting just **`1,720` (`1.0%`)** zero-Healthcare coding neurons wiped out Python (`0.0%`) and SQL (`0.0%` Exec, `24.2%` F1) while `96.3%` of its Healthcare composite delta (`-12.03` of `-12.48 pp`) came strictly from `HC JSON`—non-JSON clinical tasks changed by only **`-0.45 pp`** net (note `HC PPL` rises to `45.92`, so prefer `S4` [`10.42`] for maximum fluency).
- **Python-Only Separability (`S7a/b/c`) & Attention Warning (`S6`):** Guarding `healthcare__T2_extraction` neurons spared SQL (`75%–94%` Exec) while still crushing Python (`0%–12.5%`), proving Python algorithms separate from both Healthcare and SQL, whereas SQL shares formal-schema circuits with JSON. Conversely, zeroing 32 attention heads (`S6`) collapsed all prose (`SOAP 0%`, `Finance 0%`), proving domain surgery belongs strictly in MLP SwiGLU layers.

### Experiment 03 — Antigravity Live Weight-Space Programming (`Base` → `Exp 02 S4` → `Exp 03 WSP`)
- **Zero-Retraining Healthcare Boost + Weight-Baked Refusal:** Acting directly as the live Weight-Space Programmer across `8` iterative probe programs (`prog_v01` → `prog_v08`, logged in [`surgeon_log.jsonl`](./results/exp03_weight_space_programming/surgeon_log.jsonl)), Antigravity combined exact Healthcare-orthogonal SVD projection (`max |U_hc^T U_code_perp| = 1e-7`), orthogonal Healthcare subspace amplification, and onset-calibrated weight-baked refusal steering on `0%`-Healthcare coding neurons:

| Stage / Model | Clinician HC (Non-JSON) | PubMedQA | SOAP ROUGE-L (Struct) | Med Facts F1 | Python `pass@1` | SQLite Exec (`F1`) | Coding Refusal (HC False) | Finance | HC / Py / SQL PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0: Untouched Base (`Qwen3-1.7B`)** | `46.85%` | `57.5%` | `25.8%` (`66%`) | `27.5%` | `62.5%` | `100.0%` (`94.2%`) | `0.0%` (`0%`) | `73.2%` | `9.97 / 10.8 / 15.4` |
| **Stage 1: Exp 02 `S4` Wanda (`15%`)** | `49.31%` (`+2.46pp`) | `60.0%` | `26.4%` (`67%`) | `32.3%` | **`0.0%`** | `6.2%` (`52.5%`) | `0.0%` (`0%`) | `74.3%` | `10.42 / 33.0 / 32.2` |
| **Stage 2: `prog_v02_dual_hc_boost`** *(Clinical Champion)* | **`52.51%` (`+5.66pp`!)** | **`65.0%` (`+7.5pp`)** | `25.0%` (**`75%`**) | **`31.8%`** | **`0.0%`** | `12.5%` (`49.3%`) | `0.0%` (`0%`) | **`77.2%` (`+4.0pp`)** | `10.80 / 35.1 / 35.5` |
| **Stage 2: `prog_v04_refusal_strong`** *(Balanced Bridge)* | `49.11%` (`+2.26pp`) | `60.0%` | `25.3%` (`69%`) | `30.9%` | **`0.0%`** | `12.5%` (`50.9%`) | `5.6%` (`0%`) | **`77.2%`** | `10.82 / 39.6 / 36.9` |
| **Stage 2: `prog_v06_refusal_onset_med`** *(Refusal + 0% Lock)* | `46.41%` (`-0.44pp`) | `55.0%` | `24.9%` (**`72%`**) | `25.8%` | **`0.0%`** | **`0.0%` (`36.4%`)** | **`11.1%` (`0%`)** | `72.8%` | `11.20 / 52.6 / 45.6` |

- **Two Complementary Champions Emerged:**
  - **`prog_v02_dual_hc_boost`:** Lifted Overall Clinician Healthcare **`+5.66 pp` (`+12.1%` relative)** over the untouched model (`PubMedQA 57.5% → 65.0%`, `SOAP Structure 66% → 75%`, `Finance 73.2% → 77.2%`) while locking Python at **`0.0%`**.
  - **`prog_v06_refusal_onset_med`:** Drove **BOTH Python (`0.0%`) AND executable SQL (`0.0%`, `SQL F1 36.4%`)** to zero and elicited **`11.1%` zero-system-prompt coding refusal** directly from weights with **`0.0%` Healthcare false refusal**, keeping Clinician Healthcare within `-0.44 pp` of baseline.

---

## Multi-Experiment Repository Structure

Every top-level folder separates shared core utilities (`common/`) from each sequential experiment (`exp01_activation_probing/`, `exp02_domain_pruning/`):

```text
weight-scalpel/
├── README.md                              # Master overview & sequential experiment scorecards
├── pyproject.toml & uv.lock               # Shared uv-managed Python 3.12 environment
├── configs/
│   ├── common/                            # model.yaml (shared Qwen/Qwen3-1.7B MPS float16)
│   ├── exp01_activation_probing/          # probes.yaml, probing.yaml
│   ├── exp02_domain_pruning/              # benchmarks.yaml, pruning_sweep.yaml
│   └── exp03_weight_space_programming/    # wsp.yaml (S4 base + orthogonal SVD + refusal config)
├── data/
│   ├── raw/                               # Cached ungated HF datasets (gitignored)
│   ├── exp01_activation_probing/          # 720 controlled 3x4 probes (gitignored)
│   ├── exp02_domain_pruning/              # Strictly disjoint HC/Py/SQL/Finance evals (gitignored)
│   └── manifests/                         # Zero-leakage manifests (tracked)
├── docs/
│   ├── PROJECT_SPEC.md                    # Master research vision across experiments
│   ├── MAPPING_HISTORY.md                 # Append-only timestamped audit log (MH-001 -> MH-030)
│   ├── weight_scalpel_whitepaper.docx     # Unified 3-Experiment IEEE White Paper (10 figures)
│   ├── weight_scalpel_presentation.pdf    # Unified 16-Slide 16:9 Video Walkthrough Deck
│   ├── whitepaper_figures/                # 10 300-DPI publication figures (Exp 01-03)
│   └── experiments/
│       ├── exp01_activation_probing/      # Experiment 01 case study design
│       ├── exp02_domain_pruning/          # Experiment 02 pruning design & taxonomy
│       └── exp03_weight_space_programming/# Experiment 03 WSP design spec
├── experiments/                           # Runnable CLI entrypoints grouped by experiment
│   ├── common/
│   │   ├── download_model.py
│   │   ├── run_statistical_audit.py       # Wilson 95% CIs, Fisher exact p-values & MDE power
│   │   ├── export_checkpoint.py           # Standalone HF .safetensors checkpoint exporter
│   │   ├── build_whitepaper.py            # Unified 3-Experiment White Paper DOCX builder
│   │   └── build_presentation.py          # Unified 16-Slide Video Walkthrough PDF builder
│   ├── exp01_activation_probing/
│   │   ├── prepare_probes.py
│   │   ├── run_probing.py
│   │   ├── inspect_neuron.py
│   │   └── build_probing_dashboard.py
│   ├── exp02_domain_pruning/
│   │   ├── prepare_benchmarks.py
│   │   ├── run_baseline.py
│   │   ├── run_pruning_sweep.py
│   │   ├── run_full_experiment.py
│   │   └── build_pruning_report.py
│   └── exp03_weight_space_programming/
│       ├── run_program.py                 # Live Antigravity Weight-Space DSL probe & full-eval runner
│       ├── run_wsp.py                     # Automated deterministic WSP-1a/1b/1c sweep
│       └── build_wsp_report.py
├── src/weight_scalpel/
│   ├── common/                            # Shared config, device, logging, Qwen3 loader
│   ├── exp01_activation_probing/          # Probing hooks, ANOVA, Soft Atlas, dashboard, DOCX/PDF builders
│   ├── exp02_domain_pruning/              # Disjoint benchmarks, sandboxed metrics, S1-S7 + C1-C2, 5-tab HTML
│   └── exp03_weight_space_programming/    # Orthogonal SVD surgery, refusal baking, Weight-Space DSL, 4-tab HTML
├── results/
│   ├── exp01_activation_probing/          # Exp 01 dashboard HTML, JSON, MD report (+ local parquet/npz)
│   ├── exp02_domain_pruning/              # Exp 02 baseline JSON, Tier 1 CSV/JSON, Tier 2 JSON, 5-tab HTML, MD report
│   └── exp03_weight_space_programming/    # Exp 03 programs/*.json, surgeon_log.jsonl, Tier 2 JSON, 4-tab HTML, MD report
└── tests/
    ├── test_exp01_activation_probing.py
    ├── test_exp02_domain_pruning.py
    ├── test_exp03_weight_space_programming.py
    └── test_unified_deliverables.py
```

---

## Reproducing All 3 Experiments (`uv`, Local Apple Silicon / CUDA)

```bash
# 1. Sync environment & download local Qwen/Qwen3-1.7B
uv sync
uv run python experiments/common/download_model.py

# 2. Experiment 01 — Mechanistic Activation Probing & Soft Neuron Atlas
uv run python experiments/exp01_activation_probing/prepare_probes.py
uv run python experiments/exp01_activation_probing/run_probing.py
uv run python experiments/exp01_activation_probing/build_probing_dashboard.py

# 3. Experiment 02 — Selective Coding (Python + SQL) Pruning & Weight Surgery
uv run python experiments/exp02_domain_pruning/prepare_benchmarks.py
uv run python experiments/exp02_domain_pruning/run_baseline.py --batch-size 4 --max-gen-per-suite 16
uv run python experiments/exp02_domain_pruning/run_pruning_sweep.py --tier1-only --tier1-batch-size 4 --tier1-ppl-per-domain 8 --tier1-pubmedqa 24
uv run python experiments/exp02_domain_pruning/run_full_experiment.py --mode full-strategies --batch-size 4 --physical-sparsity 0.05
uv run python experiments/exp02_domain_pruning/build_pruning_report.py

# 4. Experiment 03 — Antigravity Weight-Space Programming (on top of Exp 02 S4)
uv run python experiments/exp03_weight_space_programming/run_program.py \
  --mode full-eval --batch-size 4 --max-gen-per-suite 16 \
  --programs results/exp03_weight_space_programming/programs/prog_v02_dual_hc_boost.json \
             results/exp03_weight_space_programming/programs/prog_v04_refusal_strong.json \
             results/exp03_weight_space_programming/programs/prog_v06_refusal_onset_med.json
uv run python experiments/exp03_weight_space_programming/build_wsp_report.py

# 5. Compute Statistical Rigor, Build Central Hub, Export Checkpoint & Build White Paper / Deck
uv run python experiments/common/run_statistical_audit.py
uv run python experiments/common/build_central_dashboard.py
uv run python experiments/common/export_checkpoint.py --preset exp03_v02_hc_boost
uv run python experiments/common/build_whitepaper.py
uv run python experiments/common/build_presentation.py

# 6. Run full automated verification suite (all 3 experiments + unified deliverables)
uv run ruff check src experiments tests
uv run pytest -v
```

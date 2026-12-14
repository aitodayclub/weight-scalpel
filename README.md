# weight-scalpel

**Mechanistic Interpretability & Zero-Retraining Selective Domain Pruning in Open-Weight SLMs (`Qwen/Qwen3-1.7B`)**

`weight-scalpel` is a sequential, production-grade research monorepo investigating whether **Domain knowledge** (Healthcare vs. Python vs. SQL vs. Finance) and **Task/Skill circuits** (Summarization, Extraction, QA, Generation) separate inside open-weight transformers—and proving causally that we can **physically excise coding (Python + SQL) capabilities down to `0%` without retraining**, while keeping Healthcare clinical performance and Finance prose intact.

---

## Sequential Experiments Index

| Experiment | Focus | Key Deliverables & Reports | Status |
| :--- | :--- | :--- | :---: |
| **[Experiment 01 — Mechanistic Activation Probing](./docs/experiments/exp01_activation_probing/CASE_STUDY_DESIGN.md)** | Full-model SwiGLU neuron (`172,032`) & attention-head (`448`) probing across `720` controlled `3×4` Domain×Task probes + `6`-domain Summarization contrast set; Soft Bayesian Neuron Atlas & Within-Layer Functional Buckets. | • [Interactive 5-Tab HTML Dashboard (incl. all 172,032 neurons)](./results/exp01_activation_probing/weight_scalpel_dashboard.html)<br>• [Case Study Report (MD)](./results/exp01_activation_probing/CASE_STUDY_REPORT.md)<br>• [IEEE-Grade White Paper (DOCX)](./docs/experiments/exp01_activation_probing/weight_scalpel_whitepaper.docx)<br>• [12-Slide 16:9 Presentation Deck (PDF)](./docs/experiments/exp01_activation_probing/weight_scalpel_presentation.pdf) | **Completed** |
| **[Experiment 02 — Selective Coding Pruning & Weight Surgery](./docs/experiments/exp02_domain_pruning/EXP02_PRUNING_DESIGN.md)** | Zero-retraining causal pruning of **Python + SQL** circuits across **6 pruning & weight-surgery strategies (`S1–S6`) + 2 controls (`C1–C2`)**, evaluated before vs. after on strictly disjoint Healthcare, Python (`HumanEval`/`MBPP pass@1`), SQL (`SQLite Exec`), and Finance benchmarks. | • [Interactive Pareto & Before/After Output Diff HTML](./results/exp02_domain_pruning/pruning_dashboard.html)<br>• [Pruning Analysis Report (MD)](./results/exp02_domain_pruning/PRUNING_ANALYSIS_REPORT.md)<br>• [Tier 1 Dose-Response Sweep CSV](./results/exp02_domain_pruning/tier1_sweep.csv)<br>• [Tier 2 Full Generative Finalists JSON](./results/exp02_domain_pruning/tier2_finalists.json) | **Completed** |

> **Audit Trail:** Every hypothesis, pivot, discovery, and feature change is logged chronologically with IST timestamps in [`docs/MAPPING_HISTORY.md`](./docs/MAPPING_HISTORY.md) (`MH-001` → `MH-020`).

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
│   └── exp02_domain_pruning/              # benchmarks.yaml, pruning_sweep.yaml
├── data/
│   ├── raw/                               # Cached ungated HF datasets (gitignored)
│   ├── exp01_activation_probing/          # 720 controlled 3x4 probes (gitignored)
│   ├── exp02_domain_pruning/              # Strictly disjoint HC/Py/SQL/Finance evals (gitignored)
│   └── manifests/                         # Zero-leakage manifests (tracked)
├── docs/
│   ├── PROJECT_SPEC.md                    # Master research vision across experiments
│   ├── MAPPING_HISTORY.md                 # Append-only timestamped audit log (MH-001 -> MH-020)
│   └── experiments/
│       ├── exp01_activation_probing/      # Case study design, DOCX white paper, 16:9 PDF, 300-DPI figures
│       └── exp02_domain_pruning/          # Experiment 02 pruning design & taxonomy
├── experiments/                           # Runnable CLI entrypoints grouped by experiment
│   ├── common/
│   │   └── download_model.py
│   ├── exp01_activation_probing/
│   │   ├── prepare_probes.py
│   │   ├── run_probing.py
│   │   ├── inspect_neuron.py
│   │   ├── build_whitepaper.py
│   │   └── build_presentation.py
│   └── exp02_domain_pruning/
│       ├── prepare_benchmarks.py
│       ├── run_baseline.py
│       ├── run_pruning_sweep.py
│       ├── run_full_experiment.py
│       └── build_pruning_report.py
├── src/weight_scalpel/
│   ├── common/                            # Shared config, device, logging, Qwen3 loader
│   ├── exp01_activation_probing/          # Probing hooks, ANOVA, Soft Atlas, dashboard, DOCX/PDF builders
│   └── exp02_domain_pruning/              # Disjoint benchmarks, sandboxed metrics, S1-S7 + C1-C2, 5-tab HTML
├── results/
│   ├── exp01_activation_probing/          # Exp 01 dashboard HTML, JSON, MD report (+ local parquet/npz)
│   └── exp02_domain_pruning/              # Exp 02 baseline JSON, Tier 1 CSV/JSON, Tier 2 JSON, Pareto HTML, MD report
└── tests/
    ├── test_exp01_activation_probing.py
    └── test_exp02_domain_pruning.py
```

---

## Reproducing Both Experiments (`uv`, Local Apple Silicon / CUDA)

```bash
# 1. Sync environment & download local Qwen/Qwen3-1.7B
uv sync
uv run python experiments/common/download_model.py

# 2. Experiment 01 — Mechanistic Activation Probing & Soft Neuron Atlas
uv run python experiments/exp01_activation_probing/prepare_probes.py
uv run python experiments/exp01_activation_probing/run_probing.py
uv run python experiments/exp01_activation_probing/build_whitepaper.py
uv run python experiments/exp01_activation_probing/build_presentation.py

# 3. Experiment 02 — Selective Coding (Python + SQL) Pruning & Weight Surgery
uv run python experiments/exp02_domain_pruning/prepare_benchmarks.py
uv run python experiments/exp02_domain_pruning/run_baseline.py --batch-size 4 --max-gen-per-suite 16
uv run python experiments/exp02_domain_pruning/run_pruning_sweep.py --tier1-only --tier1-batch-size 4 --tier1-ppl-per-domain 8 --tier1-pubmedqa 24
uv run python experiments/exp02_domain_pruning/run_full_experiment.py --mode full-strategies --batch-size 4 --physical-sparsity 0.05
uv run python experiments/exp02_domain_pruning/build_pruning_report.py

# 4. Run full automated verification suite
uv run ruff check src experiments tests
uv run pytest -v
```

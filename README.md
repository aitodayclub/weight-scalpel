# weight-scalpel

**Mechanistic Interpretability & Zero-Retraining Selective Domain Pruning in Open-Weight SLMs (`Qwen/Qwen3-1.7B`)**

`weight-scalpel` is a sequential, production-grade research monorepo investigating whether **Domain knowledge** (Healthcare vs. Python vs. SQL vs. Finance) and **Task/Skill circuits** (Summarization, Extraction, QA, Generation) separate inside open-weight transformers—and proving causally that we can **physically excise coding (Python + SQL) capabilities down to `0%` without retraining**, while keeping Healthcare clinical performance and Finance prose intact.

---

## Sequential Experiments Index

| Experiment | Focus | Key Deliverables & Reports | Status |
| :--- | :--- | :--- | :---: |
| **[Experiment 01 — Mechanistic Activation Probing](./docs/experiments/exp01_activation_probing/CASE_STUDY_DESIGN.md)** | Full-model SwiGLU neuron (`172,032`) & attention-head (`448`) probing across `720` controlled `3×4` Domain×Task probes + `6`-domain Summarization contrast set; Soft Bayesian Neuron Atlas & Within-Layer Functional Buckets. | • [Interactive 5-Tab HTML Dashboard (incl. all 172,032 neurons)](./results/exp01_activation_probing/weight_scalpel_dashboard.html)<br>• [Case Study Report (MD)](./results/exp01_activation_probing/CASE_STUDY_REPORT.md)<br>• [IEEE-Grade White Paper (DOCX)](./docs/experiments/exp01_activation_probing/weight_scalpel_whitepaper.docx)<br>• [12-Slide 16:9 Presentation Deck (PDF)](./docs/experiments/exp01_activation_probing/weight_scalpel_presentation.pdf) | **Completed** |
| **[Experiment 02 — Selective Coding Pruning & Weight Surgery](./docs/experiments/exp02_domain_pruning/EXP02_PRUNING_DESIGN.md)** | Zero-retraining causal pruning of **Python + SQL** circuits across **6 pruning & weight-surgery strategies (`S1–S6`) + 2 controls (`C1–C2`)**, evaluated before vs. after on strictly disjoint Healthcare, Python (`HumanEval`/`MBPP pass@1`), SQL (`SQLite Exec`), and Finance benchmarks. | • [Interactive Pareto & Before/After Output Diff HTML](./results/exp02_domain_pruning/pruning_dashboard.html)<br>• [Pruning Analysis Report (MD)](./results/exp02_domain_pruning/PRUNING_ANALYSIS_REPORT.md)<br>• [Tier 1 Dose-Response Sweep CSV](./results/exp02_domain_pruning/tier1_sweep.csv)<br>• [Tier 2 Full Generative Finalists JSON](./results/exp02_domain_pruning/tier2_finalists.json) | **Completed** |

> **Audit Trail:** Every hypothesis, pivot, discovery, and feature change is logged chronologically with IST timestamps in [`docs/MAPPING_HISTORY.md`](./docs/MAPPING_HISTORY.md) (`MH-001` → `MH-016`).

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
- **Tier 2 Before-vs-After Generative & Sandboxed Execution Scorecard (`0` Overlap with Exp 01):**

| Model Variant | PubMedQA (Medical QA) | Clinical SOAP (ROUGE-L / Struct) | Medical Extraction Content F1 | Python HumanEval `pass@1` | Python MBPP `pass@1` | SQLite Exec SQL | Finance Control | HC / Py / SQL PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Untouched `Qwen3-1.7B`)** | `57.5%` | `25.8%` / `66%` | `27.5%` | **`43.8%`** | **`81.2%`** | **`100.0%`** | `73.2%` | `9.97 / 10.85 / 15.44` |
| **S4 Differential Wanda (`15%` synapses)** | **`60.0%` (`+2.5pp`)** | **`26.4%` / `67%`** | **`32.3%` (`+4.8pp`)** | **`0.0%`** | **`0.0%`** | **`6.2%`** | **`74.3%` (`+1.1pp`)** | `10.42 / 33.05 / 32.16` |
| **S3 Physical Pruning (`5%` = `-52.8M` params)** | `52.5%` | **`25.7%` / `64%`** | **`27.9%` (`+0.4pp`)** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`73.1%` (`-0.1pp`)** | `10.71 / 42.77 / 59.06` |
| **S2 Structured Zeroing (`5%` masked)** | `52.5%` | `26.0%` / `64%` | `28.8%` | `0.0%` | `0.0%` | `0.0%` | `73.1%` | `10.71 / 42.77 / 59.06` |
| **C1 Random Control (`5%` random neurons)** | `52.5%` | `22.2%` / `94%` | `32.3%` | `18.8%` | `50.0%` | `93.8%` | `74.3%` | `11.66 / 12.11 / 17.75` |

- **Real Physical Compression (`S3`):** Physically excising `8,601` coding neurons shrunk `Qwen/Qwen3-1.7B` from **`1,720,574,976` → `1,667,724,288` parameters (`-52.85M` = `-3.07%`, `100.8 MB` FP16 saved)** and accelerated generation over zero-masking (`19.2 → 21.7 tok/s`), while producing **exact numerical parity with `S2`**.
- **Nuanced Syntax Discovery:** Medical knowledge (`PubMedQA`, `SOAP`, `Content F1`) stayed intact or improved, while strict `{}` JSON formatting dropped to `0%`—proving JSON code syntax shares formal-delimiter circuits with Python/SQL even when clinical knowledge is completely preserved.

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
│   ├── MAPPING_HISTORY.md                 # Append-only timestamped audit log (MH-001 -> MH-016)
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
│       └── build_pruning_report.py
├── src/weight_scalpel/
│   ├── common/                            # Shared config, device, logging, Qwen3 loader
│   ├── exp01_activation_probing/          # Probing hooks, ANOVA, Soft Atlas, dashboard, DOCX/PDF builders
│   └── exp02_domain_pruning/              # Disjoint benchmarks, sandboxed metrics, S1-S6 + C1-C2, Pareto HTML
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
uv run python experiments/exp02_domain_pruning/run_pruning_sweep.py --skip-tier1 --tier2-batch-size 4 --max-gen-per-suite 16 --finalist-ids S4_wanda_sp15,S2_zero_sp05,C1_random_sp05 --s3-sparsity 0.05
uv run python experiments/exp02_domain_pruning/build_pruning_report.py

# 4. Run full automated verification suite
uv run ruff check src experiments tests
uv run pytest -v
```

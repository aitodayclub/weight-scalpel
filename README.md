# weight-scalpel

> **Stage 1 — Mechanistic Activation Investigation for Open-Weight SLMs**

`weight-scalpel` investigates **how open-weight Small Language Models (SLMs) internally separate Domain knowledge from Task/Skill computation**, laying the empirical foundation for **Selective Capability Unlearning** (building a healthcare-centric SLM with non-medical coding capabilities suppressed), **Domain-Aware Pruning**, **Targeted Distillation**, and **Weight-Space Programming**.

---

## Key Empirical Verdict (`Qwen/Qwen3-1.7B`, `172,032` MLP Neurons, `448` Heads)

We decisively reject the uniform-firing null hypothesis (**70×–75×** above chance control) and uncover a crisp **Double Dissociation**:

| Metric (Top 5% Relative Z-Scored Neurons) | Reading Prompt (`content_mean`) | Answering Boundary (`decision_last3`) | Takeaway |
| :--- | :---: | :---: | :--- |
| **Same Domain, Different Task** *(HC / Py / SQL)* | **13.53%** | 0.89% | **Domain dominates while reading** (`75×` control) |
| **Same Task, Different Domain** *(3 Domains)* | 3.61% | **7.74%** | **Task/Skill flips to dominate while answering** (`70×` control) |
| **Same Task: Summarization** *(6 Domains: HC, Py, SQL, Fin, Retail, Shak.)* | 7.69% | **19.06%** | Shared cross-domain Summarization circuit |
| **Different Domain, Different Task** *(Control)* | 0.18% | 0.11% | Near-zero baseline after removing ~55% housekeeping neurons |

- **Python-Exclusive Neurons:** `13,745` (`7.99%` of MLP), peaking in **middle-late layers `L15–L18`** (carrying **`<0.6%`** of Healthcare's selective residual energy).
- **Shared Task/Skill Neurons:** `26,692` (`15.52%`), peaking in **early-middle layers `L5–L13`** — must be protected during unlearning or pruning.
- **Within-Layer Soft Functional Buckets (`28 × 12 = 336` single-layer buckets):** **`17.5×` sharper Domain purity** and **`35.8×` sharper Task purity** than naive adjacent-index neuron slicing.

---

## Reviewer Guide & Research Artifacts

| Artifact | Purpose | Path |
| :--- | :--- | :--- |
| **IEEE-Grade White Paper (`.docx`)** | Full paper with hypotheses/verdicts tables, 6 300-DPI figures, live Input→Firing→Output traces, and future-applications bridge | [`docs/weight_scalpel_whitepaper.docx`](docs/weight_scalpel_whitepaper.docx) |
| **16:9 Presentation Deck (`.pdf`)** | 12-slide widescreen storytelling deck ready for video walkthroughs and briefings | [`docs/weight_scalpel_presentation.pdf`](docs/weight_scalpel_presentation.pdf) |
| **Interactive HTML Visual Guide** | 5-tab browser app: Live SwiGLU X-Ray, Side-by-Side Comparator, Masked Heatmaps, ANOVA Atlas & **172,032-Neuron Color Grid** | [`results/activations/weight_scalpel_dashboard.html`](results/activations/weight_scalpel_dashboard.html) |
| **Case Study Summary & JSON Metrics** | Concise empirical report + full machine-readable metrics JSON | [`results/activations/CASE_STUDY_REPORT.md`](results/activations/CASE_STUDY_REPORT.md) · [`probing_report.json`](results/activations/probing_report.json) |
| **Project Spec & Case Study Design** | Formal research design, M1 hardware profile, and statistical probing protocol | [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md) · [`docs/CASE_STUDY_DESIGN.md`](docs/CASE_STUDY_DESIGN.md) |
| **Timestamped Audit & Mapping History** | Complete append-only log (`MH-001` → `MH-011`) of every requirement, pivot, and decision | [`docs/MAPPING_HISTORY.md`](docs/MAPPING_HISTORY.md) |

---

## Sequential Research Stack
- **Stage 1 (`weight-scalpel` — this repo):** Mechanistic activation probing, relative overlap scoring, 2-Way ANOVA, 172k per-neuron soft classification atlas, interactive HTML visualization, white paper, and slide deck.
- **Stage 2 (`../28_SLM_Unlearn` — downstream workspace):** Selective capability unlearning (Retraining & Weight-Space Programming) consuming Stage 1's exported `neuron_masks.npz` and `neuron_soft_atlas.parquet`.

---

## Quickstart & Reproducibility (`uv`)

```bash
# 1. Sync Python 3.12 environment & editable package
uv sync

# 2. Download Qwen/Qwen3-1.7B locally into models/Qwen3-1.7B/
uv run python scripts/download_model.py

# 3. Build the 720 (3x4) Domain x Task probe suite (ungated Hugging Face datasets)
uv run python scripts/prepare_probes.py

# 4. Run full mechanistic probing, 172k soft atlas & HTML dashboard (or --from-cache in ~15s)
uv run python scripts/run_probing.py

# 5. Query any exact layer/neuron or within-layer soft buckets from CLI
uv run python scripts/inspect_neuron.py --layer 21 --neuron 665
uv run python scripts/inspect_neuron.py --layer 17 --buckets

# 6. Regenerate the IEEE white paper DOCX & 12-slide 16:9 PDF deck
uv run python scripts/build_whitepaper.py
uv run python scripts/build_presentation.py

# 7. Run automated verification & probability-invariant tests (5/5 passing)
uv run pytest
```

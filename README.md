# weight-scalpel

> **Selective Capability Unlearning via Activation-Guided Weight Intervention (`slm-unlearn`)**

Research and engineering workspace for **Selective Capability Unlearning** on open-weight Small Language Models (SLMs): preserving **Healthcare / Clinical** capabilities (medical information extraction, clinical summarization, patient-note QA & inference) while selectively degrading **Programming** capabilities (Python & SQL) via activation-guided weight interventions.

## Active Case Study
- **Model:** [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (stored locally in `models/Qwen3-1.7B/`, running in `bfloat16`/`float16` on Apple M1 16 GB MPS, with `enable_thinking=False` for controlled probing).
- **Phase 1 Focus:** Disentangling **Domain-Specific Neurons** (Healthcare vs. Python vs. SQL) from **Shared Task/Skill Neurons** (Summarization, Extraction, QA/Inference, Generation) before any weight surgery.

## Documentation (`docs/`)
- [Project Specification](docs/PROJECT_SPEC.md) — Formal scope, hypotheses (H1–H3), unlearning tracks, metrics, and agent operating rules.
- [Case Study Design](docs/CASE_STUDY_DESIGN.md) — Hardware profile, model evaluation, 2-layer dataset architecture, and Phase 1 statistical probing protocol.
- [Mapping History](docs/MAPPING_HISTORY.md) — Append-only, timestamped log of every feature request and architectural change.

## Repository Layout

```text
27_SLM/
├── configs/                # YAML configs (model, datasets, probing)
├── docs/                   # Living specs, case study design & mapping history
├── models/                 # Locally downloaded open-weight model snapshots
├── data/
│   ├── raw/                # Local cached Hugging Face datasets
│   ├── processed/
│   │   ├── probes/         # Layer 1: length- & template-matched 3x4 Domain x Task JSONL
│   │   └── benchmarks/     # Layer 2: strictly disjoint Retain & Forget test benchmarks
│   └── manifests/          # Dataset build manifests, split counts & leakage checks
├── scripts/                # Reproducible CLI entrypoints (download model, build datasets)
├── src/slm_unlearn/        # Installable Python package (config, data, models, probing, eval, unlearning)
├── tests/                  # Automated verification & smoke tests
├── notebooks/              # Exploratory visualizations
└── results/                # Baselines, activation reports, unlearning artifacts
```

## Quickstart (`uv`)

```bash
# 1. Sync environment & editable package
uv sync

# 2. Download Qwen/Qwen3-1.7B locally into models/Qwen3-1.7B
uv run python scripts/download_model.py

# 3. Download raw datasets & build matched Layer 1 probes + Layer 2 benchmarks
uv run python scripts/prepare_datasets.py

# 4. Run end-to-end verification tests
uv run pytest
```

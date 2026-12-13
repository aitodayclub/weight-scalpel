# weight-scalpel

> **Stage 1 — Mechanistic Activation Investigation for Open-Weight SLMs**

`weight-scalpel` investigates **how open-weight language models organize knowledge vs. skills internally**:
- When a model answers questions from **different domains** (e.g., Healthcare, Python, SQL, Finance, Retail Operations, Shakespeare) performing the **same task** (e.g., *Summarization*), what percentage of activated neurons overlap?
- When a model performs **different tasks** (Summarization, Information Extraction, QA/Inference, Generation) inside the **same domain** (e.g., *Healthcare*), what percentage of activated neurons overlap?
- Across all **28 transformer layers**, **172,032 SwiGLU MLP neurons**, and **448 attention heads** of [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B), which exact neurons and matrix-multiplication columns (`W_gate`, `W_up`, `W_down`) fire for each question, and how cleanly do **Domain-Specific Circuits** separate from **Shared Task/Skill Circuits**?

> **Sequential Research Stack:**
> - **Stage 1 (`weight-scalpel` — this repo):** Mechanistic activation probing, relative overlap scoring, 2-way ANOVA neuron attribution, SwiGLU matrix-multiplication tracing, and interactive HTML visualization. Exports ranked neuron maps (`results/activations/neuron_masks.npz`).
> - **Stage 2 (`../28_SLM_Unlearn` — separate downstream workspace):** Selective capability unlearning (retraining & weight-space programming) built on top of Stage 1's activation findings.

## Documentation (`docs/`)
- [Project Specification](docs/PROJECT_SPEC.md) — Research questions, Domain × Task hypotheses (H1–H3), overlap methodology, and agent rules.
- [Case Study Design](docs/CASE_STUDY_DESIGN.md) — M1 MacBook Air hardware profile, `Qwen/Qwen3-1.7B` selection, factorial probe architecture, and statistical protocol.
- [Mapping History](docs/MAPPING_HISTORY.md) — Append-only, timestamped log of every feature request and architectural pivot.

## Repository Layout

```text
weight-scalpel/
├── configs/
│   ├── model.yaml                  # Qwen/Qwen3-1.7B local path, MPS dtype, enable_thinking=false
│   ├── probes.yaml                 # 3x4 Domain x Task probes + 6-Domain Summarization contrast
│   └── probing.yaml                # Hook targets, token windows, top-k overlap & ANOVA config
├── docs/                           # Living specs, case study design & mapping history
├── models/                         # Locally downloaded open-weight model snapshots (gitignored)
├── data/
│   ├── raw/                        # Cached Hugging Face source datasets (gitignored)
│   ├── processed/probes/           # Matched 720 (3x4) + 60 (6-Domain) probing JSONL suites
│   └── manifests/                  # Probe build manifest & token-length telemetry
├── scripts/
│   ├── download_model.py           # Reproducible local download & MPS verification
│   ├── prepare_probes.py           # Reproducible probe suite builder
│   └── run_probing.py              # Full activation probing + interactive HTML dashboard builder
├── src/weight_scalpel/             # Installable Python package (config, data, models, probing, utils)
├── tests/                          # Automated verification suite
└── results/activations/            # Interactive HTML dashboard, ANOVA JSON, & neuron_masks.npz
```

## Quickstart (`uv`)

```bash
# 1. Sync environment & editable package
uv sync

# 2. Download Qwen/Qwen3-1.7B locally into models/Qwen3-1.7B
uv run python scripts/download_model.py

# 3. Build the matched 3x4 Domain x Task & 6-Domain Summarization probe suites
uv run python scripts/prepare_probes.py

# 4. Run full activation probing & build the interactive HTML visual guide
uv run python scripts/run_probing.py

# 5. Open the interactive visual guide in your browser
open results/activations/weight_scalpel_dashboard.html

# 6. Run automated verification tests
uv run pytest
```

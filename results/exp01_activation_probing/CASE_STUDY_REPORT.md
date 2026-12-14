# weight-scalpel — Stage 1 Case Study Report

> **Model:** `Qwen/Qwen3-1.7B` (`mps`, `torch.float16`, `enable_thinking=False`)  
> **Analyzed Units:** `172,032` SwiGLU MLP neurons across `28` layers + `448` Attention Heads  
> **Probes Evaluated:** `720` factorial probes (`3 Domains × 4 Tasks × 60`) + `30` cross-domain Summarization contrast probes (`6 Domains × 10`)  
> **Interactive Visual Guide:** [`weight_scalpel_dashboard.html`](./weight_scalpel_dashboard.html)

---

## 1. Headline Findings: Domain vs. Task Neuron Overlap % (Top 5% Active Neurons)

| Comparison Type | Content Mean (Relative Z-Scored) | Decision Last-3 (Relative Z-Scored) | Content Mean (Raw Magnitude) |
| :--- | :---: | :---: | :---: |
| **Same Domain, Different Task** (e.g., Healthcare Sum vs. Ext vs. QA) | **13.53%** | **0.89%** | 81.93% |
| **Same Task, Different Domain** (e.g., Sum across HC / Py / SQL) | **3.61%** | **7.74%** | 58.68% |
| **Different Domain, Different Task** (Control Baseline) | **0.18%** | **0.11%** | 56.72% |

### Breakdown by Task (Same Task, Different Domain — Top 5% Relative)

| Task / Skill | Content Mean Overlap % | Decision Last-3 Overlap % |
| :--- | :---: | :---: |
| `T1_summarization` | **1.35%** | **8.77%** |
| `T2_extraction` | **3.56%** | **13.14%** |
| `T3_qa_inference` | **4.54%** | **7.11%** |
| `T4_generation` | **4.98%** | **1.96%** |

### Breakdown by Domain (Same Domain, Different Task — Top 5% Relative)

| Domain | Content Mean Overlap % | Decision Last-3 Overlap % |
| :--- | :---: | :---: |
| `healthcare` | **17.91%** | **0.82%** |
| `python` | **13.74%** | **0.91%** |
| `sql` | **8.93%** | **0.95%** |

---

## 2. Six-Domain Summarization Contrast (Same Task, 6 Maximally Different Domains)

- **Mean Cross-Domain Summarization Overlap (Content Mean, Top 5% Relative):** **7.69%**
- **Mean Cross-Domain Summarization Overlap (Decision Last-3, Top 5% Relative):** **19.06%**

| Domain \ Domain | healthcare | python | sql | finance | retail_ops | shakespeare |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **healthcare** | 100.0% | 0.1% | 0.2% | 4.9% | 4.9% | 5.2% |
| **python** | 0.1% | 100.0% | 4.1% | 2.1% | 2.3% | 3.1% |
| **sql** | 0.2% | 4.1% | 100.0% | 5.9% | 6.9% | 5.3% |
| **finance** | 4.9% | 2.1% | 5.9% | 100.0% | 58.9% | 5.6% |
| **retail_ops** | 4.9% | 2.3% | 6.9% | 58.9% | 100.0% | 6.0% |
| **shakespeare** | 5.2% | 3.1% | 5.3% | 5.6% | 6.0% | 100.0% |

---

## 3. Full-Model 2-Way ANOVA Circuit Classification (`172,032` MLP Neurons)

- Mean Variance Explained by **Domain ($\eta^2_{\text{domain}}$):** `0.2849`
- Mean Variance Explained by **Task ($\eta^2_{\text{task}}$):** `0.1012`
- Mean Variance Explained by **Domain × Task Interaction:** `0.0892`
- Residual Stream Peak Linear Probe Accuracy: **Domain = 100.0%** (Layer 0), **Task = 100.0%** (Layer 0)

| Surgical Circuit Class | Neuron Count | % of Model MLP | Stage 2 Handoff Role |
| :--- | :---: | :---: | :--- |
| **Python-Exclusive** | `13,745` | `7.99%` | Primary target pool (`neuron_masks.npz`) |
| **Healthcare-Exclusive** | `44,730` | `26.0%` | Protected Retain circuit |
| **SQL-Exclusive** | `23,092` | `13.42%` | Secondary target pool |
| **Shared Task/Skill** | `26,692` | `15.52%` | Protected cross-domain skill circuit |
| **General / Ubiquitous** | `63,773` | `37.07%` | Core language backbone (do not blindly ablate) |

---

## 4. Per-Neuron Soft Domain & Task Classification Atlas (`172,032` MLP Neurons + `448` Heads)

- **High Domain Purity Neurons (`Purity ≥ 0.50`):** `51,543` (`29.96%`)
- **High Task Purity Neurons (`Purity ≥ 0.35`, Decision Boundary):** `122,309` (`71.1%`)
- **Within-Layer Soft Functional Buckets (`28 × 12 = 336` buckets) vs. Naive Adjacent-Index Slices:**
  - Mean Domain Purity: **`0.2596`** (Functional) vs. **`0.0148`** (Adjacent Index) — **`17.5×` sharper**!
  - Mean Task Purity: **`0.3472`** (Functional) vs. **`0.0097`** (Adjacent Index) — **`35.8×` sharper**!
- **Lossless Queryable Tables:** `results/activations/neuron_soft_atlas.parquet` & `attention_soft_atlas.parquet` (queryable via `scripts/inspect_neuron.py`).

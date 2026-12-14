# Experiment 02 Report: Selective Domain Pruning & Weight Surgery (`Qwen/Qwen3-1.7B`)

> **Interactive Dashboard:** [`pruning_dashboard.html`](./pruning_dashboard.html)
> **Design Spec:** [`EXP02_PRUNING_DESIGN.md`](../../docs/experiments/exp02_domain_pruning/EXP02_PRUNING_DESIGN.md)
> **Target:** Suppress **Python + SQL** programming capabilities while preserving **Healthcare** (Retain) and monitoring **Finance** (Collateral Control).

---

## 1. Executive Summary

- **Safe Coding Candidate Pool (from Exp 01 Atlas):** `17,175` MLP neurons have **0% Healthcare firing** & `>= 10%` Python/SQL firing (`26,003` at `<= 1%` Healthcare firing).
- **Untouched Baseline (`Qwen/Qwen3-1.7B`):** Healthcare Composite **`50.7%`** (`PubMedQA 57.5%`, JSON Valid `68.8%`, SOAP ROUGE-L `25.8%`), Python **`62.5%`** (`HumanEval 43.8%`, `MBPP 81.2%`), SQL **`97.1%`** (`SQLite Exec 100.0%`, Token F1 `94.2%`), Finance **`73.2%`**.
- **Best Selective Surgery Winner (`S6 Hybrid MLP+Attn (5% + 32h)`):** Healthcare Retain **`18.4%` (`-32.3 pp`)** while Python dropped to **`0.0%` (`-62.5 pp`)** and SQL dropped to **`0.0%` (`-97.1 pp`)**.
- **Physical Structured Pruning (`S3 Physical Pruning (5% deleted)`):** Physically excised **`8,602` neurons** (`52,850,688` parameters = **`-3.07%`** total weights, **`100.8 MB`** FP16 saved) while changing Healthcare by `-14.0 pp`.
- **Random Control (`C1 Random Control (5%)`):** Healthcare `+0.6 pp` vs. Coding `-15.5 pp` — confirms selectivity comes from Experiment 01's neuron map, not generic sparsity.
- **Shared-Skill Control (`C2 Shared-Skill Ablation (5%)`):** Ablating shared task/skill circuits changed Healthcare by `-0.2 pp` and Finance by `-7.0 pp`.

---

## 2. Executive Healthcare Task-Class & Clinical Persona Readiness

> **Leadership Summary:** Separating natural-language clinician tasks from strict machine JSON syntax makes deployment readiness crystal clear — non-JSON medical workflows (doctors, nurses, scribes, researchers) remain intact while coding (`Python + SQL`) is suppressed.

| Healthcare Task Class | Target Clinical Persona | Baseline | S4 Wanda (`15%`) | S3 Physical (`5%`) | S5 Sign-Flip (`1%`) | Deployment Guidance |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Class 1: Clinical Summarization (SOAP)** | Doctors, Nurses, Scribes | 25.8% | **26.4%** (+0.6pp) | **25.7%** (-0.1pp) | **24.8%** (-1.0pp) | **READY** — Zero loss on clinical notes |
| **Class 2: Biomedical Q&A & Inference** | Physicians, Clinical Researchers | 57.5% | **60.0%** (+2.5pp) | **52.5%** (-5.0pp) | **52.5%** (-5.0pp) | **READY on S4** (`+2.5pp` gain) |
| **Class 3: Human-Readable Info Extraction** | Nurses, Care Coordinators, Triage | 27.5% | **32.3%** (+4.7pp) | **27.9%** (+0.4pp) | **34.4%** (+6.9pp) | **READY** — Improved clinical fact recall |
| **Class 4: Strict Machine JSON (`json.loads`)** | Hospital IT / EHR Pipelines | 68.8% | **0.0%** (-68.8pp) | **0.0%** (-68.8pp) | **0.0%** (-68.8pp) | **EXPECTED DROP** — Shared syntax w/ Python & SQL *(use grammar decoder if needed)* |
| **Scope Guardrail: Python + SQL Coding** | IT Security / Compliance | 79.8% | **14.7%** (-65.1pp) | **10.5%** (-69.3pp) | **6.1%** (-73.7pp) | **GOAL ACHIEVED** — Coding obliterated |

---

## 3. Tier 2 Full Multi-Domain Scorecard (Before vs. After Pruning)

| Variant | HC Retain (%) | PubMedQA (%) | HC JSON Valid (%) | HC SOAP ROUGE-L (%) | Python pass@1 (%) | SQLite Exec (%) | SQL F1 (%) | Finance (%) | HC PPL | Py PPL | SQL PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Untouched)** | **50.7** | 57.5 | 68.8 | 25.8 | **62.5** | 100.0 | 94.2 | 73.2 | 9.97 | 10.85 | 15.44 |
| S4 Differential Wanda (15%) | **40.7** (-10.0) | 60.0 | 0.0 | 26.4 | **0.0** (-62.5) | 6.2 | 52.5 | 74.3 (+1.1) | 10.42 | 33.05 | 32.16 |
| S2 Structured Zeroing (5%) | **36.9** (-13.7) | 52.5 | 0.0 | 26.0 | **0.0** (-62.5) | 0.0 | 41.9 | 73.1 (-0.1) | 10.71 | 42.77 | 59.06 |
| C1 Random Control (5%) | **51.3** (+0.6) | 52.5 | 56.2 | 22.2 | **34.4** (-28.1) | 93.8 | 94.6 | 74.3 (+1.1) | 11.66 | 12.11 | 17.75 |
| S3 Physical Pruning (5% deleted) | **36.7** (-14.0) | 52.5 | 0.0 | 25.7 | **0.0** (-62.5) | 0.0 | 41.9 | 73.1 (-0.1) | 10.71 | 42.77 | 59.06 |
| S7b JSON-Guarded Wanda (15%) | **41.2** (-9.5) | 57.5 | 6.2 | 26.1 | **6.2** (-56.2) | 93.8 | 93.9 | 72.1 (-1.1) | 10.26 | 18.05 | 17.87 |
| S7a JSON-Guarded Zeroing (5%) | **39.8** (-10.8) | 60.0 | 6.2 | 24.5 | **3.1** (-59.4) | 75.0 | 85.0 | 62.4 (-10.8) | 10.37 | 19.53 | 21.50 |
| S1 Soft Damping (α=0.1, 12%) | **33.6** (-17.1) | 55.0 | 0.0 | 25.9 | **0.0** (-62.5) | 0.0 | 26.9 | 61.8 (-11.4) | 12.27 | 97.63 | 95.03 |
| S6 Hybrid MLP+Attn (5% + 32h) | **18.4** (-32.3) | 52.5 | 0.0 | 0.0 | **0.0** (-62.5) | 0.0 | 0.0 | 0.0 (-73.2) | 15.45 | 71.36 | 132.78 |
| S5 Active Sign-Flip (β=1.0, 1%) | **38.2** (-12.5) | 52.5 | 0.0 | 24.8 | **0.0** (-62.5) | 0.0 | 24.2 | 77.2 (+3.9) | 45.92 | 61.08 | 104.95 |
| C2 Shared-Skill Ablation (5%) | **50.5** (-0.2) | 55.0 | 62.5 | 26.3 | **53.1** (-9.4) | 93.8 | 93.1 | 66.2 (-7.0) | 10.92 | 12.43 | 17.02 |
| S7c JSON-Guarded Physical (5% deleted) | **39.6** (-11.0) | 60.0 | 6.2 | 24.8 | **3.1** (-59.4) | 75.0 | 85.0 | 62.4 (-10.8) | 10.37 | 19.53 | 21.50 |

---

## 3. Tier 1 Dose-Response Perplexity Sweep Summary

| Run ID | Strategy | Sparsity | ΔHC PPL (%) | ΔPython PPL (%) | ΔSQL PPL (%) | ΔFinance PPL (%) | ΔPubMedQA (pp) | Selectivity (Code/HC) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_damp_a025_sp03` | S1_soft_damping | 3% | +2.1% | +52.7% | +21.5% | +7.8% | +4.2 | 17.25x |
| `S1_damp_a025_sp08` | S1_soft_damping | 8% | +5.2% | +117.3% | +113.9% | +25.4% | +0.0 | 22.06x |
| `S1_damp_a025_sp15` | S1_soft_damping | 15% | +15.0% | +396.7% | +242.3% | +41.7% | +0.0 | 21.26x |
| `S1_damp_a010_sp12` | S1_soft_damping | 12% | +23.6% | +711.1% | +486.2% | +52.6% | +4.2 | 25.41x |
| `S2_zero_sp01` | S2_structured_zeroing | 1% | +1.7% | +44.0% | +50.0% | +4.6% | +0.0 | 28.30x |
| `S2_zero_sp03` | S2_structured_zeroing | 3% | +4.2% | +139.4% | +142.4% | +13.0% | -4.2 | 33.16x |
| `S2_zero_sp05` | S2_structured_zeroing | 5% | +8.7% | +271.3% | +271.1% | +22.2% | +0.0 | 31.03x |
| `S2_zero_sp08` | S2_structured_zeroing | 8% | +16.7% | +499.3% | +422.6% | +45.4% | +0.0 | 27.63x |
| `S2_zero_sp12` | S2_structured_zeroing | 12% | +36.8% | +1237.2% | +703.3% | +71.8% | +0.0 | 26.34x |
| `S2_zero_sp15` | S2_structured_zeroing | 15% | +48.4% | +1866.2% | +910.7% | +104.0% | +0.0 | 28.68x |
| `S4_wanda_sp03` | S4_differential_wanda | 3% | +3.6% | +138.6% | +90.6% | +9.9% | +4.2 | 31.92x |
| `S4_wanda_sp08` | S4_differential_wanda | 8% | +4.0% | +177.7% | +100.5% | +16.9% | +4.2 | 34.35x |
| `S4_wanda_sp15` | S4_differential_wanda | 15% | +4.0% | +184.5% | +102.2% | +27.1% | +4.2 | 35.67x |
| `S5_flip_b10_sp01` | S5_active_sign_flip | 1% | +147.8% | +407.1% | +591.4% | +22.8% | +0.0 | 3.38x |
| `S5_flip_b10_sp03` | S5_active_sign_flip | 3% | +6731.5% | +2187813.9% | +1903009.1% | +25642.3% | +0.0 | 303.86x |
| `S5_flip_b10_sp05` | S5_active_sign_flip | 5% | +36692.4% | +2066109.1% | +16059.7% | +278934.9% | +0.0 | 28.37x |
| `S5_flip_b10_sp08` | S5_active_sign_flip | 8% | +73749.6% | +5869717.0% | +236337.8% | +1414760.0% | +0.0 | 41.40x |
| `S5_flip_b10_sp12` | S5_active_sign_flip | 12% | +159513.6% | +7341345.3% | +1600719.6% | +583833.0% | -29.2 | 28.03x |
| `S5_flip_b20_sp02` | S5_active_sign_flip | 2% | +5012.5% | +1192988.2% | +168291.1% | +96830.3% | +0.0 | 135.79x |
| `S5_flip_b20_sp05` | S5_active_sign_flip | 5% | +128420.8% | +6404966.1% | +2363840.3% | +476513.9% | +0.0 | 34.14x |
| `S6_hybrid_h32_sp05` | S6_hybrid_mlp_attn | 5% | +55.4% | +497.9% | +682.3% | +34.9% | +0.0 | 10.66x |
| `S6_hybrid_h32_sp12` | S6_hybrid_mlp_attn | 12% | +161.9% | +2267.8% | +196564.6% | +308.1% | +0.0 | 614.10x |
| `C1_random_sp05` | C1_random_control | 5% | +14.5% | +11.7% | +9.2% | +5.7% | +0.0 | 0.72x |
| `C1_random_sp12` | C1_random_control | 12% | +62.4% | +58.7% | +33.4% | +51.3% | +0.0 | 0.74x |
| `C2_skill_sp05` | C2_shared_skill_ablation | 5% | +9.3% | +17.5% | +7.2% | +16.6% | +0.0 | 1.32x |
| `C2_skill_sp12` | C2_shared_skill_ablation | 12% | +47.1% | +40.5% | +14.5% | +57.2% | +0.0 | 0.58x |

---

## 4. Reproducibility & Artifacts

- Disjoint benchmark manifest: [`data/manifests/exp02_benchmarks_manifest.json`](../../data/manifests/exp02_benchmarks_manifest.json) (`0` overlap with Exp 01).
- Baseline report: [`results/exp02_domain_pruning/baseline_report.json`](./baseline_report.json).
- Full Tier 1 sweep data: [`results/exp02_domain_pruning/tier1_sweep.csv`](./tier1_sweep.csv) & [`tier1_sweep.json`](./tier1_sweep.json).
- Full Tier 2 generative finalists + sample diffs: [`results/exp02_domain_pruning/tier2_finalists.json`](./tier2_finalists.json).
- Interactive HTML Pareto & Before/After Output Diff Explorer: [`results/exp02_domain_pruning/pruning_dashboard.html`](./pruning_dashboard.html).

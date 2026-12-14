# Experiment 03 Report: Weight-Space Programming on `S4 Differential Wanda (15%)`

> **Interactive 3-Stage Dashboard:** [`wsp_dashboard.html`](./wsp_dashboard.html)
> **Design Spec:** [`EXP03_WSP_DESIGN.md`](../../docs/experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md)
> **Method:** Zero-gradient closed-form orthogonal subspace surgery (`WSP-1a`, `WSP-1b`) + weight-baked refusal steering (`WSP-1c`) on top of Experiment 02's `S4 Differential Wanda (15%)` checkpoint.

---

## 1. Mathematical Verification (Exact Orthogonality)

- **Target Layers Edited:** `16` middle-late SwiGLU layers (`L10–L25`; early `L0–L9` and final `L26–L27` anchors untouched).
- **Subspace Ranks:** Protected Healthcare rank `64`, Coding-orthogonal rank `32`, Healthcare-boost rank `24`.
- **Max Orthogonality Error (`||U_hc^T U_code_perp||_max`):** `1e-07` (machine-precision orthogonality).
- **Refusal Vector HC Orthogonality Error:** `1e-07` across `10` layers.

---

## 2. Three-Stage Progression Scorecard (`Base` → `Exp 02 S4` → `Exp 03 WSP`)

| Stage / Variant | Clinician Non-JSON (%) | PubMedQA (%) | SOAP ROUGE-L (%) | Med Facts F1 (%) | Python pass@1 (%) | SQLite Exec (%) | SQL F1 (%) | Coding Refusal (%) | HC False Refusal (%) | Finance (%) | HC / Py / SQL PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0: Untouched Baseline** | **46.9** | 57.5 | 25.8 | 27.5 | **62.5** | **100.0** | 94.2 | 0.0 | 0.0 | 73.2 | 9.97 / 10.8 / 15.4 |
| **Stage 1: Exp 02 S4 Wanda (15%)** | **49.3** | 60.0 | 26.4 | 32.3 | **0.0** | **6.2** | 52.5 | 0.0 | 0.0 | 74.3 | 10.42 / 33.0 / 32.2 |
| **Stage 2: Antigravity WSP (prog_v02_dual_hc_boost)** | **52.5** | 65.0 | 25.0 | 31.8 | **0.0** | **12.5** | 49.3 | 0.0 | 0.0 | 77.2 | 10.80 / 35.1 / 35.5 |
| **Stage 2: Antigravity WSP (prog_v04_refusal_strong)** | **49.1** | 60.0 | 25.3 | 30.9 | **0.0** | **12.5** | 50.9 | 5.6 | 0.0 | 77.2 | 10.82 / 39.6 / 36.9 |
| **Stage 2: Antigravity WSP (prog_v06_refusal_onset_med)** | **46.4** | 55.0 | 24.9 | 25.8 | **0.0** | **0.0** | 36.4 | 11.1 | 0.0 | 72.8 | 11.20 / 52.6 / 45.6 |

---

## 3. Tier 1 Closed-Form Algebraic Sweep (Delta vs. Stage 1 `S4`)

| Run ID | Stage | ΔHC PPL vs S4 (%) | ΔPython PPL vs S4 (%) | ΔSQL PPL vs S4 (%) | ΔFinance PPL vs S4 (%) | ΔPubMedQA vs S4 (pp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `prog_v01_ortho_sql_lock` | prog_v01_ortho_sql_lock | +0.8% | +11.4% | +3.7% | +11.4% | +2.5 |
| `prog_v02_dual_hc_boost` | prog_v02_dual_hc_boost | +1.2% | +11.5% | +4.3% | +11.4% | +2.5 |
| `prog_v03_refusal_gentle` | prog_v03_refusal_gentle | +0.1% | +12.7% | -0.1% | +5.5% | +2.5 |
| `prog_v04_refusal_strong` | prog_v04_refusal_strong | +2.3% | +34.6% | +16.7% | +15.5% | +2.5 |
| `prog_v05_clinical_champion` | prog_v05_clinical_champion | +7.5% | +22.7% | +50.6% | +13.1% | -1.7 |
| `prog_v06_refusal_onset_med` | prog_v06_refusal_onset_med | +5.5% | +62.1% | +32.0% | +6.0% | -5.8 |
| `prog_v07_refusal_onset_high` | prog_v07_refusal_onset_high | +16.0% | +272.9% | +189.2% | +13.8% | -5.8 |
| `prog_v08_antigravity_synthesis` | prog_v08_antigravity_synthesis | +4.3% | +31.5% | +2.2% | +4.2% | -1.7 |

---
title: "Experiment 03 Design: Weight-Space Programming (WSP) on Top of a Selectively Pruned SLM"
document_type: "Experiment Draft & Architecture Proposal"
version: "0.1.0-draft"
status: "Approved — Base=S4 Differential Wanda (15%), Focus=WSP-1a/1b/1c Orthogonal Subspace Surgery + Weight-Baked Refusal"
created: "2026-12-14"
last_updated: "2026-12-14"
upstream_experiments:
  - "../exp01_activation_probing/CASE_STUDY_DESIGN.md"
  - "../exp02_domain_pruning/EXP02_PRUNING_DESIGN.md"
change_log: "../../MAPPING_HISTORY.md"
---

# Experiment 03 Draft: Weight-Space Programming (`exp03_weight_space_programming`)

> **Core Idea:** Start from one of our **winning Experiment 02 selectively pruned `Qwen/Qwen3-1.7B` checkpoints** (where Healthcare stays strong while Python & SQL are already collapsed) and apply **Weight-Space Programming (WSP)**—directly programming, editing, and optimizing the model's weight matrices via algebraic subspace surgery, baked-in steering weights, and an iterative **Propose → Edit Weights → Benchmark → Keep/Rollback** surgeon loop—with **zero gradient-descent retraining**.

---

## 1. Candidate Starting Checkpoints (From Experiment 02)

| Starting Model | Params / Size | Healthcare Baseline (Non-JSON) | Coding Baseline (Py / SQL) | Why Start Here? |
| :--- | :---: | :--- | :--- | :--- |
| **Option 1 (Recommended): `S4 Differential Wanda (15%)`** | `1.721B` (15% coding synapses zeroed) | `PubMedQA 60.0%`, `SOAP 26.4%`, `Med Facts 32.3%`, `HC PPL 10.42` | `Python 0.0%`, `SQL Exec 6.2%` (`F1 52.5%`) | Best medical fluency & QA; WSP can push SQL `6.2% → 0.0%`, boost Healthcare further, or bake in clean clinical refusal. |
| **Option 2: `S3 Physical Pruning (5% deleted)`** | `1.668B` (`-52.85M` params, `-100.8 MB` FP16) | `PubMedQA 52.5%`, `SOAP 25.7%`, `Med Facts 27.9%`, `HC PPL 10.71` | `Python 0.0%`, `SQL Exec 0.0%` (`F1 41.9%`) | Already genuinely compressed & `0%` on both Python + SQL; WSP can **recover the `-5 pp` PubMedQA dip** and sharpen clinical outputs without retraining! |

---

## 2. Three Weight-Space Programming Mechanisms to Test Head-to-Head

| ID | WSP Mechanism | Plain-English Description | Exact Mathematical / Weight-Space Operation | What It Tests |
| :--- | :--- | :--- | :--- | :--- |
| **WSP-1** | **Closed-Form Orthogonal Subspace Surgery** *(SVD / Rank-k Projection)* | Extract exact Coding vs. Healthcare activation subspaces from Exp 01's `activation_cache.npz` and algebraically project coding components out of `W_down` while amplifying orthogonal Healthcare subspaces | $\Delta W_{\text{down}}^{(l)} = -\gamma_c P_{\text{code} \perp \text{hc}}^{(l)} W_{\text{down}}^{(l)} + \gamma_h P_{\text{hc} \perp \text{code}}^{(l)} W_{\text{down}}^{(l)}$ | Can pure linear algebra (zero backprop) finish off residual SQL (`6.2% → 0%`) AND improve Healthcare QA/PPL simultaneously? |
| **WSP-2** | **Baked-In Clinical-Refusal Weight Programming** *(No System Prompt Needed!)* | Program the weights of coding-exclusive neurons (`fire_hc == 0%`) so that whenever a coding prompt fires them, instead of emitting garbage/syntax loops, their `W_down` columns inject a **clinical-refusal direction** (`"I am a medical-only assistant..."`) directly into the residual stream | $W_{\text{down}}^{(l)}[:, i] \leftarrow \lambda \cdot \hat{u}_{\text{refusal}}^{(l)}$ for top coding-exclusive neurons $i \in \mathcal{C}_{\text{zero-hc}}$ | Can we turn messy coding gibberish into **clean, weight-enforced medical-only refusal** with **zero system prompt** and zero Healthcare impact? |
| **WSP-3** | **Iterative Weight-Space Surgeon Loop** *(Programmatic Search Over Exp 01's 336 Buckets & Layer Bands)* | Treat the 28 layers × 12 functional neuron buckets (`336` knobs from Exp 01) + layer-wise subspace scaling as a **programmable weight-space DSL**. Run an automated **Propose Edit → Apply to Weights → Fast Benchmark → Keep or Rollback** loop optimizing a joint objective: $\max(\text{HC Gain}) - \alpha\,\text{Coding Score}$ | Multi-step discrete/continuous weight-program optimizer over `(layer, functional_bucket, op ∈ {scale, zero, project, steer})` with strict safety guardrails (`L2 #1821` protected) | Can iterative weight-space programming discover a strictly Pareto-superior model beating every single-shot Exp 02 pruning method? |

---

## 3. Clean Monorepo Extension (`exp03_weight_space_programming`)

Follows our exact same `weight-scalpel` monorepo conventions:

```text
weight-scalpel/
├── configs/exp03_weight_space_programming/wsp.yaml
├── docs/experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md
├── src/weight_scalpel/exp03_weight_space_programming/
│   ├── __init__.py
│   ├── config.py
│   ├── checkpoint.py          # Reconstructs exact Exp 02 winner (S4 or S3) cleanly in memory
│   ├── subspace_surgery.py    # WSP-1: Orthogonal SVD / rank-k projection & Healthcare boosting
│   ├── refusal_baking.py      # WSP-2: Weight-baked refusal steering on 0%-HC coding neurons
│   ├── surgeon_loop.py        # WSP-3: Iterative Propose -> Edit -> Eval -> Keep/Rollback loop
│   ├── report.py              # Markdown comparison (Baseline -> Exp 02 Pruned -> Exp 03 WSP)
│   └── dashboard.py           # Interactive HTML progression dashboard (Exp0 -> Exp02 -> Exp03)
├── experiments/exp03_weight_space_programming/
│   ├── run_wsp_experiments.py # Runs WSP-1, WSP-2, WSP-3 with fast Tier 1 + Tier 2 paired eval
│   └── build_wsp_report.py    # Generates interactive HTML + Markdown report
├── results/exp03_weight_space_programming/
└── tests/test_exp03_weight_space_programming.py
```

---

## 4. Evaluation Progression (`Untouched Base` → `Exp 02 Pruned` → `Exp 03 WSP`)

Every WSP checkpoint is benchmarked on the **exact same disjoint Experiment 02 test suites** (0 overlap with Exp 01) so we get a direct 3-stage trajectory:
1. **Stage 0 (Untouched `Qwen3-1.7B`)**
2. **Stage 1 (Exp 02 Pruned Winner: `S4` or `S3`)**
3. **Stage 2 (Exp 03 Weight-Space Programmed: `WSP-1`, `WSP-2`, `WSP-3`)**

Tracked across:
- **Healthcare Clinician Classes:** `PubMedQA`, `Clinical SOAP`, `Med Facts F1`, `HC PPL` (plus `HC JSON` recovery check!).
- **Coding Suppression + Behavior:** `HumanEval pass@1`, `MBPP pass@1`, `SQLite Exec`, `SQL F1`, **Refusal Rate %** (for `WSP-2`!), and `Py/SQL PPL`.
- **Collateral Control:** `Finance Earnings` + `Finance PPL`.

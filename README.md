# TrustChain AI — Self-Auditing AI Decision Engine (SNH-AI-05)

**TrustChain AI** is a self-auditing loan underwriting engine that produces tamper-evident, hash-chained decision traces, detects cross-source contradictions, enforces deterministic policy gates, calibrates default probabilities from outcomes, and attributes errors using counterfactual Leave-One-Source-Out (LOSO) analysis.

---

## System Architecture

```text
Raw Loan Application
        │
        ▼
┌───────────────────────────┐
│ 1. Zero-Trust PII Shield  │ ──► Scrubs names, SSNs, emails & ground-truth keys
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│ 2. Provenance & Conflict  │ ──► Attaches doc_id + SHA-256 doc_hash; flags >20%
│    Extraction             │     discrepancies between stated & bank income
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│ 3. Evidence Graph &       │ ──► Directed NetworkX provenance graph (case-scoped IDs)
│    Deterministic Policies │     Hard rules: DTI > 50% → REJECT; Conflict/Missing → REFER
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│ 4. Bayesian Risk, Platt   │ ──► Source-normalized risk score + Platt-calibrated
│    Calibrator & SHA-256   │     P(default) & confidence → append-only audit_log.jsonl
└─────────────┬─────────────┘
              │  (Delayed Real-World Outcomes: Auto-Decided + REFER Review Queue)
              ▼
┌───────────────────────────┐
│ 5. Likelihood Feedback &  │ ──► Log-likelihood Beta(α, β) updates + online logistic
│    Counterfactual LOSO    │     recalibration + Leave-One-Source-Out attribution
└───────────────────────────┘
```

---

## Core Engineering Upgrades

* **Tamper-Evident Hash-Chained Audit Log (`core/schemas.py`, `core/audit_log.py`):** Every `DecisionTrace` computes a canonical SHA-256 `trace_hash` linked to `prev_hash` (`GENESIS` $\rightarrow$ `hash_1` $\rightarrow$ `hash_2`) and persists to an append-only `audit_log.jsonl` with chain integrity verification.
* **Document Provenance & Graph Integrity (`core/evidence.py`, `core/graph.py`):** Every `Evidence` item tracks `doc_id`, `doc_hash`, and `version`, keyed by case-scoped node IDs so cross-source `conflicts_with` edges attach directly between `ev_declared_income` and `ev_verified_income`.
* **Likelihood-Ratio Source Reliability (`core/feedback.py`):** Updates per-source `Beta(α, β)` trust parameters using log-likelihood ratios proportional to signal strength rather than binary sign matching, visibly separating reliable bureaus/bank statements from noisy self-reported income.
* **Platt-Calibrated Confidence & Probability (`core/feedback.py`, `core/engine.py`):** Fits an online logistic calibrator on observed outcomes (`repaid` vs. `defaulted`) using risk score, conflict flags, discrepancy magnitude, and missingness—storing both `p_default_predicted` and `reliability_snapshot` in every trace.
* **Counterfactual Leave-One-Source-Out (LOSO) Attribution:** When an approval or rejection proves wrong, the engine re-scores the application omitting each source in turn to measure the exact corrective risk shift and whether removing that source flips the decision.
* **Delayed `REFER` Resolution Queue (`app.py`):** Queues policy-referred applications for delayed human outcome resolution so reliability updates avoid selection bias from learning only on easy cases.

---

## 20-Seed Out-of-Sample Benchmark (`eval/run_eval.py`)

Evaluated across **20 random seeds** (`150` warmup applications + `150` out-of-sample holdout applications per seed) on **matched coverage** (identical non-REFER evaluation subset across all three systems, with delayed human resolution of warmup/test `REFER` cases):

<!-- BENCHMARK_TABLE_START -->
Run `python -m eval.run_eval` to populate the exact 20-seed benchmark table.
<!-- BENCHMARK_TABLE_END -->

![Mean Learned Source Reliability Across 20 Seeds](reliability_curves.png)

### Honest Limitations & Failure Modes
* **Sub-Threshold Inflation Before Warmup:** Income exaggerations below the `20%` policy threshold (`16%–19%`) are not caught by `NO_UNRESOLVED_MAJOR_CONFLICTS` during cold start and require ~25–40 resolved outcomes before likelihood updates down-weight `stated_income`.
* **Synthetic Independence Assumption:** In the simulator, source corruptions are generated conditionally on latent default risk; real-world underwriting can exhibit correlated fraud across employer letters and bank statements.

---

## Repository Structure

```text
TrustChain-AI/
├── app.py                   # Streamlit glass-box audit console & REFER review queue
├── requirements.txt         # Clean UTF-8 pinned dependencies
├── reliability_curves.png   # 20-seed posterior reliability trajectory chart
├── core/
│   ├── schemas.py           # Pydantic Evidence & SHA-256 DecisionTrace models
│   ├── audit_log.py         # Append-only hash-chained JSONL log & verifier
│   ├── redaction.py         # PII scrubbing & ground-truth isolation
│   ├── evidence.py          # Document hashing, signal normalization & conflict checks
│   ├── policy.py            # Deterministic compliance rules
│   ├── graph.py             # Case-scoped NetworkX provenance & conflict graph
│   ├── engine.py            # Source-normalized scoring, Platt probability & confidence
│   ├── feedback.py          # Likelihood Beta tracker, calibrator & LOSO attribution
│   └── explain.py           # Deterministic summary + optional Gemini API hook
├── data/
│   └── simulator.py         # Synthetic applicant generator with clean corruption labels
├── eval/
│   └── run_eval.py          # 20-seed matched-coverage out-of-sample benchmark
└── tests/
    └── test_trustchain.py   # PyTest verification suite (7 tests)
```

---

## Quickstart

```bash
# 1. Clone and enter the repository
git clone [https://github.com/Neelamjaahnavi/TrustChain-AI.git](https://github.com/Neelamjaahnavi/TrustChain-AI.git)
cd TrustChain-AI

# 2. Create and activate a virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated tests
pytest -v

# 5. Run the 20-seed benchmark & regenerate reliability_curves.png
python -m eval.run_eval

# 6. Launch the interactive audit dashboard
streamlit run app.py
```
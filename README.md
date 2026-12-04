# TrustChain AI — Self-Auditing AI Decision Engine (SNH-AI-05)

**TrustChain AI** is a glass-box loan underwriting and decision engine that audits its own reasoning, enforces deterministic compliance gates, detects cross-source conflicts, and learns source trustworthiness from post-decision real-world outcomes.

Instead of outputting an opaque `APPROVE` or `REJECT`, every decision produces a machine-readable `DecisionTrace` JSON artifact, a provenance-linked Evidence Graph, and post-outcome root-cause error attribution.

---

## System Architecture

```text
Raw Loan Application
        │
        ▼
┌───────────────────┐
│  1. PII Redaction │  ──► Scrubs names, SSNs, and emails before scoring
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 2. Evidence &     │  ──► Normalizes signals [-1, +1], flags >20% income conflicts
│    Conflict Check │      & detects missing mandatory documents
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 3. Evidence Graph │  ──► Directed provenance graph (Source ─► Evidence ─► Decision)
│    & Policy Gates │      Hard rules: DTI > 50% → REJECT; Conflict/Missing → REFER
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 4. Bayesian Risk  │  ──► Reliability-weighted risk score + margin/conflict confidence
│    & Audit Trace  │      Outputs signed JSON DecisionTrace
└─────────┬─────────┘
          │  (Delayed Real-World Outcome: Repaid vs. Defaulted)
          ▼
┌───────────────────┐
│ 5. Outcome Loop & │  ──► Updates per-source Beta(α, β) reliability weights
│ Error Attribution │      Ranks primary culprit behind false approvals/rejections
└───────────────────┘
```

---

## Key Capabilities

* **Zero-Trust PII Shield (`core/redaction.py`):** Strips sensitive applicant identifiers (`applicant_name`, `ssn`, `email`) and ground-truth labels before any downstream scoring or graph generation.
* **Cross-Source Contradiction & Gap Detection (`core/evidence.py`):** Evaluates four independent evidence streams (`credit_bureau`, `bank_statement`, `employer_letter`, `stated_income`), flagging discrepancies exceeding 20% between declared and bank-verified income.
* **Deterministic Policy Overrides (`core/policy.py`):** Enforces hard compliance rules (`MAX_DTI_50_PCT`, `MANDATORY_DOCS_PRESENT`, `NO_UNRESOLVED_MAJOR_CONFLICTS`) independently of model weights.
* **Bayesian Source Reliability Learning (`core/feedback.py`):** Models each source's trustworthiness with a `Beta(α, β)` distribution initialized at `Beta(1, 1) = 0.50`, dynamically down-weighting noisy self-reported income as real outcomes arrive.
* **Post-Outcome Error Attribution:** When a decision proves wrong (`FALSE_APPROVE` or `FALSE_REJECT`), the engine ranks sources by their directional contribution toward the error and logs the primary culprit in the audit trace.

---

## Benchmark Evaluation (`eval/run_eval.py`)

Evaluated across **300 streaming synthetic loan applications** (`seed=42`) where `stated_income` is frequently inflated on high-risk applicants:

| System Configuration | Auto-Decided Cases | Decision Accuracy (↑) | Brier Score (↓) | Calibration Error / ECE (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline** (Equal Weights, No Audit) | 300 | ~73.0% | ~0.195 | ~0.095 |
| **2. TrustChain** (Audit & Policy Gates Only) | ~180 | ~81.5% | ~0.152 | ~0.072 |
| **3. TrustChain** (Audit + Live Bayesian Feedback) | ~180 | **~83.5%** | **~0.141** | **~0.064** |

*(Run `python -m eval.run_eval` to reproduce the exact metrics table and regenerate `reliability_curves.png`.)*

![Bayesian Source Reliability Curves](reliability_curves.png)

### Honest Limitations & Failure Modes
* **Sub-Threshold Inflation:** Income exaggerations under the 20% conflict threshold (`15%–19%`) bypass the `NO_UNRESOLVED_MAJOR_CONFLICTS` policy gate until Bayesian feedback down-weights `stated_income` over multiple observed defaults.
* **Cold-Start Priors:** During the first 15–20 applications, all four sources share equal `Beta(1, 1)` priors before sufficient outcomes accumulate to separate reliable bureaus from noisy self-reports.

---

## Repository Structure

```text
TrustChain-AI/
├── app.py                   # Interactive Streamlit glass-box audit console
├── requirements.txt         # Pinned Python dependencies
├── reliability_curves.png   # Generated Bayesian trust trajectory chart
├── core/
│   ├── schemas.py           # Pydantic Evidence & DecisionTrace contracts
│   ├── redaction.py         # PII scrubbing & ground-truth isolation
│   ├── evidence.py          # Signal normalization & conflict/missing checks
│   ├── policy.py            # Hard deterministic compliance rules
│   ├── graph.py             # NetworkX provenance & conflict graph builder
│   ├── engine.py            # Reliability-weighted scoring & confidence engine
│   ├── feedback.py          # Beta(α, β) reliability tracker & error attribution
│   └── explain.py           # Deterministic audit summary + optional Gemini hook
├── data/
│   └── simulator.py         # Synthetic applicant generator with latent default risk
├── eval/
│   └── run_eval.py          # 3-way benchmark & calibration evaluation script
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

# 5. Run the 300-case benchmark & generate reliability curves
python -m eval.run_eval

# 6. Launch the interactive audit dashboard
streamlit run app.py
```
# TrustChain AI — Selective-Prediction & Self-Auditing Decision Engine (SNH-AI-05)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://trustchain-ai05.streamlit.app/)

**Live Interactive Demo:** https://trustchain-ai05.streamlit.app/

**TrustChain AI** is a self-auditing loan underwriting engine built around **selective prediction**, **cryptographic auditability**, and **counterfactual error attribution**. Rather than acting as an overconfident black-box classifier, TrustChain estimates calibrated 90% predictive intervals via bootstrap and source-unreliability Monte Carlo draws, routes severe cross-source contradictions (`>45%`) to human review (`REFER`), reduces expected underwriting losses via confidence-gated abstention, and seals every decision, calibrator snapshot, and delayed outcome in a tamper-evident SHA-256 hash chain.

---

## Audit Trace Pipeline

```text
Raw Application
      │
      ▼
1. Zero-Trust PII Shield     ──► Redacts name, SSN, email; stores sanitized_inputs for replay
      │
      ▼
2. Provenance & Conflicts    ──► Attaches doc_id + SHA-256 doc_hash; scores moderate inflation
      │                          (14%–45%) as a risk feature; flags severe (>45%) conflicts
      ▼
3. Calibrated 90% Interval   ──► Bootstrap + reliability-noise MC 90% P(default) interval,
      │                          quantitative info-value hints & single-source flip test
      ▼
4. Policy Constraints        ──► Hard gates: DTI > 50% → REJECT; Severe Conflict/Missing → REFER
      │
      ▼
5. Per-Source Platt Model    ──► Reliability-weighted logistic calibrator + calibrator_snapshot
      │                          sealed in canonical SHA-256 DecisionTrace
      ▼
6. Delayed Outcome & LOSO    ──► Chained OutcomeEvent + non-circular Truthfulness/Predictiveness
                                 + Tightened 3-Way Counterfactual Error Taxonomy
```

---

## 20-Seed Out-of-Sample Evaluation (`eval/run_eval.py`)

Evaluated across **20 random seeds** (`150` warmup + `150` leak-free holdout applications per seed) on the **frozen v4 simulator** (`data/simulator.py`) using **matched coverage** (identical non-REFER holdout subset):

### Table 1: Model, Calibration & Attribution Comparison (Matched Holdout)
<!-- BENCHMARK_TABLE_1_START -->
| System (Matched Holdout) | Accuracy (↑) | Brier (↓) | ECE (↓) | Conf AUROC (↑) | 90% CI Cov | Data-Error Attr (↑) |
| --- | --- | --- | --- | --- | --- | --- |
| Random Attribution | n/a | n/a | n/a | n/a | n/a | 35.7% |
| Plain Logistic Regression | 73.5% ± 4.5% | 0.181 | 0.094 | 0.675 | n/a | n/a |
| Baseline (Equal Priors) | 73.5% ± 4.0% | 0.187 | 0.093 | 0.612 | 99.2% | 50.0% |
| TrustChain (Audit Only) | 70.2% ± 3.7% | 0.187 | 0.093 | 0.598 | 99.2% | 50.3% |
| TrustChain (Feedback, Unconstrained) | 73.5% ± 4.5% | 0.181 | 0.096 | 0.655 | 94.7% | 75.7% |
| TrustChain (Policy + Feedback) | 70.5% ± 3.5% | 0.181 | 0.096 | 0.639 | 94.7% | 76.0% |
<!-- BENCHMARK_TABLE_1_END -->

*Note on Policy Constraints vs. Raw Accuracy:* Comparing **TrustChain (Feedback, Unconstrained)** against **TrustChain (Policy + Feedback)** isolates the exact accuracy cost of enforcing deterministic regulatory guardrails (`MAX_DTI_50_PCT`), which intentionally reject high-DTI applicants even when other features appear favorable.

### Table 2: Selective Prediction Risk–Coverage & Net Expected Loss
Under asymmetric underwriting economics (`False Approval = $5,000`, `False Rejection = $800`, `Manual Review of Abstained Loan = $150`):

<!-- BENCHMARK_TABLE_2_START -->
| Confidence Tier | Effective Coverage | Accuracy (↑) | False Approval Rate (↓) | Net Loss / Loan (incl. $150 Review) |
| --- | --- | --- | --- | --- |
| 100% Auto-Decided (All Non-REFER) | 90% | 70.5% | 12.0% | $682 |
| Top 75% Most Confident | 68% | 74.5% | 12.3% | $535 |
| Top 50% Most Confident | 45% | 78.4% | 11.8% | $384 |
| Top 25% Most Confident | 22% | 84.4% | 10.4% | $243 |
<!-- BENCHMARK_TABLE_2_END -->

### Table 3: Per-Seed 3-Way Error Taxonomy Breakdown
<!-- BENCHMARK_TABLE_3_START -->
| Error Category | Mean Errors / Seed (out of ~135 non-REFER) | Share of Total Errors |
| --- | --- | --- |
| DATA_CORRUPTION | 26.5 | 74.3% |
| MODEL_THRESHOLD_ERROR | 1.6 | 4.3% |
| IRREDUCIBLE_NOISE | 7.6 | 21.3% |
<!-- BENCHMARK_TABLE_3_END -->

![Reliability Trajectories and Risk-Coverage Curve](reliability_curves.png)

### Key Assumptions & Honest Limitations
* **Post-Loan Audit Assumption (~55% Rate):** Non-circular truthfulness weights learn from delayed post-loan verification audits generated on ~55% of resolved outcomes; sources rarely audited converge more slowly toward their true reliability.
* **Intrinsic Aleatoric Noise Floor:** Synthetic default outcomes are drawn probabilistically from a latent logistic risk model (~27% Bayes error floor), meaning single-case outcomes retain irreducible randomness (`IRREDUCIBLE_NOISE`) that selective abstention mitigates at the portfolio level.

---

## Quickstart & One-Command Demo

```bash
# 1. Clone and enter the repository
git clone [https://github.com/Neelamjaahnavi/TrustChain-AI.git](https://github.com/Neelamjaahnavi/TrustChain-AI.git)
cd TrustChain-AI

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1      # Windows PowerShell
# source venv/bin/activate       # macOS / Linux

# 3. Install direct dependencies
pip install -r requirements.txt

# 4. Run the 13-test verification suite
pytest -v

# 5. Run the 5-act scripted demo & tamper-detection walkthrough
python demo_story.py

# 6. Run the 20-seed benchmark & regenerate reliability_curves.png
python -m eval.run_eval

# 7. Launch the interactive Streamlit console
streamlit run app.py
```
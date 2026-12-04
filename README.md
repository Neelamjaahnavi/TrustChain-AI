# TrustChain AI — Selective-Prediction & Self-Auditing Decision Engine (SNH-AI-05)

**TrustChain AI** is a self-auditing loan underwriting engine built around **selective prediction**, **cryptographic auditability**, and **counterfactual error attribution**. Rather than acting as an overconfident black-box classifier, TrustChain estimates calibrated uncertainty intervals, routes severe cross-source contradictions to human review (`REFER`), abstains when uncertain to slash false-approval losses, and seals every decision and delayed outcome in a tamper-evident SHA-256 hash chain.

---

## Audit Trace Pipeline

```text
Raw Application
      │
      ▼
1. Zero-Trust PII Shield    ──► Redacts name, SSN, email; snapshots sanitized_inputs for replay
      │
      ▼
2. Provenance & Conflicts   ──► Attaches doc_id + SHA-256 doc_hash; scores moderate inflation
      │                         (14%–45%) as a risk feature; flags severe (>45%) conflicts
      ▼
3. Uncertainty & Sensitivity──► Computes 90% P(default) interval, info-value hints & flip test
      │
      ▼
4. Policy Constraints       ──► Hard gates: DTI > 50% → REJECT; Severe Conflict/Missing → REFER
      │
      ▼
5. Per-Source Platt Model   ──► Reliability-weighted logistic calibrator + SHA-256 DecisionTrace
      │
      ▼
6. Delayed Outcome & LOSO   ──► Chained OutcomeEvent + non-circular Truthfulness/Predictiveness
                                + 3-Way Counterfactual Error Taxonomy (Data / Threshold / Noise)
```

---

## 20-Seed Out-of-Sample Evaluation (`eval/run_eval.py`)

Evaluated across **20 random seeds** (`150` warmup + `150` leak-free holdout applications per seed) on **matched coverage**, alongside **selective prediction risk–coverage** under asymmetric underwriting costs (`False Approval = $5,000`, `False Rejection = $800`):

### Table 1: Model & Attribution Comparison (Matched Holdout)
<!-- BENCHMARK_TABLE_1_START -->
Run `python -m eval.run_eval` to populate Table 1.
<!-- BENCHMARK_TABLE_1_END -->

### Table 2: Selective Prediction Risk–Coverage & Expected Loss
<!-- BENCHMARK_TABLE_2_START -->
Run `python -m eval.run_eval` to populate Table 2.
<!-- BENCHMARK_TABLE_2_END -->

![Reliability Trajectories and Risk-Coverage Curve](reliability_curves.png)

### Honest Limitations & Failure Modes
* **Intrinsic Aleatoric Noise Floor:** Because synthetic default outcomes are drawn probabilistically from a latent logistic risk model (~27% Bayes error floor), single-case outcomes retain irreducible randomness that no feature engineering can eliminate—which is why selective abstention (`Top-50%` confidence tier) and explicit 3-way error classification (`IRREDUCIBLE_NOISE` vs. `DATA_CORRUPTION`) are essential.
* **Post-Loan Audit Coverage:** Non-circular truthfulness updates rely on delayed post-loan verification audits (~55% audit rate); sources rarely audited converge more slowly toward their true reliability.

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

# 4. Run the 11-test verification suite
pytest -v

# 5. Run the 7-act scripted demo & tamper-detection walkthrough
python demo_story.py

# 6. Run the 20-seed benchmark & regenerate reliability_curves.png
python -m eval.run_eval

# 7. Launch the interactive Streamlit console
streamlit run app.py
```
import random
from datetime import datetime, timedelta
import numpy as np


def generate_dataset(n_cases: int = 300, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    base_time = datetime(2026, 11, 1, 9, 0, 0)
    cases = []

    for i in range(n_cases):
        case_id = f"LN-{1000 + i}"
        ts = (base_time + timedelta(minutes=i * 15)).isoformat()

        # 1. Latent ground truth
        true_income = float(rng.normal(75000, 22000))
        true_income = max(28000.0, round(true_income, 2))
        true_debt = float(rng.uniform(0.12, 0.62)) * true_income
        true_dti = round(true_debt / true_income, 3)
        true_credit = int(np.clip(rng.normal(685, 75), 480, 840))
        emp_years = round(float(rng.uniform(0.5, 12.0)), 1)

        # Latent probability of default (logistic model)
        logit = (
            3.8 * (true_dti - 0.36)
            - 0.014 * (true_credit - 660)
            - 0.000012 * (true_income - 70000)
        )
        true_default_prob = float(1.0 / (1.0 + np.exp(-logit)))
        defaulted = bool(rng.random() < true_default_prob)
        true_outcome = "defaulted" if defaulted else "repaid"

        corrupt_source = None

        # 2. Source 1: credit_bureau (very reliable: ~92% accurate)
        bureau_noise = rng.normal(0, 15) if rng.random() < 0.92 else rng.normal(90, 25)
        reported_credit = int(np.clip(true_credit + bureau_noise, 450, 850))

        # 3. Source 2: bank_statement (reliable: ~88% accurate)
        if rng.random() < 0.88:
            bank_income = round(true_income * float(rng.normal(1.0, 0.03)), 2)
            bank_debt = round(true_debt * float(rng.normal(1.0, 0.04)), 2)
        else:
            bank_income = round(true_income * float(rng.uniform(1.25, 1.45)), 2)
            bank_debt = round(true_debt * 0.75, 2)
            corrupt_source = corrupt_source or "bank_statement"

        # 4. Source 3: employer_letter (medium reliability: ~72% accurate)
        if rng.random() < 0.72:
            reported_emp_years = emp_years
        else:
            reported_emp_years = round(emp_years + float(rng.uniform(2.5, 5.0)), 1)
            corrupt_source = corrupt_source or "employer_letter"

        # 5. Source 4: stated_income (noisy & frequently inflated on risky applicants)
        inflate_prob = 0.68 if defaulted else 0.22
        if rng.random() < inflate_prob:
            # Inflated by 35% to 75% (triggers >20% conflict against bank statement)
            stated_inc = round(true_income * float(rng.uniform(1.35, 1.75)), 2)
            corrupt_source = "stated_income"
        else:
            stated_inc = round(true_income * float(rng.normal(1.0, 0.05)), 2)

        # 6. Inject missing info (~12% of cases)
        id_verified = False if py_rng.random() < 0.06 else True
        if py_rng.random() < 0.07:
            bank_income = None  # Missing income proof

        cases.append({
            "case_id": case_id,
            "timestamp": ts,
            # Raw PII fields for redaction check
            "applicant_name": f"Applicant_{i} Sharma",
            "ssn": f"{py_rng.randint(100,999)}-{py_rng.randint(10,99)}-{py_rng.randint(1000,9999)}",
            "email": f"applicant{i}@example.com",
            # Observable evidence inputs
            "id_verified": id_verified,
            "sources": {
                "credit_bureau": {"credit_score": reported_credit},
                "bank_statement": {"verified_income": bank_income, "annual_debt": bank_debt},
                "employer_letter": {"employment_years": reported_emp_years},
                "stated_income": {"declared_income": stated_inc},
            },
            # Ground truth metadata (stripped before engine execution)
            "_true_outcome": true_outcome,
            "_true_default_prob": round(true_default_prob, 4),
            "_corrupt_source": corrupt_source or "stated_income",
        })

    return cases

# FROZEN SIMULATOR (v4) — Parameters locked so benchmark revisions remain strictly comparable.
# import copy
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
        true_income = max(28000.0, round(float(rng.normal(75000, 22000)), 2))
        true_debt = float(rng.uniform(0.12, 0.62)) * true_income
        true_dti = round(true_debt / true_income, 3)
        true_credit = int(np.clip(rng.normal(685, 75), 480, 840))
        emp_years = round(float(rng.uniform(0.5, 12.0)), 1)

        logit = (
            3.8 * (true_dti - 0.36)
            - 0.014 * (true_credit - 660)
            - 0.000012 * (true_income - 70000)
        )
        true_default_prob = float(1.0 / (1.0 + np.exp(-logit)))
        defaulted = bool(rng.random() < true_default_prob)
        true_outcome = "defaulted" if defaulted else "repaid"

        corrupt_sources: list[str] = []

        # 2. Source 1: credit_bureau (~92% truthful)
        if rng.random() < 0.92:
            bureau_noise = rng.normal(0, 10)
        else:
            bureau_noise = rng.normal(105, 20) if defaulted else rng.normal(-105, 20)
            corrupt_sources.append("credit_bureau")
        reported_credit = int(np.clip(true_credit + bureau_noise, 450, 850))

        # 3. Source 2: bank_statement (~88% truthful)
        if rng.random() < 0.88:
            bank_income = round(true_income * float(rng.normal(1.0, 0.025)), 2)
            bank_debt = round(true_debt * float(rng.normal(1.0, 0.03)), 2)
        else:
            bank_income = round(true_income * float(rng.uniform(1.35, 1.55)), 2)
            bank_debt = round(true_debt * 0.65, 2)
            corrupt_sources.append("bank_statement")

        # 4. Source 3: employer_letter (~74% truthful, non-predictive of default)
        if rng.random() < 0.74:
            reported_emp_years = emp_years
        else:
            reported_emp_years = round(emp_years + float(rng.uniform(3.0, 6.5)), 1)
            corrupt_sources.append("employer_letter")

        # 5. Source 4: stated_income (heavily inflated on defaulters: 68% vs 18%)
        inflate_prob = 0.68 if defaulted else 0.18
        if rng.random() < inflate_prob:
            factor = float(rng.uniform(1.18, 1.72))
            stated_inc = round(true_income * factor, 2)
            corrupt_sources.append("stated_income")
        else:
            stated_inc = round(true_income * float(rng.normal(1.0, 0.035)), 2)

        # 6. Inject missing info (~9% of cases)
        id_verified = False if py_rng.random() < 0.04 else True
        if py_rng.random() < 0.05:
            bank_income = None

        doc_metadata = {
            "credit_bureau": {"doc_id": f"CB-{1000+i}", "version": "v2.1"},
            "bank_statement": {"doc_id": f"BS-{1000+i}", "version": "v1.4"},
            "employer_letter": {"doc_id": f"EL-{1000+i}", "version": "v1.0"},
            "stated_income": {"doc_id": f"APP-{1000+i}", "version": "v1.0"},
        }

        sources = {
            "credit_bureau": {"credit_score": reported_credit},
            "bank_statement": {"verified_income": bank_income, "annual_debt": bank_debt},
            "employer_letter": {"employment_years": reported_emp_years},
            "stated_income": {"declared_income": stated_inc},
        }

        # Clean counterfactual snapshot (what the application looks like without data corruption)
        clean_sources = {
            "credit_bureau": {"credit_score": true_credit},
            "bank_statement": {"verified_income": true_income, "annual_debt": round(true_debt, 2)},
            "employer_letter": {"employment_years": emp_years},
            "stated_income": {"declared_income": true_income},
        }

        # Post-loan independent audit findings (available on ~55% of resolved outcomes)
        audit_findings = None
        if py_rng.random() < 0.55:
            audit_findings = {
                src: (src not in corrupt_sources)
                for src in ["credit_bureau", "bank_statement", "employer_letter", "stated_income"]
            }

        primary_corrupt = (
            "stated_income" if "stated_income" in corrupt_sources
            else (corrupt_sources[0] if corrupt_sources else None)
        )

        case_dict = {
            "case_id": case_id,
            "timestamp": ts,
            "applicant_name": f"Applicant_{i} Sharma",
            "ssn": f"{py_rng.randint(100,999)}-{py_rng.randint(10,99)}-{py_rng.randint(1000,9999)}",
            "email": f"applicant{i}@example.com",
            "id_verified": id_verified,
            "doc_metadata": doc_metadata,
            "sources": sources,
            "_true_outcome": true_outcome,
            "_true_default_prob": round(true_default_prob, 4),
            "_corrupt_source": primary_corrupt,
            "_corrupt_sources": corrupt_sources,
            "_audit_findings": audit_findings,
        }

        clean_case = copy.deepcopy(case_dict)
        clean_case["id_verified"] = True
        clean_case["sources"] = clean_sources
        case_dict["_clean_case"] = clean_case

        cases.append(case_dict)

    return cases
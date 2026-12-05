import pathlib
import random
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from data.simulator import generate_dataset
from core.engine import TrustChainEngine
from core.feedback import ReliabilityTracker, aggregate_source_signals
from core.evidence import extract_evidence_and_checks

# Asymmetric underwriting costs
COST_FALSE_APPROVE = 5000.0
COST_FALSE_REJECT = 800.0
COST_MANUAL_REVIEW = 150.0


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep] + rows)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1]) if i == n_bins - 1 else (probs >= bins[i]) & (probs < bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(probs[mask]) - np.mean(labels[mask]))
    return float(ece)


def _featurize_raw(case: dict) -> list[float]:
    evs, conflicts, missing, _ = extract_evidence_and_checks(case)
    sigs = aggregate_source_signals(evs)
    max_gap = max((c.get("discrepancy_pct", 0.0) / 100.0 for c in conflicts), default=0.0)
    return [
        sigs.get("credit_bureau", 0.0),
        sigs.get("bank_statement", 0.0),
        sigs.get("employer_letter", 0.0),
        sigs.get("stated_income", 0.0),
        1.0 if conflicts else 0.0,
        max_gap,
        float(len(missing)),
    ]


def evaluate_single_seed(seed: int, n_warmup: int = 150, n_test: int = 150) -> tuple[dict, list[dict], dict, pd.DataFrame]:
    cases = generate_dataset(n_cases=n_warmup + n_test, seed=seed)
    warmup_cases = cases[:n_warmup]
    test_cases = cases[n_warmup:]
    rng = random.Random(seed)

    # 1. Train TrustChain on warmup stream
    tracker = ReliabilityTracker()
    tc_policy_engine = TrustChainEngine(use_policies=True, tracker=tracker)
    tc_nopolicy_engine = TrustChainEngine(use_policies=False, tracker=tracker)
    for c in warmup_cases:
        tr = tc_policy_engine.decide(c, tracker.reliability)
        tracker.process_outcome(tr, c["_true_outcome"], audit_findings=c.get("_audit_findings"))

    # 2. Train Plain Black-Box Logistic Regression
    X_train = np.array([_featurize_raw(c) for c in warmup_cases])
    y_train = np.array([1 if c["_true_outcome"] == "defaulted" else 0 for c in warmup_cases])
    plain_lr = LogisticRegression(C=0.6).fit(X_train, y_train)

    # 3. Frozen prior engines
    frozen_tracker = ReliabilityTracker()
    fixed_rel = {s: 0.5 for s in tracker.sources}
    base_engine = TrustChainEngine(use_policies=False, tracker=frozen_tracker)
    audit_engine = TrustChainEngine(use_policies=True, tracker=frozen_tracker)

    records = {
        "Random Attribution": {"correct": [], "probs": [], "labels": [], "confs": [], "ci_cov": [], "attr_hits": []},
        "Plain Logistic Regression": {"correct": [], "probs": [], "labels": [], "confs": [], "ci_cov": [], "attr_hits": []},
        "Baseline (Equal Priors)": {"correct": [], "probs": [], "labels": [], "confs": [], "ci_cov": [], "attr_hits": []},
        "TrustChain (Audit Only)": {"correct": [], "probs": [], "labels": [], "confs": [], "ci_cov": [], "attr_hits": []},
        "TrustChain (Feedback, Unconstrained)": {"correct": [], "probs": [], "labels": [], "confs": [], "ci_cov": [], "attr_hits": []},
        "TrustChain (Policy + Feedback)": {"correct": [], "probs": [], "labels": [], "confs": [], "ci_cov": [], "attr_hits": []},
    }

    tc_selective_rows = []
    taxonomy_counts = {"DATA_CORRUPTION": 0, "MODEL_THRESHOLD_ERROR": 0, "IRREDUCIBLE_NOISE": 0}

    for c in test_cases:
        y_default = 1.0 if c["_true_outcome"] == "defaulted" else 0.0
        repaid = c["_true_outcome"] == "repaid"
        true_p = c["_true_default_prob"]

        tr_base = base_engine.decide(c, fixed_rel)
        tr_audit = audit_engine.decide(c, fixed_rel)
        tr_tc_free = tc_nopolicy_engine.decide(c, tracker.reliability)
        tr_tc = tc_policy_engine.decide(c, tracker.reliability)

        lr_prob = float(plain_lr.predict_proba([_featurize_raw(c)])[0][1])
        lr_verdict = "APPROVE" if lr_prob < 0.48 else "REJECT"
        lr_conf = abs(lr_prob - 0.48) / 0.48

        if tr_tc.decision != "REFER":
            clean_trace = tc_policy_engine.decide(c["_clean_case"], tracker.reliability)
            data_caused_error = (clean_trace.decision != tr_tc.decision) and bool(c["_corrupt_sources"])

            tc_ok = (tr_tc.decision == "APPROVE") == repaid
            tc_err_cost = 0.0 if tc_ok else (COST_FALSE_APPROVE if tr_tc.decision == "APPROVE" else COST_FALSE_REJECT)
            tc_selective_rows.append({
                "confidence": tr_tc.confidence,
                "correct": float(tc_ok),
                "false_approve": float(tr_tc.decision == "APPROVE" and not repaid),
                "error_cost": tc_err_cost,
            })

            for label, verdict, prob, conf, tr_obj, trk in [
                ("Random Attribution", tr_base.decision, tr_base.p_default_predicted, tr_base.confidence, tr_base, frozen_tracker),
                ("Plain Logistic Regression", lr_verdict, lr_prob, lr_conf, None, None),
                ("Baseline (Equal Priors)", tr_base.decision, tr_base.p_default_predicted, tr_base.confidence, tr_base, frozen_tracker),
                ("TrustChain (Audit Only)", tr_audit.decision if tr_audit.decision != "REFER" else ("APPROVE" if tr_audit.p_default_predicted < 0.48 else "REJECT"), tr_audit.p_default_predicted, tr_audit.confidence, tr_audit, frozen_tracker),
                ("TrustChain (Feedback, Unconstrained)", tr_tc_free.decision, tr_tc_free.p_default_predicted, tr_tc_free.confidence, tr_tc_free, tracker),
                ("TrustChain (Policy + Feedback)", tr_tc.decision, tr_tc.p_default_predicted, tr_tc.confidence, tr_tc, tracker),
            ]:
                is_correct = (verdict == "APPROVE") == repaid
                records[label]["correct"].append(float(is_correct))
                records[label]["probs"].append(prob)
                records[label]["labels"].append(y_default)
                records[label]["confs"].append(conf)

                if tr_obj is not None:
                    ci_low, ci_high = tr_obj.uncertainty["p_default_ci_90"]
                    records[label]["ci_cov"].append(float(ci_low <= true_p <= ci_high))

                if not is_correct and tr_obj is not None and trk is not None:
                    tr_eval = tr_obj.model_copy(update={"decision": verdict})
                    attr = trk.compute_attribution(tr_eval, c["_true_outcome"])
                    if label == "TrustChain (Policy + Feedback)" and attr:
                        taxonomy_counts[attr["error_category"]] += 1

                    if data_caused_error:
                        if label == "Random Attribution":
                            guess = rng.choice(tracker.sources)
                            records[label]["attr_hits"].append(float(guess in c["_corrupt_sources"]))
                        elif attr and attr.get("primary_driver"):
                            records[label]["attr_hits"].append(float(attr["primary_driver"] in c["_corrupt_sources"]))

    seed_metrics = {}
    for label, d in records.items():
        probs = np.array(d["probs"])
        labels = np.array(d["labels"])
        confs = np.array(d["confs"])
        corrs = np.array(d["correct"])
        auroc = float(roc_auc_score(corrs, confs)) if len(set(corrs)) == 2 else 0.5
        seed_metrics[label] = {
            "accuracy": float(np.mean(corrs)),
            "brier": float(np.mean((probs - labels) ** 2)),
            "ece": compute_ece(probs, labels),
            "conf_auroc": auroc,
            "ci_cov": float(np.mean(d["ci_cov"])) if d["ci_cov"] else 0.0,
            "attr_acc": float(np.mean(d["attr_hits"])) if d["attr_hits"] else 0.0,
        }

    return seed_metrics, tc_selective_rows, taxonomy_counts, pd.DataFrame(tracker.history)


def run_multi_seed_benchmark(n_seeds: int = 20) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_runs = []
    all_selective = []
    all_tax = []
    hist_list = []

    for s in range(n_seeds):
        metrics, sel_rows, tax_counts, hist_df = evaluate_single_seed(seed=s)
        all_runs.append(metrics)
        all_selective.extend(sel_rows)
        all_tax.append(tax_counts)
        hist_list.append(hist_df)

    # Table 1: Model & Attribution Comparison
    rows = []
    for sys_name in [
        "Random Attribution",
        "Plain Logistic Regression",
        "Baseline (Equal Priors)",
        "TrustChain (Audit Only)",
        "TrustChain (Feedback, Unconstrained)",
        "TrustChain (Policy + Feedback)",
    ]:
        accs = [r[sys_name]["accuracy"] for r in all_runs]
        briers = [r[sys_name]["brier"] for r in all_runs]
        eces = [r[sys_name]["ece"] for r in all_runs]
        aurocs = [r[sys_name]["conf_auroc"] for r in all_runs]
        covs = [r[sys_name]["ci_cov"] for r in all_runs]
        attrs = [r[sys_name]["attr_acc"] for r in all_runs]

        is_rand = sys_name == "Random Attribution"
        is_lr = sys_name == "Plain Logistic Regression"
        rows.append({
            "System (Matched Holdout)": sys_name,
            "Accuracy (↑)": "n/a" if is_rand else f"{np.mean(accs):.1%} ± {np.std(accs):.1%}",
            "Brier (↓)": "n/a" if is_rand else f"{np.mean(briers):.3f}",
            "ECE (↓)": "n/a" if is_rand else f"{np.mean(eces):.3f}",
            "Conf AUROC (↑)": "n/a" if is_rand else f"{np.mean(aurocs):.3f}",
            "90% CI Cov": "n/a" if (is_rand or is_lr) else f"{np.mean(covs):.1%}",
            "Data-Error Attr (↑)": "n/a" if is_lr else f"{np.mean(attrs):.1%}",
        })

    # Table 2: Selective Prediction including $150 Manual Review Cost on Abstained Cases
    sel_df = pd.DataFrame(all_selective).sort_values("confidence", ascending=False).reset_index(drop=True)
    n_tot = len(sel_df)
    cov_rows = []
    for frac, label in [
        (1.00, "100% Auto-Decided (All Non-REFER)"),
        (0.75, "Top 75% Most Confident"),
        (0.50, "Top 50% Most Confident"),
        (0.25, "Top 25% Most Confident"),
    ]:
        n_auto = max(1, int(n_tot * frac))
        sub = sel_df.iloc[:n_auto]
        abstained_frac = 1.0 - (frac * 0.90)
        auto_frac = frac * 0.90
        net_cost = auto_frac * sub["error_cost"].mean() + abstained_frac * COST_MANUAL_REVIEW
        cov_rows.append({
            "Confidence Tier": label,
            "Effective Coverage": f"{auto_frac:.0%}",
            "Accuracy (↑)": f"{sub['correct'].mean():.1%}",
            "False Approval Rate (↓)": f"{sub['false_approve'].mean():.1%}",
            "Net Loss / Loan (incl. $150 Review)": f"${net_cost:,.0f}",
        })

    # Table 3: Per-Seed 3-Way Error Taxonomy Breakdown
    tax_df = pd.DataFrame(all_tax)
    total_err = tax_df.sum(axis=1).mean()
    tax_rows = []
    for cat in ["DATA_CORRUPTION", "MODEL_THRESHOLD_ERROR", "IRREDUCIBLE_NOISE"]:
        mean_cnt = tax_df[cat].mean()
        tax_rows.append({
            "Error Category": cat,
            "Mean Errors / Seed (out of ~135 non-REFER)": f"{mean_cnt:.1f}",
            "Share of Total Errors": f"{(mean_cnt / max(total_err, 1e-6)):.1%}",
        })

    mean_hist = sum(hist_list) / len(hist_list)
    return pd.DataFrame(rows), pd.DataFrame(cov_rows), pd.DataFrame(tax_rows), mean_hist


def sync_readme_tables(t1: pd.DataFrame, t2: pd.DataFrame, t3: pd.DataFrame) -> None:
    readme_path = pathlib.Path("README.md")
    if not readme_path.exists():
        return
    txt = readme_path.read_text(encoding="utf-8")
    txt = re.sub(
        r"<!-- BENCHMARK_TABLE_1_START -->.*?<!-- BENCHMARK_TABLE_1_END -->",
        f"<!-- BENCHMARK_TABLE_1_START -->\n{_df_to_md(t1)}\n<!-- BENCHMARK_TABLE_1_END -->",
        txt,
        flags=re.S,
    )
    txt = re.sub(
        r"<!-- BENCHMARK_TABLE_2_START -->.*?<!-- BENCHMARK_TABLE_2_END -->",
        f"<!-- BENCHMARK_TABLE_2_START -->\n{_df_to_md(t2)}\n<!-- BENCHMARK_TABLE_2_END -->",
        txt,
        flags=re.S,
    )
    txt = re.sub(
        r"<!-- BENCHMARK_TABLE_3_START -->.*?<!-- BENCHMARK_TABLE_3_END -->",
        f"<!-- BENCHMARK_TABLE_3_START -->\n{_df_to_md(t3)}\n<!-- BENCHMARK_TABLE_3_END -->",
        txt,
        flags=re.S,
    )
    readme_path.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    t1, t2, t3, mean_hist = run_multi_seed_benchmark(n_seeds=20)
    print("\n=== Table 1: 20-Seed Out-of-Sample Model & Attribution Comparison ===")
    print(_df_to_md(t1))
    print("\n=== Table 2: Selective Prediction Risk-Coverage & Net Expected Cost ===")
    print(_df_to_md(t2))
    print("\n=== Table 3: Per-Seed 3-Way Error Taxonomy Breakdown ===")
    print(_df_to_md(t3))

    sync_readme_tables(t1, t2, t3)
    print("\nUpdated README.md with all 3 benchmark tables.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for col in mean_hist.columns:
        ax1.plot(mean_hist.index + 1, mean_hist[col], label=col, linewidth=2.2)
    ax1.axhline(0.50, color="gray", linestyle="--", linewidth=1, label="Prior = 0.50")
    ax1.set_title("Learned Source Reliability (20-Seed Mean)")
    ax1.set_xlabel("Warmup Outcomes Resolved")
    ax1.set_ylabel("Effective Reliability")
    ax1.set_ylim(0.2, 0.92)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    cov_fracs = [1.0, 0.75, 0.50, 0.25]
    cov_accs = [float(x.strip("%")) for x in t2["Accuracy (↑)"]]
    ax2.plot([f * 90 for f in cov_fracs], cov_accs, marker="o", linewidth=2.5, color="#0284C7", label="TrustChain Selective Accuracy")
    ax2.axhline(cov_accs[0], color="#94A3B8", linestyle="--", label="100% Auto-Decided Baseline")
    ax2.set_title("Risk-Coverage Curve (Selective Prediction)")
    ax2.set_xlabel("Coverage (% of Total Applications Auto-Decided)")
    ax2.set_ylabel("Decision Accuracy (%)")
    ax2.set_ylim(60, 90)
    ax2.invert_xaxis()
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("reliability_curves.png", dpi=150)
    print("Saved dual-panel reliability_curves.png")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data.simulator import generate_dataset
from core.engine import TrustChainEngine
from core.feedback import ReliabilityTracker


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1]) if i == n_bins - 1 else (probs >= bins[i]) & (probs < bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(probs[mask]) - np.mean(labels[mask]))
    return float(ece)


def evaluate_single_seed(seed: int, n_warmup: int = 150, n_test: int = 150) -> tuple[dict, pd.DataFrame]:
    cases = generate_dataset(n_cases=n_warmup + n_test, seed=seed)
    warmup_cases = cases[:n_warmup]
    test_cases = cases[n_warmup:]

    # Train TrustChain tracker & calibrator on warmup stream (including delayed human resolution on REFERs)
    tracker = ReliabilityTracker()
    tc_engine = TrustChainEngine(use_policies=True, calibrator=tracker.calibrator)

    for c in warmup_cases:
        tr = tc_engine.decide(c, tracker.reliability)
        tracker.process_outcome(tr, c["_true_outcome"])

    # Baseline engine (fixed equal priors, uncalibrated)
    base_tracker = ReliabilityTracker()
    base_engine = TrustChainEngine(use_policies=False, calibrator=base_tracker.calibrator)
    fixed_rel = {s: 0.5 for s in tracker.sources}

    # Audit-only engine (policies on, no feedback learning)
    audit_tracker = ReliabilityTracker()
    audit_engine = TrustChainEngine(use_policies=True, calibrator=audit_tracker.calibrator)

    records = {
        "Baseline": {"correct": [], "probs": [], "labels": [], "attr_hits": []},
        "TrustChain (Audit Only)": {"correct": [], "probs": [], "labels": [], "attr_hits": []},
        "TrustChain (Audit + Feedback)": {"correct": [], "probs": [], "labels": [], "attr_hits": []},
    }

    for c in test_cases:
        y_default = 1.0 if c["_true_outcome"] == "defaulted" else 0.0
        repaid = c["_true_outcome"] == "repaid"

        tr_base = base_engine.decide(c, fixed_rel)
        tr_audit = audit_engine.decide(c, fixed_rel)
        tr_tc = tc_engine.decide(c, tracker.reliability)

        # Matched-coverage evaluation: evaluate on cases where TrustChain auto-decides (non-REFER)
        if tr_tc.decision != "REFER":
            for label, tr, trk in [
                ("Baseline", tr_base, base_tracker),
                ("TrustChain (Audit Only)", tr_audit, audit_tracker),
                ("TrustChain (Audit + Feedback)", tr_tc, tracker),
            ]:
                # Force score verdict if audit-only referred while learned trust resolved it
                verdict = tr.decision if tr.decision != "REFER" else ("APPROVE" if tr.p_default_predicted < 0.48 else "REJECT")
                is_correct = (verdict == "APPROVE") == repaid
                records[label]["correct"].append(float(is_correct))
                records[label]["probs"].append(tr.p_default_predicted)
                records[label]["labels"].append(y_default)

                if not is_correct and c["_corrupt_source"] is not None:
                    tr_eval = tr.model_copy(update={"decision": verdict})
                    tr_eval = trk.process_outcome(tr_eval, c["_true_outcome"])
                    if tr_eval.error_attribution:
                        hit = tr_eval.error_attribution["top_cause"] in c["_corrupt_sources"]
                        records[label]["attr_hits"].append(float(hit))
        else:
            # Delayed human resolution on REFER cases feeds back without selection bias
            tracker.process_outcome(tr_tc, c["_true_outcome"])

    seed_metrics = {}
    for label, d in records.items():
        probs = np.array(d["probs"])
        labels = np.array(d["labels"])
        seed_metrics[label] = {
            "coverage": len(probs) / n_test,
            "accuracy": float(np.mean(d["correct"])),
            "brier": float(np.mean((probs - labels) ** 2)),
            "ece": compute_ece(probs, labels),
            "attr_acc": float(np.mean(d["attr_hits"])) if d["attr_hits"] else 0.0,
        }

    return seed_metrics, pd.DataFrame(tracker.history)


def run_multi_seed_benchmark(n_seeds: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_runs = []
    hist_list = []
    for s in range(n_seeds):
        metrics, hist_df = evaluate_single_seed(seed=s)
        all_runs.append(metrics)
        hist_list.append(hist_df)

    rows = []
    for sys_name in ["Baseline", "TrustChain (Audit Only)", "TrustChain (Audit + Feedback)"]:
        accs = [r[sys_name]["accuracy"] for r in all_runs]
        briers = [r[sys_name]["brier"] for r in all_runs]
        eces = [r[sys_name]["ece"] for r in all_runs]
        attrs = [r[sys_name]["attr_acc"] for r in all_runs]
        cov = np.mean([r[sys_name]["coverage"] for r in all_runs])
        rows.append({
            "System (Matched Holdout)": sys_name,
            "Coverage": f"{cov:.1%}",
            "Accuracy (↑)": f"{np.mean(accs):.1%} ± {np.std(accs):.1%}",
            "Brier (↓)": f"{np.mean(briers):.3f} ± {np.std(briers):.3f}",
            "ECE (↓)": f"{np.mean(eces):.3f} ± {np.std(eces):.3f}",
            "Counterfactual Attr (↑)": f"{np.mean(attrs):.1%} ± {np.std(attrs):.1%}",
        })

    mean_hist = sum(hist_list) / len(hist_list)
    return pd.DataFrame(rows), mean_hist


if __name__ == "__main__":
    summary_df, mean_hist = run_multi_seed_benchmark(n_seeds=20)
    print("\n=== TrustChain 20-Seed Out-of-Sample Benchmark (Matched Holdout) ===")
    print(summary_df.to_string(index=False))

    plt.figure(figsize=(9, 4.5))
    for col in mean_hist.columns:
        plt.plot(mean_hist.index + 1, mean_hist[col], label=col, linewidth=2.2)
    plt.axhline(0.50, color="gray", linestyle="--", linewidth=1, label="Initial Prior = 0.50")
    plt.title("Mean Learned Source Reliability Across 20 Seeds (Likelihood-Ratio Updates)")
    plt.xlabel("Processed Applications (Warmup + Delayed REFER Feedback)")
    plt.ylabel("Posterior Reliability α / (α + β)")
    plt.ylim(0.2, 0.95)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("reliability_curves.png", dpi=150)
    print("\nSaved reliability_curves.png")
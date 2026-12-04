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
        if i == n_bins - 1:
            mask = (probs >= bins[i]) & (probs <= bins[i + 1])
        else:
            mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(probs[mask]) - np.mean(labels[mask]))
    return round(float(ece), 4)


def run_benchmark(n_cases: int = 300, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = generate_dataset(n_cases=n_cases, seed=seed)

    configs = [
        ("1. Baseline (Equal Weights, No Audit)", False, False),
        ("2. TrustChain (Audit Only, No Feedback)", True, False),
        ("3. TrustChain (Audit + Live Feedback)", True, True),
    ]

    summary_rows = []
    feedback_history = []

    for name, use_policies, use_feedback in configs:
        engine = TrustChainEngine(use_policies=use_policies)
        tracker = ReliabilityTracker()
        fixed_rel = {s: 0.5 for s in tracker.sources}

        correct = 0
        decided = 0
        pred_default_probs = []
        actual_defaults = []
        wrong_total = 0
        attr_hits = 0

        for case in cases:
            rels = tracker.reliability if use_feedback else fixed_rel
            trace = engine.decide(case, rels)

            true_outcome = case["_true_outcome"]
            actual_default = 1.0 if true_outcome == "defaulted" else 0.0

            if use_feedback:
                trace = tracker.process_outcome(trace, true_outcome)
                feedback_history.append(dict(tracker.reliability))
            else:
                eval_tracker = ReliabilityTracker()
                eval_tracker.reliability = dict(fixed_rel)
                trace = eval_tracker.process_outcome(trace, true_outcome)

            if trace.decision != "REFER":
                decided += 1
                pred_approve = trace.decision == "APPROVE"
                actual_repaid = true_outcome == "repaid"
                if pred_approve == actual_repaid:
                    correct += 1
                else:
                    wrong_total += 1
                    if trace.error_attribution and trace.error_attribution["top_cause"] == case["_corrupt_source"]:
                        attr_hits += 1

                pred_default_probs.append(trace.risk_score)
                actual_defaults.append(actual_default)

        probs_arr = np.array(pred_default_probs)
        labels_arr = np.array(actual_defaults)
        brier = round(float(np.mean((probs_arr - labels_arr) ** 2)), 4)
        ece = compute_ece(probs_arr, labels_arr)
        acc = round(correct / max(decided, 1), 4)
        attr_acc = round(attr_hits / max(wrong_total, 1), 4)

        summary_rows.append({
            "System": name,
            "Decided Cases": decided,
            "Accuracy": f"{acc:.2%}",
            "Brier Score (↓)": brier,
            "ECE (↓)": ece,
            "Error Attribution Acc (↑)": f"{attr_acc:.2%}",
        })

    results_df = pd.DataFrame(summary_rows)
    history_df = pd.DataFrame(feedback_history)
    return results_df, history_df


if __name__ == "__main__":
    results, hist = run_benchmark()
    print("\n=== TrustChain Benchmark Results ===")
    print(results.to_string(index=False))

    plt.figure(figsize=(9, 4.5))
    for col in hist.columns:
        plt.plot(hist.index, hist[col], label=col, linewidth=2)
    plt.title("Bayesian Source Reliability Over 300 Streaming Loan Decisions")
    plt.xlabel("Processed Loan Applications")
    plt.ylabel("Learned Reliability Beta(α / (α + β))")
    plt.ylim(0.2, 1.0)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("reliability_curves.png", dpi=150)
    print("\nSaved reliability_curves.png")
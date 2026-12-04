import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from data.simulator import generate_dataset
from core.engine import TrustChainEngine
from core.feedback import ReliabilityTracker
from core.graph import build_evidence_graph
from core.explain import summarize_trace
from core.audit_log import HashChainedAuditLog

st.set_page_config(
    page_title="TrustChain AI | Self-Auditing Decision Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #0F2942 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .hero-title { color: #F8FAFC; font-size: 1.75rem; font-weight: 800; margin: 0; }
    .hero-sub { color: #94A3B8; font-size: 0.95rem; margin-top: 0.35rem; margin-bottom: 0; }
    .decision-banner {
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.75rem 0 1rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .banner-approve { background: linear-gradient(90deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.35)); border: 1px solid #10B981; color: #ECFDF5; }
    .banner-reject { background: linear-gradient(90deg, rgba(239, 68, 68, 0.20), rgba(127, 29, 29, 0.35)); border: 1px solid #EF4444; color: #FEF2F2; }
    .banner-refer { background: linear-gradient(90deg, rgba(245, 158, 11, 0.20), rgba(120, 53, 15, 0.35)); border: 1px solid #F59E0B; color: #FFFBEB; }
    .audit-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        color: #E2E8F0;
    }
    .pill-pass { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(52, 211, 153, 0.4); padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
    .pill-fail { background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.4); padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
    .privacy-strip {
        background: rgba(56, 189, 248, 0.08);
        border-left: 3px solid #38BDF8;
        padding: 0.55rem 0.85rem;
        border-radius: 0 8px 8px 0;
        color: #CBD5E1;
        font-size: 0.84rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "cases" not in st.session_state:
    st.session_state.cases = generate_dataset(n_cases=300, seed=42)
if "tracker" not in st.session_state:
    st.session_state.tracker = ReliabilityTracker()
if "traces" not in st.session_state:
    st.session_state.traces = []
if "refer_queue" not in st.session_state:
    st.session_state.refer_queue = []
if "resolved_case_ids" not in st.session_state:
    st.session_state.resolved_case_ids = set()
if "processed_idx" not in st.session_state:
    st.session_state.processed_idx = 0
if "selected_case_id" not in st.session_state:
    st.session_state.selected_case_id = st.session_state.cases[0]["case_id"]

tracker: ReliabilityTracker = st.session_state.tracker
engine = TrustChainEngine(use_policies=True, tracker=tracker)
audit_log = HashChainedAuditLog("audit_log.jsonl")


def find_preset_case(kind: str) -> str:
    for c in st.session_state.cases[:80]:
        tr = engine.decide(c, tracker.reliability)
        if kind == "conflict" and any(x["severity"] == "SEVERE" for x in tr.conflicts):
            return c["case_id"]
        if kind == "moderate" and any(x["severity"] == "MODERATE" for x in tr.conflicts):
            return c["case_id"]
        if kind == "approve" and tr.decision == "APPROVE" and c["_true_outcome"] == "repaid":
            return c["case_id"]
        if kind == "trap" and tr.decision == "APPROVE" and c["_true_outcome"] == "defaulted":
            return c["case_id"]
        if kind == "reject" and tr.decision == "REJECT":
            return c["case_id"]
        if kind == "missing" and len(tr.missing_info) > 0:
            return c["case_id"]
    return st.session_state.cases[0]["case_id"]


with st.sidebar:
    st.markdown("### 🛡️ Live Source Reliability")
    st.caption("Tracks Truthfulness (corroboration) + Predictiveness (outcome likelihood) separately.")

    source_labels = {
        "credit_bureau": "Credit Bureau",
        "bank_statement": "Bank Statement",
        "employer_letter": "Employer Letter",
        "stated_income": "Stated Income (Self-Reported)",
    }

    for src, label in source_labels.items():
        val = tracker.reliability[src]
        t_val = tracker.truthfulness[src]
        p_val = tracker.predictiveness[src]
        st.metric(
            label=label,
            value=f"{val:.3f}",
            delta=f"Truth: {t_val:.2f} | Pred: {p_val:.2f}",
        )
        st.progress(float(np.clip(val, 0.0, 1.0)))

    st.divider()
    st.markdown("### ⚡ Demo Quick-Jump")
    if st.button("✅ Clean Approval", use_container_width=True):
        st.session_state.selected_case_id = find_preset_case("approve")
    if st.button("📊 Moderate Conflict (Risk Scored)", use_container_width=True):
        st.session_state.selected_case_id = find_preset_case("moderate")
    if st.button("⚠️ Severe Conflict (>45% Refer)", use_container_width=True):
        st.session_state.selected_case_id = find_preset_case("conflict")
    if st.button("🕵️ Hidden Default Trap", use_container_width=True):
        st.session_state.selected_case_id = find_preset_case("trap")
    if st.button("🚫 High-DTI Policy Reject", use_container_width=True):
        st.session_state.selected_case_id = find_preset_case("reject")


st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">SNH-AI-05 • SELF-AUDITING AI DECISION ENGINE</div>
        <h1 class="hero-title">TrustChain AI — Glass-Box Loan Underwriting</h1>
        <p class="hero-sub">
            PII Redaction → Provenance &amp; Graded Conflict Scoring → Policy Gates →
            Tamper-Evident Dual-Event Hash Chain &amp; Counterfactual LOSO Attribution
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🔍 1. Decision & Tamper-Evident Audit",
    "📈 2. Live Feedback & Calibration Learning",
    "🎯 3. Counterfactual Attribution & REFER Queue",
])

with tab1:
    col_left, col_right = st.columns([1.05, 1.25], gap="large")

    with col_left:
        case_ids = [c["case_id"] for c in st.session_state.cases[:80]]
        if st.session_state.selected_case_id not in case_ids:
            st.session_state.selected_case_id = case_ids[0]

        selected_id = st.selectbox("Select Loan Application", case_ids, index=case_ids.index(st.session_state.selected_case_id))
        st.session_state.selected_case_id = selected_id
        case = next(c for c in st.session_state.cases if c["case_id"] == selected_id)

        trace = engine.decide(case, tracker.reliability, prev_hash=audit_log.last_hash())

        st.markdown(
            f"""
            <div class="privacy-strip">
                🔒 <b>Zero-Trust PII Shield &amp; SHA-256 Seal:</b> PII scrubbed; trace sealed with
                <code>{trace.trace_hash[:16]}...</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        banner_cls = "banner-approve" if trace.decision == "APPROVE" else "banner-reject" if trace.decision == "REJECT" else "banner-refer"
        icon = "✅" if trace.decision == "APPROVE" else "🚫" if trace.decision == "REJECT" else "⚠️"
        st.markdown(
            f"""
            <div class="decision-banner {banner_cls}">
                <div>
                    <div style="font-size:0.75rem; opacity:0.85; letter-spacing:0.06em;">FINAL ENGINE VERDICT</div>
                    <div style="font-size:1.55rem; font-weight:800;">{icon} {trace.decision}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.85rem;">P(Default) Calibrated: <b>{trace.p_default_predicted:.1%}</b></div>
                    <div style="font-size:0.85rem;">Calibrated Confidence: <b>{trace.confidence:.1%}</b></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(summarize_trace(trace))

        st.markdown("#### Deterministic Policy Gates")
        for chk in trace.policy_checks:
            pill = '<span class="pill-pass">PASS</span>' if chk["passed"] else f'<span class="pill-fail">{chk["action"]}</span>'
            st.markdown(
                f"""
                <div class="audit-card" style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-weight:700; font-size:0.88rem;">{chk['rule']}</div>
                        <div style="color:#94A3B8; font-size:0.8rem;">{chk['detail']}</div>
                    </div>
                    <div>{pill}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if trace.conflicts:
            for c_item in trace.conflicts:
                st.warning(
                    f"**{c_item['severity']} Conflict ({c_item['discrepancy_pct']}% gap):** "
                    f"Stated income `${c_item['values']['stated_income']:,.0f}` vs. "
                    f"Bank statement `${c_item['values']['bank_statement']:,.0f}`"
                )
        if trace.missing_info:
            st.error(f"**Missing Mandatory Evidence:** `{', '.join(trace.missing_info)}`")

        st.markdown("#### Post-Decision Outcome Feedback")
        already_resolved = selected_id in st.session_state.resolved_case_ids
        if st.button(
            "✅ Outcome Already Logged" if already_resolved else "⚡ Simulate Real-World Outcome, Log & Update Trust",
            type="primary",
            use_container_width=True,
            disabled=already_resolved,
        ):
            audit_log.append(trace)
            updated = tracker.process_outcome(trace, case["_true_outcome"])
            audit_log.log_outcome(updated)
            st.session_state.resolved_case_ids.add(selected_id)
            st.session_state.traces.append(updated)
            st.rerun()

        existing = next((t for t in reversed(st.session_state.traces) if t.case_id == selected_id and t.outcome), None)
        if existing:
            if existing.outcome == "repaid":
                st.success("Outcome Logged: **REPAID** — Chained `OUTCOME` event written to `audit_log.jsonl`.")
            else:
                st.error("Outcome Logged: **DEFAULTED** — Chained `OUTCOME` event written to `audit_log.jsonl`.")
            if existing.error_attribution:
                attr = existing.error_attribution
                st.markdown(
                    f"""
                    <div class="audit-card" style="border-color:#EF4444; background:rgba(127,29,29,0.22);">
                        <div style="color:#FCA5A5; font-weight:800; font-size:0.9rem;">
                            🎯 COUNTERFACTUAL LOSO ATTRIBUTION ({attr['error_type']})
                        </div>
                        <div style="margin-top:0.35rem; font-size:0.88rem;">
                            Primary Culprit: <code>{attr['top_cause']}</code>
                            (<b>{attr['contribution']:.0%}</b> share | Decision Flipped Without Source: <b>{attr['decision_flipped_without_source']}</b>)
                        </div>
                        <div style="color:#94A3B8; font-size:0.78rem; margin-top:0.25rem;">
                            Counterfactual Risk Shifts: {attr['source_deltas']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_right:
        st.markdown("#### Evidence Provenance & Conflict Graph")
        G = build_evidence_graph(trace)

        fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor="#0F172A")
        ax.set_facecolor("#0F172A")
        pos = nx.spring_layout(G, seed=42, k=1.2)

        node_colors = []
        node_sizes = []
        for n in G.nodes:
            kind = G.nodes[n].get("kind")
            if kind == "decision":
                node_sizes.append(2400)
                node_colors.append("#10B981" if trace.decision == "APPROVE" else "#EF4444" if trace.decision == "REJECT" else "#F59E0B")
            elif kind == "source":
                node_sizes.append(1650)
                node_colors.append("#3B82F6")
            else:
                node_sizes.append(1450)
                sig = G.nodes[n].get("signal", 0.0)
                node_colors.append("#14B8A6" if sig >= 0 else "#F43F5E")

        emitted_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "emitted"]
        support_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "supports"]
        contra_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "contradicts"]
        conflict_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "conflicts_with"]

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors="#F8FAFC", linewidths=1.2, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=emitted_edges, edge_color="#64748B", width=1.4, arrows=True, connectionstyle="arc3,rad=0.08", ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=support_edges, edge_color="#34D399", width=2.0, arrows=True, connectionstyle="arc3,rad=0.12", ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=contra_edges, edge_color="#FB7185", width=2.0, arrows=True, connectionstyle="arc3,rad=-0.12", ax=ax)
        if conflict_edges:
            nx.draw_networkx_edges(G, pos, edgelist=conflict_edges, edge_color="#FBBF24", style="dashed", width=2.5, arrows=False, ax=ax)

        labels = {n: G.nodes[n].get("label", n) for n in G.nodes}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=7.2, font_color="#F8FAFC", font_weight="bold", ax=ax)

        legend_items = [
            Patch(facecolor="#3B82F6", label="Evidence Source"),
            Patch(facecolor="#14B8A6", label="Safe Signal (+)"),
            Patch(facecolor="#F43F5E", label="Risk Signal (-)"),
            Patch(facecolor="#FBBF24", label="Income Conflict Edge"),
        ]
        ax.legend(handles=legend_items, loc="lower left", facecolor="#1E293B", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=7.5)
        ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### Hash-Chained JSON Audit Trace")
        trace_json = trace.model_dump_json(indent=2)
        c_dl, c_ver = st.columns([1, 1])
        with c_dl:
            st.download_button(
                label="⬇️ Download Hash-Sealed Trace (.json)",
                data=trace_json,
                file_name=f"{trace.case_id}_audit_trace.json",
                mime="application/json",
            )
        with c_ver:
            valid, count = audit_log.verify_chain()
            st.caption(f"Chain Integrity: {'✅ VERIFIED' if valid else '❌ BROKEN'} ({count} chained events)")

        with st.expander("Inspect Full JSON Trace", expanded=True):
            st.code(trace_json, language="json")


with tab2:
    st.markdown("#### Streaming Outcome Feedback & Bayesian Reliability Learning")
    ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
    with ctrl1:
        n_run = st.slider("Batch size to stream", min_value=10, max_value=150, value=60, step=10)
    with ctrl2:
        st.write("")
        st.write("")
        run_batch = st.button("▶️ Stream N Cases", type="primary", use_container_width=True)
    with ctrl3:
        st.write("")
        st.write("")
        reset_sim = st.button("🔄 Reset Priors", use_container_width=True)

    if run_batch:
        start = st.session_state.processed_idx
        end = min(start + n_run, len(st.session_state.cases))
        for idx in range(start, end):
            c = st.session_state.cases[idx]
            if c["case_id"] in st.session_state.resolved_case_ids:
                continue
            tr = engine.decide(c, tracker.reliability)
            audit_log.append(tr)
            if tr.decision == "REFER":
                st.session_state.refer_queue.append((c, tr))
            else:
                tr = tracker.process_outcome(tr, c["_true_outcome"])
                audit_log.log_outcome(tr)
                st.session_state.resolved_case_ids.add(c["case_id"])
                st.session_state.traces.append(tr)
        st.session_state.processed_idx = end
        st.rerun()

    if reset_sim:
        st.session_state.tracker = ReliabilityTracker()
        st.session_state.traces = []
        st.session_state.refer_queue = []
        st.session_state.resolved_case_ids = set()
        st.session_state.processed_idx = 0
        if audit_log.path.exists():
            audit_log.path.unlink()
        st.rerun()

    decided_traces = [t for t in st.session_state.traces if t.decision != "REFER"]
    correct_count = sum(
        1 for t in decided_traces
        if (t.decision == "APPROVE" and t.outcome == "repaid") or (t.decision == "REJECT" and t.outcome == "defaulted")
    )
    acc_pct = (correct_count / len(decided_traces) * 100) if decided_traces else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Streamed Cases", f"{st.session_state.processed_idx} / {len(st.session_state.cases)}")
    k2.metric("Auto-Decision Accuracy", f"{acc_pct:.1f}%", f"{len(decided_traces)} auto-decided")
    k3.metric("Pending REFER Queue", f"{len(st.session_state.refer_queue)}")
    k4.metric("Stated Income Trust Shift", f"{tracker.reliability['stated_income']:.3f}", f"{tracker.reliability['stated_income'] - 0.50:+.3f}")

    if tracker.history:
        hist_df = pd.DataFrame(tracker.history)
        fig2, ax2 = plt.subplots(figsize=(10, 4.2), facecolor="#0F172A")
        ax2.set_facecolor("#0F172A")
        palette = {
            "credit_bureau": "#38BDF8",
            "bank_statement": "#10B981",
            "employer_letter": "#A78BFA",
            "stated_income": "#F43F5E",
        }
        for col in hist_df.columns:
            ax2.plot(hist_df.index + 1, hist_df[col], label=col, color=palette.get(col, "#E2E8F0"), linewidth=2.4)
        ax2.axhline(0.50, color="#64748B", linestyle="--", linewidth=1, label="Initial Prior = 0.50")
        ax2.set_title("Learned Source Reliability Trajectories (Truthfulness + Predictiveness)", color="#F8FAFC", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Resolved Outcomes", color="#94A3B8")
        ax2.set_ylabel("Effective Reliability", color="#94A3B8")
        ax2.set_ylim(0.15, 0.95)
        ax2.tick_params(colors="#94A3B8")
        ax2.grid(color="#1E293B", linestyle="-", linewidth=0.8)
        for spine in ax2.spines.values():
            spine.set_color("#334155")
        ax2.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


with tab3:
    st.markdown("#### Delayed Human Review Queue (Eliminates REFER Selection Bias)")
    if st.session_state.refer_queue:
        st.info(f"**{len(st.session_state.refer_queue)} REFER cases** awaiting delayed human resolution and outcome feedback.")
        if st.button("✅ Resolve All Queued REFER Cases & Feed Back Outcomes", type="primary"):
            for c, tr in st.session_state.refer_queue:
                resolved = tracker.process_outcome(tr, c["_true_outcome"])
                audit_log.log_outcome(resolved)
                st.session_state.resolved_case_ids.add(c["case_id"])
                st.session_state.traces.append(resolved)
            st.session_state.refer_queue = []
            st.rerun()
    else:
        st.caption("No pending REFER cases in queue.")

    st.divider()
    st.markdown("#### Counterfactual Leave-One-Source-Out (LOSO) Error Attribution")
    wrong_traces = [t for t in st.session_state.traces if t.error_attribution is not None]

    if not wrong_traces:
        st.info("Stream cases in **Tab 2** (or simulate an outcome in **Tab 1**) to populate counterfactual attributions.")
    else:
        col_chart, col_table = st.columns([1, 1.6], gap="large")
        with col_chart:
            causes = pd.Series([t.error_attribution["top_cause"] for t in wrong_traces]).value_counts()
            fig3, ax3 = plt.subplots(figsize=(5, 3.8), facecolor="#0F172A")
            ax3.set_facecolor("#0F172A")
            bar_colors = ["#F43F5E" if idx == "stated_income" else "#38BDF8" for idx in causes.index]
            ax3.barh(causes.index, causes.values, color=bar_colors)
            ax3.set_title("Counterfactual Culprit Count", color="#F8FAFC", fontsize=10.5, fontweight="bold")
            ax3.set_xlabel("Wrong Decisions Attributed", color="#94A3B8")
            ax3.tick_params(colors="#E2E8F0")
            ax3.grid(axis="x", color="#1E293B")
            for spine in ax3.spines.values():
                spine.set_color("#334155")
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with col_table:
            rows = []
            for t in wrong_traces:
                rows.append({
                    "Case ID": t.case_id,
                    "Decision": t.decision,
                    "Actual Outcome": t.outcome.upper(),
                    "P(Default)": f"{t.p_default_predicted:.1%}",
                    "Confidence": f"{t.confidence:.0%}",
                    "Error Type": t.error_attribution["error_type"],
                    "Top Culprit": t.error_attribution["top_cause"],
                    "Flipped Without Source": t.error_attribution["decision_flipped_without_source"],
                    "Shift Share": f"{t.error_attribution['contribution']:.0%}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
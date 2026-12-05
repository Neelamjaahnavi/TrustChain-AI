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
    .block-container { padding-top: 1.1rem; padding-bottom: 1.5rem; max-width: 1400px; }
    header[data-testid="stHeader"] { background: transparent; }

    /* Sleek Top Header */
    .hero-bar {
        background: linear-gradient(135deg, #0F172A 0%, #162238 65%, #0C243C 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 0.95rem 1.4rem;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .hero-title { color: #F8FAFC; font-size: 1.35rem; font-weight: 800; margin: 0; letter-spacing: -0.01em; }
    .hero-sub { color: #94A3B8; font-size: 0.82rem; margin: 0.15rem 0 0 0; }
    .hero-pills { display: flex; gap: 0.5rem; flex-wrap: wrap; }
    .tech-pill {
        background: rgba(56, 189, 248, 0.10);
        color: #7DD3FC;
        border: 1px solid rgba(56, 189, 248, 0.28);
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
    }

    /* Compact Sidebar Reliability Cards */
    .rel-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.5rem 0.7rem;
        margin-bottom: 0.45rem;
    }
    .rel-row { display: flex; justify-content: space-between; align-items: center; font-size: 0.8rem; color: #E2E8F0; font-weight: 600; }
    .rel-sub { font-size: 0.7rem; color: #94A3B8; margin-top: 2px; }
    .rel-bar-bg { background: #1E293B; height: 5px; border-radius: 999px; margin-top: 5px; overflow: hidden; }
    .rel-bar-fill { height: 100%; border-radius: 999px; }

    /* Verdict Banner */
    .verdict-box {
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin-bottom: 0.85rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .v-approve { background: linear-gradient(90deg, rgba(16, 185, 129, 0.16), rgba(6, 78, 59, 0.28)); border: 1px solid #10B981; color: #ECFDF5; }
    .v-reject { background: linear-gradient(90deg, rgba(239, 68, 68, 0.18), rgba(127, 29, 29, 0.28)); border: 1px solid #EF4444; color: #FEF2F2; }
    .v-refer { background: linear-gradient(90deg, rgba(245, 158, 11, 0.18), rgba(120, 53, 15, 0.28)); border: 1px solid #F59E0B; color: #FFFBEB; }

    /* Clean Cards & Pills */
    .info-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 9px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.55rem;
        color: #E2E8F0;
    }
    .card-kicker { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em; color: #38BDF8; text-transform: uppercase; margin-bottom: 0.2rem; }
    .policy-row {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.4rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .pill-pass { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(52, 211, 153, 0.35); padding: 2px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; }
    .pill-fail { background: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.35); padding: 2px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; }
    .status-strip {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.48rem 0.8rem;
        font-size: 0.78rem;
        color: #CBD5E1;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Session State Initialization ---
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
    return st.session_state.cases[0]["case_id"]


# --- Sidebar: Presets First, Compact Reliability Bars Second ---
with st.sidebar:
    st.markdown("#### ⚡ Demo Scenarios")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("✅ Clean Approve", use_container_width=True):
            st.session_state.selected_case_id = find_preset_case("approve")
        if st.button("⚠️ Severe Conflict", use_container_width=True):
            st.session_state.selected_case_id = find_preset_case("conflict")
    with b2:
        if st.button("📊 Mod. Conflict", use_container_width=True):
            st.session_state.selected_case_id = find_preset_case("moderate")
        if st.button("🕵️ Default Trap", use_container_width=True):
            st.session_state.selected_case_id = find_preset_case("trap")
    if st.button("🚫 High-DTI Policy Reject", use_container_width=True):
        st.session_state.selected_case_id = find_preset_case("reject")

    st.divider()
    st.markdown("#### 🛡️ Source Reliability")
    st.caption("Truthfulness (audits) + Predictiveness (outcomes)")

    source_meta = [
        ("credit_bureau", "Credit Bureau", "#38BDF8"),
        ("bank_statement", "Bank Statement", "#10B981"),
        ("employer_letter", "Employer Letter", "#A78BFA"),
        ("stated_income", "Stated Income", "#F43F5E"),
    ]
    for src, label, color in source_meta:
        val = float(np.clip(tracker.reliability[src], 0.0, 1.0))
        t_val = tracker.truthfulness[src]
        p_val = tracker.predictiveness[src]
        st.markdown(
            f"""
            <div class="rel-card">
                <div class="rel-row">
                    <span>{label}</span>
                    <span style="color:{color}; font-family:monospace;">{val:.3f}</span>
                </div>
                <div class="rel-sub">Truth: {t_val:.2f} &nbsp;•&nbsp; Pred: {p_val:.2f}</div>
                <div class="rel-bar-bg">
                    <div class="rel-bar-fill" style="width:{val*100:.1f}%; background:{color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- Compact Top Hero Bar ---
valid_chain, chained_count = audit_log.verify_chain()
chain_badge = f"SHA-256 Chain: {'VERIFIED' if valid_chain else 'BROKEN'} ({chained_count})"
st.markdown(
    f"""
    <div class="hero-bar">
        <div>
            <h1 class="hero-title">🛡️ TrustChain AI — Glass-Box Loan Underwriting</h1>
            <p class="hero-sub">Calibrated 90% Intervals • Deterministic Post-Learning Replay • 3-Way Counterfactual Error Attribution</p>
        </div>
        <div class="hero-pills">
            <span class="tech-pill">SNH-AI-05</span>
            <span class="tech-pill">Zero-Trust PII Redaction</span>
            <span class="tech-pill">{chain_badge}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Decision & Audit Trace",
    "📈 Selective Prediction & Learning",
    "🎯 Error Taxonomy & REFER Queue",
])

# ==============================================================================
# TAB 1: DECISION & TAMPER-EVIDENT AUDIT
# ==============================================================================
with tab1:
    case_ids = [c["case_id"] for c in st.session_state.cases[:80]]
    if st.session_state.selected_case_id not in case_ids:
        st.session_state.selected_case_id = case_ids[0]

    # Top Control Strip: Selector + Primary Outcome Action
    ctrl_sel, ctrl_act = st.columns([1.4, 1.1], gap="medium")
    with ctrl_sel:
        selected_id = st.selectbox(
            "Loan Application ID",
            case_ids,
            index=case_ids.index(st.session_state.selected_case_id),
            label_visibility="collapsed",
        )
        st.session_state.selected_case_id = selected_id

    case = next(c for c in st.session_state.cases if c["case_id"] == selected_id)
    trace = engine.decide(case, tracker.reliability, prev_hash=audit_log.last_hash())
    replay_verified = engine.replay_decision(trace)
    already_resolved = selected_id in st.session_state.resolved_case_ids

    with ctrl_act:
        if st.button(
            "✅ Outcome Logged & Trust Updated" if already_resolved else "⚡ Simulate Real-World Outcome & Update Trust",
            type="primary",
            use_container_width=True,
            disabled=already_resolved,
        ):
            audit_log.append(trace)
            updated = tracker.process_outcome(trace, case["_true_outcome"], audit_findings=case.get("_audit_findings"))
            audit_log.log_outcome(updated)
            st.session_state.resolved_case_ids.add(selected_id)
            st.session_state.traces.append(updated)
            st.rerun()

    col_left, col_right = st.columns([1.0, 1.15], gap="large")

    with col_left:
        banner_cls = "v-approve" if trace.decision == "APPROVE" else "v-reject" if trace.decision == "REJECT" else "v-refer"
        icon = "✅" if trace.decision == "APPROVE" else "🚫" if trace.decision == "REJECT" else "⚠️"
        ci = trace.uncertainty["p_default_ci_90"]

        st.markdown(
            f"""
            <div class="verdict-box {banner_cls}">
                <div>
                    <div style="font-size:0.7rem; opacity:0.85; letter-spacing:0.07em; font-weight:700;">FINAL ENGINE VERDICT</div>
                    <div style="font-size:1.45rem; font-weight:800; line-height:1.15;">{icon} {trace.decision}</div>
                </div>
                <div style="text-align:right; font-size:0.82rem; line-height:1.45;">
                    <div>P(Default): <b>{trace.p_default_predicted:.1%}</b> <span style="opacity:0.85;">(90% CI: {ci[0]:.0%}–{ci[1]:.0%})</span></div>
                    <div>Selective Confidence: <b>{trace.confidence:.1%}</b></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="status-strip">
                🔒 <b>PII Redacted</b> &nbsp;•&nbsp;
                🔁 Replay Verified: <b>{replay_verified}</b> &nbsp;•&nbsp;
                🔗 Hash: <code>{trace.trace_hash[:14]}...</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(summarize_trace(trace))

        # Post-Decision Attribution Banner (if wrong prediction logged)
        existing = next((t for t in reversed(st.session_state.traces) if t.case_id == selected_id and t.outcome), None)
        if existing and existing.error_attribution:
            attr = existing.error_attribution
            st.markdown(
                f"""
                <div class="info-card" style="border-color:#EF4444; background:rgba(127,29,29,0.22);">
                    <div class="card-kicker" style="color:#FCA5A5;">🎯 3-Way Error Attribution • {attr['error_category']}</div>
                    <div style="font-size:0.82rem;">
                        <b>{attr['error_type']}</b> — Primary Driver: <code>{attr['primary_driver']}</code>
                        (<b>{attr['contribution']:.0%}</b> blame share • Flipped without source: <b>{attr['decision_flipped_without_source']}</b>)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Sensitivity & Info-Value Card
        flip_info = trace.uncertainty["decision_flip_counterfactual"]
        flip_txt = (
            f"Removing <code>{flip_info['source']}</code> flips verdict to <b>{flip_info['counterfactual_decision']}</b>."
            if flip_info["flippable_by_single_source"]
            else "Robust: no single source removal flips the verdict."
        )
        hints = trace.uncertainty.get("information_value_hints", [])
        hint_txt = ""
        if hints:
            h0 = hints[0]
            if "expected_ci_width_reduction" in h0:
                hint_txt = f"<div style='margin-top:4px; color:#94A3B8;'>💡 Providing <code>{h0['field']}</code> clears gate <b>{h0['clears_policy_gate']}</b> (CI Δ: -{h0['expected_ci_width_reduction']:.2f}).</div>"
            elif "expected_p_default_shift" in h0:
                hint_txt = f"<div style='margin-top:4px; color:#94A3B8;'>💡 Verifying <code>{h0['field']}</code> resolves {h0['resolves_conflict_pct']:.0f}% conflict (P Δ: {h0['expected_p_default_shift']:.1%}).</div>"

        st.markdown(
            f"""
            <div class="info-card">
                <div class="card-kicker">Counterfactual Sensitivity &amp; Info Value</div>
                <div style="font-size:0.82rem;">{flip_txt}{hint_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Policy Gates
        st.markdown("##### Deterministic Policy Gates")
        for chk in trace.policy_checks:
            pill = '<span class="pill-pass">PASS</span>' if chk["passed"] else f'<span class="pill-fail">{chk["action"]}</span>'
            st.markdown(
                f"""
                <div class="policy-row">
                    <div>
                        <div style="font-weight:700; font-size:0.82rem; color:#F1F5F9;">{chk['rule']}</div>
                        <div style="color:#94A3B8; font-size:0.75rem;">{chk['detail']}</div>
                    </div>
                    <div>{pill}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        st.markdown("##### Evidence Provenance & Conflict Flow")
        G = build_evidence_graph(trace)

        # Clean 3-Tier Left-to-Right Hierarchical Layout (Zero Overlapping Labels)
        sources = [n for n in G.nodes if G.nodes[n].get("kind") == "source"]
        decisions = [n for n in G.nodes if G.nodes[n].get("kind") == "decision"]
        evidences = [n for n in G.nodes if G.nodes[n].get("kind") not in ("source", "decision")]

        pos = {}
        for tier_nodes, x_coord in [(sources, 0.0), (evidences, 0.5), (decisions, 1.0)]:
            k = len(tier_nodes)
            ys = [0.5] if k == 1 else np.linspace(0.86, 0.14, k)
            for node, y_coord in zip(tier_nodes, ys):
                pos[node] = (x_coord, float(y_coord))

        fig, ax = plt.subplots(figsize=(7.2, 4.1), facecolor="#0F172A")
        ax.set_facecolor("#0F172A")

        node_colors, node_sizes = [], []
        for n in G.nodes:
            kind = G.nodes[n].get("kind")
            if kind == "decision":
                node_sizes.append(1350)
                node_colors.append("#10B981" if trace.decision == "APPROVE" else "#EF4444" if trace.decision == "REJECT" else "#F59E0B")
            elif kind == "source":
                node_sizes.append(950)
                node_colors.append("#3B82F6")
            else:
                node_sizes.append(850)
                sig = G.nodes[n].get("signal", 0.0)
                node_colors.append("#14B8A6" if sig >= 0 else "#F43F5E")

        emitted_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "emitted"]
        support_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "supports"]
        contra_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "contradicts"]
        conflict_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("relation") == "conflicts_with"]

        nx.draw_networkx_edges(G, pos, edgelist=emitted_edges, edge_color="#475569", width=1.4, arrows=True, arrowsize=12, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=support_edges, edge_color="#34D399", width=1.9, arrows=True, arrowsize=13, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=contra_edges, edge_color="#FB7185", width=1.9, arrows=True, arrowsize=13, ax=ax)
        if conflict_edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=conflict_edges, edge_color="#FBBF24",
                style="dashed", width=2.4, arrows=False, connectionstyle="arc3,rad=0.35", ax=ax
            )

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors="#F8FAFC", linewidths=1.3, ax=ax)

        for n, (x, y) in pos.items():
            raw_lbl = G.nodes[n].get("label", n).replace(" [", "\n[")
            kind = G.nodes[n].get("kind")
            edge_col = "#3B82F6" if kind == "source" else "#F59E0B" if kind == "decision" else "#334155"
            ax.text(
                x, y - 0.085, raw_lbl,
                fontsize=6.8, color="#F8FAFC", fontweight="bold",
                ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#0B1220", edgecolor=edge_col, alpha=0.92, lw=1.0),
            )

        legend_items = [
            Patch(facecolor="#3B82F6", label="Source"),
            Patch(facecolor="#14B8A6", label="Safe (+)"),
            Patch(facecolor="#F43F5E", label="Risk (-)"),
            Patch(facecolor="#FBBF24", label="Conflict"),
        ]
        ax.legend(
            handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 1.04),
            ncol=4, frameon=False, labelcolor="#CBD5E1", fontsize=7.5
        )
        ax.set_xlim(-0.18, 1.18)
        ax.set_ylim(-0.04, 1.02)
        ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Clean Collapsible Details (Prevents JSON Wall-of-Text Clutter)
        trace_json = trace.model_dump_json(indent=2)
        with st.expander("🧭 Step-by-Step Reasoning Path", expanded=False):
            for idx_step, step in enumerate(trace.reasoning_path, 1):
                st.markdown(f"**{idx_step}.** {step}")

        with st.expander("🔐 Hash-Chained JSON Audit Trace", expanded=False):
            st.download_button(
                label="⬇️ Download Hash-Sealed Trace (.json)",
                data=trace_json,
                file_name=f"{trace.case_id}_audit_trace.json",
                mime="application/json",
            )
            st.code(trace_json, language="json")


# ==============================================================================
# TAB 2: SELECTIVE PREDICTION & RELIABILITY LEARNING
# ==============================================================================
with tab2:
    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1, 1], gap="medium")
    with ctrl1:
        n_run = st.slider("Batch size to stream", min_value=10, max_value=150, value=80, step=10)
    with ctrl2:
        st.write("")
        run_batch = st.button("▶️ Stream N Cases", type="primary", use_container_width=True)
    with ctrl3:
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
                tr = tracker.process_outcome(tr, c["_true_outcome"], audit_findings=c.get("_audit_findings"))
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
    correct_flags = [
        1.0 if ((t.decision == "APPROVE" and t.outcome == "repaid") or (t.decision == "REJECT" and t.outcome == "defaulted")) else 0.0
        for t in decided_traces
    ]
    acc_pct = (np.mean(correct_flags) * 100) if correct_flags else 0.0

    if len(decided_traces) >= 4:
        sorted_tr = sorted(zip(decided_traces, correct_flags), key=lambda x: x[0].confidence, reverse=True)
        top_half = sorted_tr[: len(sorted_tr) // 2]
        sel_acc_pct = np.mean([x[1] for x in top_half]) * 100
    else:
        sel_acc_pct = acc_pct

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Streamed Cases", f"{st.session_state.processed_idx} / {len(st.session_state.cases)}")
    k2.metric("Auto-Decided Acc", f"{acc_pct:.1f}%", f"{len(decided_traces)} decided")
    k3.metric("Top-50% Confident Acc", f"{sel_acc_pct:.1f}%", f"{sel_acc_pct - acc_pct:+.1f}% lift")
    k4.metric("Pending REFER Queue", f"{len(st.session_state.refer_queue)}")

    if tracker.history:
        hist_df = pd.DataFrame(tracker.history)
        fig2, ax2 = plt.subplots(figsize=(10, 3.8), facecolor="#0F172A")
        ax2.set_facecolor("#0F172A")
        palette = {
            "credit_bureau": "#38BDF8",
            "bank_statement": "#10B981",
            "employer_letter": "#A78BFA",
            "stated_income": "#F43F5E",
        }
        for col in hist_df.columns:
            ax2.plot(hist_df.index + 1, hist_df[col], label=col, color=palette.get(col, "#E2E8F0"), linewidth=2.3)
        ax2.axhline(0.50, color="#64748B", linestyle="--", linewidth=1, label="Initial Prior = 0.50")
        ax2.set_title("Non-Circular Learned Source Reliability Trajectories", color="#F8FAFC", fontsize=10.5, fontweight="bold")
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


# ==============================================================================
# TAB 3: 3-WAY ERROR TAXONOMY & REFER QUEUE
# ==============================================================================
with tab3:
    q_col1, q_col2 = st.columns([2.2, 1], vertical_alignment="center")
    with q_col1:
        if st.session_state.refer_queue:
            st.info(f"**{len(st.session_state.refer_queue)} REFER cases** awaiting delayed human review & outcome feedback.")
        else:
            st.caption("No pending REFER cases in queue.")
    with q_col2:
        if st.session_state.refer_queue:
            if st.button("✅ Resolve All REFER Cases", type="primary", use_container_width=True):
                for c, tr in st.session_state.refer_queue:
                    resolved = tracker.process_outcome(tr, c["_true_outcome"], audit_findings=c.get("_audit_findings"))
                    audit_log.log_outcome(resolved)
                    st.session_state.resolved_case_ids.add(c["case_id"])
                    st.session_state.traces.append(resolved)
                st.session_state.refer_queue = []
                st.rerun()

    st.divider()
    wrong_traces = [t for t in st.session_state.traces if t.error_attribution is not None]

    if not wrong_traces:
        st.info("Stream cases in **Tab 2** (or simulate an outcome in **Tab 1**) to populate 3-way error attributions.")
    else:
        col_chart, col_table = st.columns([1, 1.65], gap="large")
        with col_chart:
            cats = pd.Series([t.error_attribution["error_category"] for t in wrong_traces]).value_counts()
            fig3, ax3 = plt.subplots(figsize=(5, 3.5), facecolor="#0F172A")
            ax3.set_facecolor("#0F172A")
            ax3.barh(cats.index, cats.values, color="#38BDF8")
            ax3.set_title("3-Way Error Taxonomy", color="#F8FAFC", fontsize=10, fontweight="bold")
            ax3.set_xlabel("Error Count", color="#94A3B8")
            ax3.tick_params(colors="#E2E8F0")
            ax3.grid(axis="x", color="#1E293B")
            for spine in ax3.spines.values():
                spine.set_color("#334155")
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with col_table:
            rows = [
                {
                    "Case ID": t.case_id,
                    "Verdict": t.decision,
                    "Outcome": t.outcome.upper(),
                    "Category": t.error_attribution["error_category"],
                    "Primary Driver": t.error_attribution["primary_driver"],
                    "Flipped": t.error_attribution["decision_flipped_without_source"],
                    "Blame Share": f"{t.error_attribution['contribution']:.0%}",
                }
                for t in wrong_traces
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
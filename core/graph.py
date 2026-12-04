import networkx as nx
from core.schemas import DecisionTrace


def build_evidence_graph(trace: DecisionTrace) -> nx.DiGraph:
    G = nx.DiGraph()
    decision_node = f"DECISION: {trace.decision}"
    G.add_node(decision_node, kind="decision", label=decision_node, decision=trace.decision)

    ev_by_id: dict[str, str] = {}
    ev_by_source_field: dict[tuple[str, str], str] = {}

    for ev in trace.evidence_used:
        src_node = f"SRC:{ev.source}"
        node_key = f"{trace.case_id}:{ev.id}"
        display_label = f"{ev.field}={ev.value}\n[{ev.doc_id}:{ev.version}]"

        ev_by_id[ev.id] = node_key
        ev_by_source_field[(ev.source, ev.field)] = node_key

        G.add_node(src_node, kind="source", label=ev.source)
        G.add_node(
            node_key,
            kind="evidence",
            label=display_label,
            signal=ev.signal,
            doc_hash=ev.doc_hash,
        )
        G.add_edge(src_node, node_key, relation="emitted")

        edge_type = "supports" if ev.signal >= 0 else "contradicts"
        G.add_edge(node_key, decision_node, relation=edge_type, weight=abs(ev.signal))

    for conflict in trace.conflicts:
        e_ids = conflict.get("evidence_ids", [])
        if len(e_ids) == 2 and e_ids[0] in ev_by_id and e_ids[1] in ev_by_id:
            G.add_edge(ev_by_id[e_ids[0]], ev_by_id[e_ids[1]], relation="conflicts_with")
        else:
            n1 = ev_by_source_field.get(("stated_income", "declared_income"))
            n2 = ev_by_source_field.get(("bank_statement", "verified_income"))
            if n1 and n2:
                G.add_edge(n1, n2, relation="conflicts_with")

    return G
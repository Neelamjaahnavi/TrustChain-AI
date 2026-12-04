import networkx as nx
from core.schemas import DecisionTrace


def build_evidence_graph(trace: DecisionTrace) -> nx.DiGraph:
    G = nx.DiGraph()
    decision_node = f"DECISION: {trace.decision}"
    G.add_node(decision_node, kind="decision", decision=trace.decision)

    ev_by_source = {}
    for ev in trace.evidence_used:
        src_node = f"SRC:{ev.source}"
        ev_node = f"{ev.field}={ev.value}"
        ev_by_source[ev.source] = ev_node

        G.add_node(src_node, kind="source")
        G.add_node(ev_node, kind="evidence", signal=ev.signal)
        G.add_edge(src_node, ev_node, relation="emitted")

        edge_type = "supports" if ev.signal >= 0 else "contradicts"
        G.add_edge(ev_node, decision_node, relation=edge_type, weight=abs(ev.signal))

    for conflict in trace.conflicts:
        s1, s2 = conflict["sources"][0], conflict["sources"][1]
        if s1 in ev_by_source and s2 in ev_by_source:
            G.add_edge(ev_by_source[s1], ev_by_source[s2], relation="conflicts_with")

    return G
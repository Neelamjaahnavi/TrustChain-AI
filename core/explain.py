import json
import os
import urllib.request
from core.schemas import DecisionTrace


def summarize_trace(trace: DecisionTrace, use_llm: bool = False) -> str:
    """Produces a human-readable audit summary with a deterministic template fallback."""
    template_summary = (
        f"Case {trace.case_id} resulted in **{trace.decision}** "
        f"(Risk Score: `{trace.risk_score:.2f}`, Confidence: `{trace.confidence:.0%}`). "
        f"Evaluated {len(trace.evidence_used)} evidence items across "
        f"{len({e.source for e in trace.evidence_used})} sources, "
        f"detecting {len(trace.conflicts)} conflict(s) and {len(trace.missing_info)} missing item(s)."
    )
    if trace.error_attribution:
        attr = trace.error_attribution
        template_summary += (
            f" Post-outcome audit flagged a **{attr['error_type']}**, "
            f"primarily attributed to `{attr['top_cause']}` ({attr['contribution']:.0%} contribution)."
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not use_llm or not api_key:
        return template_summary

    try:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        prompt = (
            "Summarize this loan decision audit trace in 2 concise, objective sentences for a risk officer:\n"
            + trace.model_dump_json()
        )
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return template_summary
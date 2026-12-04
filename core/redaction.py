import copy
import re

try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    _ANALYZER = AnalyzerEngine()
    _ANONYMIZER = AnonymizerEngine()
    PRESIDIO_AVAILABLE = True
except Exception:
    PRESIDIO_AVAILABLE = False

PII_KEYS = {"applicant_name", "ssn", "email", "phone", "address"}
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EMAIL_PATTERN = re.compile(r"\b[\w.-]+@[\w.-]+\.\w+\b")


def scrub_text(text: str) -> str:
    if PRESIDIO_AVAILABLE:
        results = _ANALYZER.analyze(
            text=text,
            entities=["PERSON", "US_SSN", "EMAIL_ADDRESS", "PHONE_NUMBER"],
            language="en",
        )
        return _ANONYMIZER.anonymize(text=text, analyzer_results=results).text
    text = SSN_PATTERN.sub("<US_SSN>", text)
    text = EMAIL_PATTERN.sub("<EMAIL_ADDRESS>", text)
    return text


def redact_application(raw_app: dict) -> tuple[dict, list[str]]:
    """Strips hidden ground-truth keys and redacts PII fields before scoring."""
    clean = {k: copy.deepcopy(v) for k, v in raw_app.items() if not k.startswith("_")}
    redacted_fields = []

    for key in list(clean.keys()):
        if key in PII_KEYS and clean[key] is not None:
            clean[key] = f"<REDACTED_{key.upper()}>"
            redacted_fields.append(key)
        elif isinstance(clean[key], str):
            scrubbed = scrub_text(clean[key])
            if scrubbed != clean[key]:
                clean[key] = scrubbed
                redacted_fields.append(key)

    return clean, redacted_fields
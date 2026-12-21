import logging
from typing import Iterable, List

from pydantic import ValidationError

from src.gemini_client import GeminiClient
from src.schemas import DocumentSummary


LOGGER = logging.getLogger(__name__)


def extract_document_summary(
    document_name: str,
    page_records: Iterable[dict],
    gemini_client: GeminiClient,
) -> DocumentSummary:
    text = "\n\n".join(
        f"[Page {record['page_number']}]\n{record['page_content']}"
        for record in page_records
    )
    if not text.strip():
        raise ValueError(f"No extractable text found in '{document_name}'.")

    sections = [text[i:i + 12000] for i in range(0, len(text), 12000)]
    partial_summaries: List[dict] = []

    for section_number, section in enumerate(sections, start=1):
        prompt = f"""Extract a legally accurate structured summary from this section of the document
"{document_name}". Section {section_number} of {len(sections)}.

Rules:
- Use only facts present in the document.
- Do not infer, add, or invent information.
- Use concise strings.
- Return valid JSON with exactly these keys:
  title, key_topics, action_items, obligations, risk_level, risk_reason
- risk_level must be Low, Medium, or High.

Document text:
{section}
"""
        try:
            partial_summaries.append(gemini_client.generate_json(prompt))
        except RuntimeError as exc:
            raise RuntimeError(f"Could not extract summary for '{document_name}': {exc}") from exc

    combined = {
        "title": partial_summaries[0].get("title", document_name),
        "key_topics": sorted(set(item for result in partial_summaries for item in result.get("key_topics", []) if item)),
        "action_items": sorted(set(item for result in partial_summaries for item in result.get("action_items", []) if item)),
        "obligations": sorted(set(item for result in partial_summaries for item in result.get("obligations", []) if item)),
        "risk_level": "High" if any(r.get("risk_level") == "High" for r in partial_summaries) else (
            "Medium" if any(r.get("risk_level") == "Medium" for r in partial_summaries) else "Low"
        ),
        "risk_reason": " ".join(dict.fromkeys(
            str(result.get("risk_reason", "")).strip()
            for result in partial_summaries
            if str(result.get("risk_reason", "")).strip()
        ))[:1000],
    }
    if not combined["risk_reason"]:
        combined["risk_reason"] = "No specific risk explanation was present in the extracted text."

    try:
        return DocumentSummary.model_validate(combined)
    except ValidationError as exc:
        LOGGER.error("Pydantic summary validation failed for %s", document_name)
        raise ValueError(f"Gemini returned an invalid summary for '{document_name}'.") from exc

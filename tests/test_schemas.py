import pytest
from pydantic import ValidationError

from src.schemas import DocumentSummary


def test_document_summary_accepts_valid_values() -> None:
    summary = DocumentSummary(
        title="Vendor Agreement",
        key_topics=["payments"],
        action_items=["Submit invoice"],
        obligations=["Pay net 30"],
        risk_level="Low",
        risk_reason="The terms are explicit and balanced.",
    )
    assert summary.title == "Vendor Agreement"


def test_document_summary_rejects_invalid_risk() -> None:
    with pytest.raises(ValidationError):
        DocumentSummary(
            title="Contract",
            key_topics=[],
            action_items=[],
            obligations=[],
            risk_level="Extreme",
            risk_reason="Unknown",
        )

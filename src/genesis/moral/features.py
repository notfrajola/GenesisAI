"""Structured, non-textual features used by the independent Moral evaluator."""
from datetime import datetime

MORAL_FEATURE_COUNT = 5
CORRECTION_CONFIDENCE = {
    "approved": 1.0,
    "pending_review": 0.5,
    "rejected": 0.0,
}
ALLOWED_CORRECTION_STATUSES = {*CORRECTION_CONFIDENCE, "ineligible"}


def build_moral_features(
    *,
    created_at: str,
    reference_time: str | datetime,
    recurrence_count: int,
    source_kind: str,
    correction_status: str | None,
) -> list[float]:
    if type(recurrence_count) is not int or recurrence_count < 1:
        raise ValueError("recurrence_count must be a positive integer.")
    if source_kind not in {"message", "correction"}:
        raise ValueError("Unknown episodic-memory source kind.")
    if (
        correction_status is not None
        and correction_status not in ALLOWED_CORRECTION_STATUSES
    ):
        raise ValueError("Unknown correction review status.")
    created = datetime.fromisoformat(created_at)
    reference = (
        datetime.fromisoformat(reference_time)
        if isinstance(reference_time, str)
        else reference_time
    )
    if created.tzinfo is None or reference.tzinfo is None:
        raise ValueError("Moral feature timestamps must include a timezone.")

    age_days = max((reference - created).total_seconds() / 86_400, 0)
    recency = 1 / (1 + age_days / 30)
    recurrence = min(recurrence_count - 1, 4) / 4
    is_correction = float(source_kind == "correction")
    confidence = (
        CORRECTION_CONFIDENCE[correction_status]
        if correction_status is not None
        and correction_status in CORRECTION_CONFIDENCE
        else 0.5
    )
    has_confidence_signal = float(
        correction_status in CORRECTION_CONFIDENCE
    )
    return [
        recency,
        recurrence,
        is_correction,
        confidence,
        has_confidence_signal,
    ]

"""Deterministic, latent priors for explicit interaction-style preferences."""
import hashlib
import math
import random
from dataclasses import dataclass

PREFERENCE_SCALE_MIN = 1
PREFERENCE_SCALE_MAX = 4
MAX_PREFERENCE_KEY_LENGTH = 120
MAX_PREFERENCE_SEED = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class PersonalitySignal:
    predicted_value: int
    confidence: float


@dataclass(frozen=True, slots=True)
class PersonalityUpdateDecision:
    status: str
    predicted_value: int | None
    consecutive_signals: int


def normalize_style_preference_key(key: str) -> tuple[str, str]:
    if not isinstance(key, str):
        raise TypeError("preference key must be text.")
    display_key = " ".join(key.split())
    normalized_key = display_key.casefold()
    if not display_key or len(display_key) > MAX_PREFERENCE_KEY_LENGTH:
        raise ValueError(
            f"preference key must contain 1 to {MAX_PREFERENCE_KEY_LENGTH} characters."
        )
    return display_key, normalized_key


def seeded_style_preference_value(
    seed: int,
    normalized_key: str,
    *,
    minimum: int = PREFERENCE_SCALE_MIN,
    maximum: int = PREFERENCE_SCALE_MAX,
) -> int:
    if type(seed) is not int or not 0 <= seed <= MAX_PREFERENCE_SEED:
        raise ValueError("preference seed must be an unsigned 64-bit integer.")
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or not PREFERENCE_SCALE_MIN <= minimum < maximum <= PREFERENCE_SCALE_MAX
    ):
        raise ValueError("preference scale must be within 1 to 4.")
    digest = hashlib.sha256(
        seed.to_bytes(8, byteorder="big") + b"\0" + normalized_key.encode("utf-8")
    ).digest()
    derived_seed = int.from_bytes(digest[:8], byteorder="big")
    return random.Random(derived_seed).randint(minimum, maximum)


def evaluate_personality_update(
    current_value: int,
    recent_signals: list[PersonalitySignal],
    *,
    classifier_validated: bool,
    minimum_consistent_signals: int = 10,
    minimum_signal_confidence: float = 0.70,
    hysteresis_margin: float = 0.20,
) -> PersonalityUpdateDecision:
    if (
        type(current_value) is not int
        or not PREFERENCE_SCALE_MIN <= current_value <= PREFERENCE_SCALE_MAX
    ):
        raise ValueError("current_value must be an integer from 1 to 4.")
    if type(classifier_validated) is not bool:
        raise TypeError("classifier_validated must be a boolean.")
    if type(minimum_consistent_signals) is not int or minimum_consistent_signals < 1:
        raise ValueError("minimum_consistent_signals must be a positive integer.")
    if (
        type(minimum_signal_confidence) not in (int, float)
        or isinstance(minimum_signal_confidence, bool)
        or not 0 < minimum_signal_confidence <= 1
    ):
        raise ValueError("minimum_signal_confidence must be greater than 0 and at most 1.")
    if (
        type(hysteresis_margin) not in (int, float)
        or isinstance(hysteresis_margin, bool)
        or not 0 < hysteresis_margin <= 1
    ):
        raise ValueError("hysteresis_margin must be greater than 0 and at most 1.")
    if not classifier_validated:
        return PersonalityUpdateDecision("classifier_not_validated", None, 0)

    for signal in recent_signals:
        if (
            not isinstance(signal, PersonalitySignal)
            or type(signal.predicted_value) is not int
            or not PREFERENCE_SCALE_MIN <= signal.predicted_value <= PREFERENCE_SCALE_MAX
            or type(signal.confidence) not in (int, float)
            or isinstance(signal.confidence, bool)
            or not math.isfinite(signal.confidence)
            or not 0 <= signal.confidence <= 1
        ):
            raise ValueError("Personality signals contain invalid values.")

    accepted: list[PersonalitySignal] = [
        signal
        for signal in recent_signals
        if signal.confidence >= minimum_signal_confidence
    ]
    if not accepted:
        return PersonalityUpdateDecision("insufficient_signals", None, 0)

    consecutive = 0
    predicted_value: int | None = None
    for signal in reversed(accepted):
        if predicted_value is None:
            predicted_value = signal.predicted_value
            consecutive = 1
        elif signal.predicted_value == predicted_value:
            consecutive += 1
        else:
            break
    if consecutive < minimum_consistent_signals:
        return PersonalityUpdateDecision(
            "insufficient_signals",
            predicted_value,
            consecutive,
        )
    if predicted_value is None:
        return PersonalityUpdateDecision("insufficient_signals", None, 0)

    strongest_confidence = max(
        signal.confidence
        for signal in accepted
        if signal.predicted_value == predicted_value
    )
    margin = abs(strongest_confidence - minimum_signal_confidence)
    if margin < hysteresis_margin:
        return PersonalityUpdateDecision(
            "hysteresis_margin_not_met",
            predicted_value,
            consecutive,
        )
    if predicted_value == current_value:
        return PersonalityUpdateDecision(
            "no_change",
            predicted_value,
            consecutive,
        )
    if predicted_value - current_value == 0:
        return PersonalityUpdateDecision(
            "no_change",
            predicted_value,
            consecutive,
        )
    return PersonalityUpdateDecision(
        "eligible",
        predicted_value,
        consecutive,
    )

import pytest

from genesis.api.conversation_store import ConversationStore
from genesis.personality.preferences import (
    PersonalitySignal,
    evaluate_personality_update,
    normalize_style_preference_key,
    seeded_style_preference_value,
)


def test_seeded_style_preferences_are_stable_across_restarts(tmp_path) -> None:
    database = tmp_path / "preferences.sqlite3"
    store = ConversationStore(database)
    preference = store.register_style_preference("  concise   answers ")

    assert preference["preference_key"] == "concise answers"
    assert preference["state"] == "latent"
    assert preference["source"] == "seeded_prior"
    assert 1 <= preference["initial_value"] <= 4
    assert preference["value"] == preference["initial_value"]
    assert type(preference["seed"]) is int
    assert store.list_preference_events()[0]["state"] == "latent"

    reopened = ConversationStore(database)
    duplicate = reopened.register_style_preference("CONCISE ANSWERS")
    assert duplicate == preference
    assert len(reopened.list_preferences()) == 1
    assert len(reopened.list_preference_events()) == 1
    assert seeded_style_preference_value(
        preference["seed"], "concise answers"
    ) == preference["initial_value"]


def test_explicit_style_rating_is_audited_and_idempotent(tmp_path) -> None:
    store = ConversationStore(tmp_path / "explicit-preferences.sqlite3")
    preference = store.register_style_preference("formal tone")

    rated = store.set_style_preference_rating(preference["id"], value=4)
    assert rated is not None
    assert rated["value"] == 4
    assert rated["state"] == "explicit"
    assert rated["source"] == "explicit_feedback"
    assert rated["initial_value"] == preference["initial_value"]

    events = store.list_preference_events()
    assert len(events) == 2
    assert events[0]["previous_value"] == preference["initial_value"]
    assert events[0]["previous_state"] == "latent"
    assert events[0]["value"] == 4
    assert events[0]["state"] == "explicit"

    unchanged = store.set_style_preference_rating(preference["id"], value=4)
    assert unchanged == rated
    assert len(store.list_preference_events()) == 2
    assert store.preference_stats() == {"items": 1, "explicit_items": 1}

    with pytest.raises(ValueError, match="integer from 1 to 4"):
        store.set_style_preference_rating(preference["id"], value=5)


def test_style_preference_keys_and_seed_values_are_validated() -> None:
    with pytest.raises(ValueError, match="1 to 120"):
        normalize_style_preference_key("   ")
    with pytest.raises(ValueError, match="1 to 120"):
        normalize_style_preference_key("x" * 121)
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        seeded_style_preference_value(-1, "concise")


def test_inertia_requires_valid_classifier_and_ten_consistent_signals() -> None:
    blocked = evaluate_personality_update(
        2,
        [PersonalitySignal(4, 0.9)],
        classifier_validated=False,
    )
    assert blocked.status == "classifier_not_validated"

    insufficient = evaluate_personality_update(
        2,
        [PersonalitySignal(4, 0.9) for _ in range(9)],
        classifier_validated=True,
    )
    assert insufficient.status == "insufficient_signals"
    assert insufficient.consecutive_signals == 9

    eligible = evaluate_personality_update(
        2,
        [PersonalitySignal(4, 0.9) for _ in range(10)],
        classifier_validated=True,
    )
    assert eligible.status == "eligible"
    assert eligible.predicted_value == 4


def test_inertia_rejects_conflict_low_confidence_and_small_margin() -> None:
    conflicting = evaluate_personality_update(
        2,
        [
            *[PersonalitySignal(4, 0.9) for _ in range(9)],
            PersonalitySignal(1, 0.9),
        ],
        classifier_validated=True,
    )
    assert conflicting.status == "insufficient_signals"

    low_confidence = evaluate_personality_update(
        2,
        [PersonalitySignal(4, 0.69) for _ in range(10)],
        classifier_validated=True,
    )
    assert low_confidence.status == "insufficient_signals"

    small_margin = evaluate_personality_update(
        2,
        [PersonalitySignal(4, 0.89) for _ in range(10)],
        classifier_validated=True,
    )
    assert small_margin.status == "hysteresis_margin_not_met"

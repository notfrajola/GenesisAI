import pytest
from fastapi.testclient import TestClient

from genesis.api.main import create_app
from genesis.core.configuration import (
    EntityExtractorSettings,
    PersonalityClassifierSettings,
    PersonalitySettings,
    SummarizerSettings,
)


def test_style_preference_api_keeps_random_priors_latent_and_audited(
    tmp_path,
) -> None:
    app = create_app(tmp_path / "preferences-api.sqlite3")
    with TestClient(app) as client:
        assert client.get("/api/status").json()["personality_status"] == "recording_only"

        created = client.put(
            "/api/preferences/style",
            json={"key": "  concise   answers "},
        )
        assert created.status_code == 200
        preference = created.json()
        assert preference["preference_key"] == "concise answers"
        assert preference["scope"] == "interaction_style"
        assert preference["state"] == "latent"
        assert preference["source"] == "seeded_prior"
        assert preference["initial_value"] == preference["value"]
        assert 1 <= preference["value"] <= 4

        duplicate = client.put(
            "/api/preferences/style", json={"key": "CONCISE ANSWERS"}
        )
        assert duplicate.json()["id"] == preference["id"]
        assert len(client.get("/api/preference-events").json()) == 1

        rated = client.put(
            f"/api/preferences/{preference['id']}/rating", json={"value": 4}
        )
        assert rated.status_code == 200
        assert rated.json()["state"] == "explicit"
        assert rated.json()["source"] == "explicit_feedback"
        audit = client.get("/api/preference-events").json()
        assert len(audit) == 2
        explicit_event = next(event for event in audit if event["state"] == "explicit")
        assert explicit_event["previous_state"] == "latent"

        assert (
            client.put(
                f"/api/preferences/{preference['id']}/rating",
                json={"value": 5},
            ).status_code
            == 422
        )
        assert (
            client.put(
                "/api/preferences/style", json={"key": "   "}
            ).status_code
            == 422
        )

        summary = client.get("/api/dashboard/summary").json()
        assert summary["activity"]["preferences"] == 1
        assert summary["personality"] == {
            "status": "recording_only",
            "enabled": False,
            "registered_preferences": 1,
            "explicit_preferences": 1,
            "topics_enabled": False,
            "random_priors_active": False,
        }

        conversation = client.post("/api/conversations", json={}).json()
        message = client.post(
            f"/api/conversations/{conversation['id']}/messages",
            json={"content": "Please answer concisely."},
        ).json()
        assert message["generation"]["status"] == "disabled"


def test_personality_cannot_be_enabled_before_classifier_validation(
    tmp_path, monkeypatch
) -> None:
    import genesis.api.main as api_module

    monkeypatch.setattr(
        api_module,
        "load_personality_settings",
        lambda: PersonalitySettings(
            enabled=True,
            preference_scale_min=1,
            preference_scale_max=4,
            high_inertia=True,
            minimum_consistent_signals=10,
            minimum_signal_confidence=0.7,
            hysteresis_margin=0.2,
        ),
    )
    app = create_app(tmp_path / "personality-disabled.sqlite3")

    with pytest.raises(ValueError, match="classifier is trained and validated"), TestClient(app):
        pass


def test_summarizer_cannot_be_enabled_before_validation(
    tmp_path, monkeypatch
) -> None:
    import genesis.api.main as api_module

    monkeypatch.setattr(
        api_module,
        "load_summarizer_settings",
        lambda: SummarizerSettings(
            enabled=True,
            independent_model=True,
            can_consolidate_memories=False,
        ),
    )
    app = create_app(tmp_path / "summarizer-disabled.sqlite3")

    with pytest.raises(ValueError, match="remain disabled"), TestClient(app):
        pass


def test_personality_classifier_cannot_be_enabled_before_validation(
    tmp_path, monkeypatch
) -> None:
    import genesis.api.main as api_module

    monkeypatch.setattr(
        api_module,
        "load_personality_classifier_settings",
        lambda: PersonalityClassifierSettings(
            enabled=True,
            validated=False,
            can_infer_topics=True,
            can_infer_style=True,
        ),
    )
    app = create_app(tmp_path / "classifier-disabled.sqlite3")

    with pytest.raises(ValueError, match="validated checkpoint"), TestClient(app):
        pass


def test_entity_extractor_cannot_be_enabled_before_validation(
    tmp_path, monkeypatch
) -> None:
    import genesis.api.main as api_module

    monkeypatch.setattr(
        api_module,
        "load_entity_extractor_settings",
        lambda: EntityExtractorSettings(
            enabled=True,
            validated=False,
            can_write_entities=False,
        ),
    )
    app = create_app(tmp_path / "entity-extractor-disabled.sqlite3")

    with pytest.raises(ValueError, match="validated checkpoint"), TestClient(app):
        pass


def test_personality_inference_is_audited_and_never_mutates_preference(tmp_path) -> None:
    app = create_app(tmp_path / "personality-inference.sqlite3")
    with TestClient(app) as client:
        preference = client.put(
            "/api/preferences/style",
            json={"key": "tone"},
        ).json()
        original_value = preference["value"]

        result = client.put(
            f"/api/preferences/{preference['id']}/inference",
            json={"predicted_value": 4, "confidence": 0.9},
        )
        assert result.status_code == 200
        assert result.json()["status"] == "classifier_not_validated"

        listed = client.get("/api/personality-inference-signals").json()
        assert listed[0]["preference_id"] == preference["id"]
        assert listed[0]["decision_status"] == "classifier_not_validated"

        unchanged = client.get("/api/preferences").json()[0]
        assert unchanged["value"] == original_value

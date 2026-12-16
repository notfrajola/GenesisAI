from fastapi.testclient import TestClient

from genesis.api.main import create_app


def test_conversations_keep_separate_histories_and_do_not_fake_generation(tmp_path) -> None:
    database_path = tmp_path / "conversations.sqlite3"
    app = create_app(database_path)
    with TestClient(app) as client:
        api_status = client.get("/api/status").json()
        assert api_status["generation_enabled"] is False
        assert api_status["training_enabled"] is False
        first = client.post("/api/conversations", json={"title": "Chat um"})
        second = client.post("/api/conversations", json={"title": "Chat dois"})
        assert first.status_code == 201
        assert second.status_code == 201

        first_id = first.json()["id"]
        second_id = second.json()["id"]
        first_message = client.post(
            f"/api/conversations/{first_id}/messages",
            json={"content": "Mensagem do primeiro chat"},
        )
        second_message = client.post(
            f"/api/conversations/{second_id}/messages",
            json={"content": "Mensagem do segundo chat"},
        )
        assert first_message.status_code == 201
        assert first_message.json()["generation"]["status"] == "disabled"
        assert second_message.status_code == 201

        first_detail = client.get(f"/api/conversations/{first_id}").json()
        second_detail = client.get(f"/api/conversations/{second_id}").json()
        assert [message["content"] for message in first_detail["messages"]] == [
            "Mensagem do primeiro chat"
        ]
        assert [message["content"] for message in second_detail["messages"]] == [
            "Mensagem do segundo chat"
        ]

    restarted_app = create_app(database_path)
    with TestClient(restarted_app) as client:
        persisted = client.get(f"/api/conversations/{first_id}").json()
        assert persisted["message_count"] == 1
        assert persisted["messages"][0]["content"] == "Mensagem do primeiro chat"


def test_explicit_correction_is_recorded_but_not_trained(tmp_path) -> None:
    app = create_app(tmp_path / "corrections.sqlite3")
    with TestClient(app) as client:
        conversation = client.post("/api/conversations", json={}).json()
        assistant_message = app.state.conversation_store.add_assistant_message(
            conversation["id"], "Resposta gerada"
        )
        assert assistant_message is not None

        response = client.post(
            f"/api/messages/{assistant_message['id']}/corrections",
            json={"content": "Resposta corrigida explicitamente"},
        )
        assert response.status_code == 201
        assert response.json()["status"] == "recorded_not_trained"

        detail = client.get(f"/api/conversations/{conversation['id']}").json()
        assert detail["messages"][0]["corrections"][0]["corrected_content"] == (
            "Resposta corrigida explicitamente"
        )


def test_correction_rejects_user_message_and_unknown_message(tmp_path) -> None:
    app = create_app(tmp_path / "invalid-corrections.sqlite3")
    with TestClient(app) as client:
        conversation = client.post("/api/conversations", json={}).json()
        user_message = client.post(
            f"/api/conversations/{conversation['id']}/messages",
            json={"content": "Mensagem do usuario"},
        ).json()["message"]

        invalid_target = client.post(
            f"/api/messages/{user_message['id']}/corrections",
            json={"content": "Nao pode corrigir mensagem do usuario"},
        )
        missing_target = client.post(
            "/api/messages/missing-message/corrections",
            json={"content": "Alvo inexistente"},
        )
        assert invalid_target.status_code == 409
        assert missing_target.status_code == 404


def test_unknown_conversation_returns_not_found(tmp_path) -> None:
    app = create_app(tmp_path / "missing-conversation.sqlite3")
    with TestClient(app) as client:
        response = client.post(
            "/api/conversations/missing/messages",
            json={"content": "Mensagem"},
        )
        assert response.status_code == 404

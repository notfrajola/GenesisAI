from fastapi.testclient import TestClient

from genesis.api import dashboard as dashboard_module
from genesis.api.main import create_app


def test_dashboard_serves_assets_and_real_local_activity(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        dashboard_module,
        "_system_memory",
        lambda: {
            "status": "available",
            "total_bytes": 1000,
            "available_bytes": 400,
            "used_bytes": 600,
            "used_percent": 60.0,
        },
    )
    monkeypatch.setattr(
        dashboard_module,
        "_gpu_memory",
        lambda: {
            "status": "unavailable",
            "reason": "No CUDA device",
            "device_name": None,
            "total_bytes": None,
            "used_bytes": None,
            "used_percent": None,
            "utilization_percent": None,
        },
    )
    app = create_app(tmp_path / "dashboard.sqlite3")

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Genesis — Dashboard" in page.text
        assert 'id="view-conversations"' in page.text
        assert 'id="chat-form-0"' in page.text
        assert 'id="chat-form-1"' in page.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        client.post("/api/conversations", json={"title": "Teste local"})
        summary = client.get("/api/dashboard/summary").json()
        assert summary["activity"]["conversations"] == 1
        assert summary["activity"]["timeline"][0]["title"] == "Conversa: Teste local"
        assert summary["resources"]["ram"]["used_percent"] == 60.0
        assert summary["core"]["parameter_count"] is None
        assert summary["learning"]["replay_buffer"]["items"] == 0
        assert summary["learning"]["replay_buffer"]["capacity"] == 10_000

        with client.websocket_connect("/ws/dashboard") as websocket:
            websocket.send_text("refresh")
            live_summary = websocket.receive_json()
            assert live_summary["activity"]["conversations"] == 1

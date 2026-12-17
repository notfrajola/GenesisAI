import pytest
from fastapi.testclient import TestClient

from genesis.api.conversation_store import ConversationStore
from genesis.api.main import create_app
from genesis.core.configuration import GenesisConfig
from genesis.evolution.proposals import (
    create_structural_proposal,
    estimate_parameter_count,
)


def test_expansion_and_pruning_proposals_are_safe_and_measurable() -> None:
    baseline = GenesisConfig()
    expansion = create_structural_proposal(
        baseline,
        operation="expand",
        target="layers",
        hypothesis="Mais profundidade pode melhorar continuacao.",
        justification="Variacao isolada com rollback.",
    )
    assert expansion.variant_config.layers == baseline.layers + 1
    assert expansion.variant_parameters > expansion.baseline_parameters

    pruning = create_structural_proposal(
        baseline,
        operation="prune",
        target="width",
        hypothesis="Menor largura pode preservar a tarefa.",
        justification="Variacao isolada com baseline.",
    )
    assert pruning.variant_config.width < baseline.width
    assert pruning.variant_parameters < pruning.baseline_parameters
    assert pruning.variant_config.width % pruning.variant_config.heads == 0

    with pytest.raises(ValueError, match="operation must be"):
        create_structural_proposal(
            baseline,
            operation="replace",
            target="layers",
            hypothesis="invalida",
            justification="invalida",
        )


def test_parameter_estimate_matches_real_network() -> None:
    from genesis.core.neural_network import GenesisNetwork

    config = GenesisConfig()
    assert estimate_parameter_count(config) == GenesisNetwork(config).parameter_count()


def test_evolution_proposals_require_baseline_and_validation(tmp_path) -> None:
    store = ConversationStore(tmp_path / "evolution.sqlite3")
    baseline = GenesisConfig()
    proposal = create_structural_proposal(
        baseline,
        operation="expand",
        target="layers",
        hypothesis="Teste",
        justification="Comparacao segura.",
    )
    rejected = store.create_evolution_proposal(
        proposal,
        baseline_checkpoint_present=False,
        comparative_validation_present=True,
    )
    assert rejected["status"] == "rejected"

    proposed = store.create_evolution_proposal(
        proposal,
        baseline_checkpoint_present=True,
        comparative_validation_present=True,
    )
    assert proposed["status"] == "proposed"
    accepted = store.decide_evolution_proposal(
        str(proposed["id"]),
        decision="accept",
    )
    assert accepted is not None
    assert accepted["status"] == "accepted"

    rollback = store.decide_evolution_proposal(
        str(proposed["id"]),
        decision="rollback",
    )
    assert rollback is not None
    assert rollback["status"] == "rolled_back"
    assert len(store.list_evolution_proposals()) == 2


def test_evolution_api_is_proposals_only(tmp_path) -> None:
    app = create_app(tmp_path / "evolution-api.sqlite3")
    with TestClient(app) as client:
        assert client.get("/api/status").json()["evolution_status"] == "proposals_only"
        created = client.put(
            "/api/evolution/proposals",
            json={
                "operation": "prune",
                "target": "width",
                "hypothesis": "Reduzir largura",
                "justification": "Testar reversao",
                "baseline_checkpoint_present": True,
                "comparative_validation_present": True,
            },
        )
        assert created.status_code == 200
        proposal = created.json()
        assert proposal["status"] == "proposed"
        assert proposal["baseline_parameters"] > proposal["variant_parameters"]

        accepted = client.put(
            f"/api/evolution/proposals/{proposal['id']}/decision",
            json={"decision": "accept"},
        )
        assert accepted.status_code == 200
        assert accepted.json()["status"] == "accepted"
        assert len(client.get("/api/evolution/proposals").json()) == 1

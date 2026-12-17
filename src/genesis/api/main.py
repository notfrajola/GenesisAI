import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, TypeGuard

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, field_validator

from genesis import __version__
from genesis.api.conversation_store import (
    ConversationStore,
    EpisodicMemoryStateError,
    InvalidCorrectionTarget,
    InvalidTrainingEventDecision,
)
from genesis.api.dashboard import build_dashboard_snapshot
from genesis.core.configuration import (
    GenesisConfig,
    load_active_episode_limit,
    load_entity_extractor_settings,
    load_episodic_memory_enabled,
    load_evolution_settings,
    load_model_config,
    load_moral_enabled,
    load_personality_classifier_settings,
    load_personality_settings,
    load_replay_buffer_size,
    load_summarizer_settings,
)
from genesis.moral.constants import (
    MIN_MORAL_CONTENT_GROUPS,
    MIN_MORAL_TRAINING_EXAMPLES,
    MORAL_VALIDATION_SUITE,
)
from genesis.moral.features import build_moral_features

STATIC_DIR = Path(__file__).with_name("static")
MAX_CHAT_GENERATION_BYTES = 32


def _is_numeric_score(value: object) -> TypeGuard[int | float]:
    return type(value) in (int, float)


def _moral_candidate_is_valid(
    evaluation: dict[str, str | int | float],
) -> bool:
    if evaluation.get("suite") != MORAL_VALIDATION_SUITE:
        return False

    training_examples = evaluation.get("training_examples")
    validation_examples = evaluation.get("validation_examples")
    content_groups = evaluation.get("content_groups")
    if (
        type(training_examples) is not int
        or training_examples < 1
        or type(validation_examples) is not int
        or validation_examples < 2
        or training_examples + validation_examples < MIN_MORAL_TRAINING_EXAMPLES
        or type(content_groups) is not int
        or content_groups < MIN_MORAL_CONTENT_GROUPS
    ):
        return False

    baseline_mae = evaluation.get("baseline_validation_mae")
    candidate_mae = evaluation.get("candidate_validation_mae")
    if not _is_numeric_score(baseline_mae) or not _is_numeric_score(candidate_mae):
        return False
    return (
        0 <= candidate_mae <= 1
        and 0 <= baseline_mae <= 1
        and candidate_mae < baseline_mae - 1e-6
    )


class ConversationCreate(BaseModel):
    title: str = Field(default="Nova conversa", min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("O titulo nao pode ficar vazio.")
        return value


class TextSubmission(BaseModel):
    content: str = Field(min_length=1, max_length=16_000)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("O texto nao pode ficar vazio.")
        return value


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class CorrectionRecord(BaseModel):
    id: str
    message_id: str
    corrected_content: str
    created_at: str
    status: Literal["recorded_not_trained"]
    training_event_id: str | None = None
    training_event_status: Literal[
        "pending_review", "approved", "rejected", "ineligible"
    ] | None = None
    replay_buffered: bool = False


class TrainingEventRecord(BaseModel):
    id: str
    correction_id: str
    conversation_id: str
    source_user_message_id: str | None
    source_assistant_message_id: str
    source_kind: Literal["explicit_correction"]
    prompt_snapshot: str | None
    target_text: str
    status: Literal["pending_review", "approved", "rejected", "ineligible"]
    created_at: str
    reviewed_at: str | None
    replay_buffered: bool


class ReplayExampleRecord(BaseModel):
    training_event_id: str
    correction_id: str
    source_user_message_id: str
    source_assistant_message_id: str
    prompt_snapshot: str
    target_text: str
    enqueued_at: str


class EpisodicMemoryRecord(BaseModel):
    id: str
    conversation_id: str
    created_at: str
    source_id: str
    source_kind: Literal["message", "correction"]
    role: Literal["user", "assistant", "correction"]
    content: str
    archived_at: str | None


class SemanticMemoryRecord(BaseModel):
    id: str
    conversation_id: str
    summary: str
    source_episode_ids: list[str]
    checkpoint_id: str | None
    policy_version: str
    archived_at: str | None
    created_at: str
    updated_at: str


class ConsolidateMemoryRequest(BaseModel):
    memory_ids: list[str] = Field(min_length=1)


class MemoryRetentionEventRecord(BaseModel):
    id: str
    episodic_memory_id: str
    action: Literal["archived", "restored"]
    policy_version: str
    reason: str
    actor: Literal["retention_policy", "user"]
    created_at: str


class MoralAssessmentRequest(BaseModel):
    retention_priority: int = Field(strict=True, ge=0, le=100)
    sensitive: StrictBool


class MoralAssessmentRecord(BaseModel):
    episodic_memory_id: str
    retention_priority: int
    sensitive: bool
    recurrence_count_at_rating: int
    correction_status_at_rating: Literal[
        "pending_review", "approved", "rejected", "ineligible"
    ] | None
    created_at: str
    updated_at: str


class MoralFeedbackEventRecord(BaseModel):
    id: str
    episodic_memory_id: str
    previous_priority: int | None
    retention_priority: int
    previous_sensitive: bool | None
    sensitive: bool
    created_at: str


class MoralPriorityRecord(BaseModel):
    episodic_memory_id: str
    retention_priority: float = Field(ge=0, le=100)
    sensitive: bool
    review_required: bool
    model_version: str
    action_taken: Literal[False]


class StylePreferenceCreate(BaseModel):
    key: str = Field(min_length=1, max_length=120)

    @field_validator("key")
    @classmethod
    def key_must_not_be_blank(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("A preferência precisa de um nome.")
        return normalized


class StylePreferenceRating(BaseModel):
    value: int = Field(strict=True, ge=1, le=4)


class StylePreferenceRecord(BaseModel):
    id: str
    preference_key: str
    scope: Literal["interaction_style"]
    initial_value: int = Field(ge=1, le=4)
    value: int = Field(ge=1, le=4)
    state: Literal["latent", "explicit"]
    seed: int
    source: Literal["seeded_prior", "explicit_feedback"]
    created_at: str
    updated_at: str


class PreferenceEventRecord(BaseModel):
    id: str
    preference_id: str
    previous_value: int | None
    value: int
    previous_state: Literal["latent", "explicit"] | None
    state: Literal["latent", "explicit"]
    source: Literal["seeded_prior", "explicit_feedback"]
    created_at: str


class PersonalityInferenceSignal(BaseModel):
    predicted_value: int = Field(strict=True, ge=1, le=4)
    confidence: float = Field(strict=True, ge=0, le=1)


class PersonalityInferenceRecord(BaseModel):
    id: str
    preference_id: str
    predicted_value: int
    confidence: float
    classifier_validated: bool
    decision_status: Literal[
        "classifier_not_validated",
        "insufficient_signals",
        "hysteresis_margin_not_met",
        "no_change",
        "eligible",
    ]
    consecutive_signals: int
    created_at: str


class EvolutionProposalCreate(BaseModel):
    operation: Literal["expand", "prune"]
    target: Literal["width", "layers"]
    hypothesis: str = Field(min_length=1)
    justification: str = Field(min_length=1)
    baseline_checkpoint_present: StrictBool
    comparative_validation_present: StrictBool


class EvolutionConfigRecord(BaseModel):
    context_bytes: int
    width: int
    heads: int
    layers: int
    ff_multiplier: int


class EvolutionProposalRecord(BaseModel):
    id: str
    format_version: int
    proposal_version: str
    operation: Literal["expand", "prune"]
    target: Literal["width", "layers"]
    hypothesis: str
    justification: str
    baseline_parameters: int
    variant_parameters: int
    baseline_config: EvolutionConfigRecord
    variant_config: EvolutionConfigRecord
    status: Literal["proposed", "rejected", "accepted", "rolled_back"]
    baseline_checkpoint_present: bool
    comparative_validation_present: bool
    created_at: str
    updated_at: str


class EvolutionProposalDecision(BaseModel):
    decision: Literal["accept", "reject", "rollback"]


class TrainingEventDecision(BaseModel):
    decision: Literal["approved", "rejected"]


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: str
    corrections: list[CorrectionRecord] = Field(default_factory=list)


class ConversationDetail(ConversationSummary):
    messages: list[MessageRecord]


class GenerationState(BaseModel):
    status: Literal["disabled", "generated"]
    reason: str


class MessageSubmissionResponse(BaseModel):
    message: MessageRecord
    assistant_message: MessageRecord | None = None
    generation: GenerationState


def _build_generation_prompt(
    messages: list[dict[str, object]], context_bytes: int
) -> str:
    suffix = b"Genesis: "
    available = context_bytes - len(suffix)
    if available < 1:
        raise ValueError("Model context is too short for the chat prompt.")
    history_parts = []
    for message in reversed(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ValueError("Conversation contains an invalid message.")
        speaker = "User" if role == "user" else "Genesis"
        segment = f"{speaker}: {content}\n".encode()
        if len(segment) > available:
            history_parts.append(segment[-available:])
            break
        history_parts.append(segment)
        available -= len(segment)
        if available == 0:
            break
    history = b"".join(reversed(history_parts))
    return (history + suffix).decode("utf-8", errors="ignore")


def _database_path() -> Path:
    configured = os.environ.get("GENESIS_DATABASE_PATH")
    return Path(configured) if configured else Path("data") / "genesis.sqlite3"


def create_app(
    database_path: Path | None = None,
    checkpoint_path: Path | None = None,
    model_config: GenesisConfig | None = None,
    moral_checkpoint_path: Path | None = None,
    personality_classifier_checkpoint_path: Path | None = None,
    entity_extractor_checkpoint_path: Path | None = None,
    summarizer_checkpoint_path: Path | None = None,
) -> FastAPI:
    configured_checkpoint = checkpoint_path
    if configured_checkpoint is None:
        configured_path = os.environ.get("GENESIS_CHECKPOINT_PATH")
        if configured_path:
            configured_checkpoint = Path(configured_path)
    configured_moral_checkpoint = moral_checkpoint_path
    if configured_moral_checkpoint is None:
        configured_path = os.environ.get("GENESIS_MORAL_CHECKPOINT_PATH")
        if configured_path:
            configured_moral_checkpoint = Path(configured_path)
    configured_personality_classifier_checkpoint = personality_classifier_checkpoint_path
    if configured_personality_classifier_checkpoint is None:
        configured_path = os.environ.get("GENESIS_PERSONALITY_CHECKPOINT_PATH")
        if configured_path:
            configured_personality_classifier_checkpoint = Path(configured_path)
    configured_entity_extractor_checkpoint = entity_extractor_checkpoint_path
    if configured_entity_extractor_checkpoint is None:
        configured_path = os.environ.get("GENESIS_ENTITY_EXTRACTOR_CHECKPOINT_PATH")
        if configured_path:
            configured_entity_extractor_checkpoint = Path(configured_path)
    configured_summarizer_checkpoint = summarizer_checkpoint_path
    if configured_summarizer_checkpoint is None:
        configured_path = os.environ.get("GENESIS_SUMMARIZER_CHECKPOINT_PATH")
        if configured_path:
            configured_summarizer_checkpoint = Path(configured_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.conversation_store = ConversationStore(
            database_path or _database_path(),
            replay_buffer_capacity=load_replay_buffer_size(),
            episodic_memory_enabled=load_episodic_memory_enabled(),
            active_episode_limit=load_active_episode_limit(),
        )
        application.state.generation_model = None
        application.state.generation_device = None
        application.state.moral_model = None
        personality_settings = load_personality_settings()
        if personality_settings.enabled:
            raise ValueError(
                "Personality effects remain disabled until a local preference "
                "classifier is trained and validated."
            )
        application.state.personality_status = "recording_only"
        personality_classifier_settings = load_personality_classifier_settings()
        if personality_classifier_settings.enabled and not personality_classifier_settings.validated:
            raise ValueError(
                "Personality classifier inference requires a validated checkpoint."
            )
        application.state.personality_classifier_status = "untrained"
        if configured_personality_classifier_checkpoint is not None:
            if not personality_classifier_settings.validated:
                raise ValueError(
                    "Set personality_classifier.validated to true before loading "
                    "a personality classifier checkpoint."
                )
            from genesis.personality.checkpoints import (
                load_personality_checkpoint,
                read_personality_checkpoint_topic_names,
            )
            from genesis.personality.classifier import LocalPersonalityClassifier
            from genesis.personality.constants import PERSONALITY_CLASSIFIER_VALIDATION_SUITE

            topic_names = read_personality_checkpoint_topic_names(
                configured_personality_classifier_checkpoint
            )
            personality_model = LocalPersonalityClassifier(
                topic_count=len(topic_names)
            ).eval()
            metadata = load_personality_checkpoint(
                personality_model,
                configured_personality_classifier_checkpoint,
            )
            personality_evaluation = metadata.evaluation
            if (
                personality_evaluation.get("suite") != PERSONALITY_CLASSIFIER_VALIDATION_SUITE
                or personality_evaluation.get("passed") != 1
            ):
                raise ValueError(
                    "Personality classifier requires an approved grouped-validation checkpoint."
                )
            application.state.personality_classifier_status = "ready"
            application.state.personality_classifier_model = personality_model
        else:
            application.state.personality_classifier_model = None
        entity_extractor_settings = load_entity_extractor_settings()
        if entity_extractor_settings.enabled and not entity_extractor_settings.validated:
            raise ValueError(
                "Entity extractor activation requires a validated checkpoint."
            )
        application.state.entity_extractor_status = "untrained"
        application.state.entity_extractor_model = None
        application.state.evolution_status = "proposals_only"
        if configured_entity_extractor_checkpoint is not None:
            if not entity_extractor_settings.validated:
                raise ValueError(
                    "Set entity_extractor.validated to true before loading "
                    "an entity extractor checkpoint."
                )
            from genesis.personality.entity_checkpoints import (
                load_entity_checkpoint,
                read_entity_checkpoint_labels,
            )
            from genesis.personality.entity_constants import (
                ENTITY_EXTRACTOR_VALIDATION_SUITE,
            )
            from genesis.personality.entity_extractor import LocalEntityExtractor

            labels = read_entity_checkpoint_labels(
                configured_entity_extractor_checkpoint
            )
            entity_model = LocalEntityExtractor(labels).eval()
            entity_metadata = load_entity_checkpoint(
                entity_model,
                configured_entity_extractor_checkpoint,
            )
            entity_evaluation = entity_metadata.evaluation
            if (
                entity_evaluation.get("suite") != ENTITY_EXTRACTOR_VALIDATION_SUITE
                or entity_evaluation.get("passed") != 1
            ):
                raise ValueError(
                    "Entity extractor requires an approved grouped-validation checkpoint."
                )
            application.state.entity_extractor_status = "ready"
            application.state.entity_extractor_model = entity_model
        evolution_settings = load_evolution_settings()
        if evolution_settings.enabled:
            raise ValueError(
                "Evolution remains disabled until baseline and comparative "
                "validation are explicitly approved."
            )
        application.state.evolution_status = "proposals_only"
        summarizer_settings = load_summarizer_settings()
        if summarizer_settings.enabled:
            raise ValueError(
                "Summarizer effects remain disabled until a local summarizer "
                "is trained and validated."
            )
        application.state.summarizer_model = None
        application.state.summarizer_status = "untrained"
        if configured_summarizer_checkpoint is not None:
            if not summarizer_settings.independent_model:
                raise ValueError("The summarizer must remain independent.")
            if summarizer_settings.can_consolidate_memories:
                raise ValueError(
                    "The summarizer must not consolidate memories automatically."
                )
            import torch

            from genesis.core.neural_network import GenesisNetwork
            from genesis.memory.checkpoints import load_summarizer_checkpoint
            from genesis.memory.constants import SUMMARIZER_VALIDATION_SUITE

            summarizer_model = GenesisNetwork().to(
                torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            ).eval()
            summarizer_metadata = load_summarizer_checkpoint(
                summarizer_model,
                configured_summarizer_checkpoint,
            )
            summarizer_evaluation = summarizer_metadata.evaluation
            baseline = summarizer_evaluation.get("baseline_validation_score")
            candidate = summarizer_evaluation.get("candidate_validation_score")
            if (
                summarizer_evaluation.get("suite") != SUMMARIZER_VALIDATION_SUITE
                or not _is_numeric_score(baseline)
                or not _is_numeric_score(candidate)
                or candidate <= baseline
            ):
                raise ValueError(
                    "Summarizer requires a checkpoint that beat the grouped "
                    "extractive baseline."
                )
            application.state.summarizer_model = summarizer_model
            application.state.summarizer_status = "ready"
            application.state.summarizer_checkpoint_id = str(
                configured_summarizer_checkpoint
            )
        moral_enabled = load_moral_enabled()
        if configured_checkpoint is not None:
            import torch

            from genesis.core.checkpoints import load_checkpoint
            from genesis.core.generation import CONTROLLED_GENERATION_SUITE
            from genesis.core.neural_network import GenesisNetwork

            config = model_config or load_model_config()
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model = GenesisNetwork(config).to(device).eval()
            checkpoint_metadata = load_checkpoint(
                model, configured_checkpoint, map_location=device
            )
            evaluation = checkpoint_metadata.evaluation
            loss_reduction = (
                evaluation.get("loss_reduction") if evaluation is not None else None
            )
            if (
                evaluation is None
                or evaluation.get("suite") != CONTROLLED_GENERATION_SUITE
                or evaluation.get("cases") != 2
                or evaluation.get("passed") != 2
                or not _is_numeric_score(loss_reduction)
                or loss_reduction < 0.20
            ):
                raise ValueError(
                    "Chat generation requires a checkpoint that passed the "
                    "controlled-generation evaluation."
                )
            application.state.generation_model = model
            application.state.generation_device = str(device)
        if configured_moral_checkpoint is not None:
            if not moral_enabled:
                raise ValueError(
                    "Set moral.enabled to true before loading a Moral checkpoint."
                )
            from genesis.moral.checkpoints import load_moral_checkpoint
            from genesis.moral.model import MoralPriorityNetwork

            moral_model = MoralPriorityNetwork().eval()
            moral_metadata = load_moral_checkpoint(
                moral_model, configured_moral_checkpoint
            )
            evaluation = moral_metadata.evaluation
            if not _moral_candidate_is_valid(evaluation):
                raise ValueError(
                    "Moral scoring requires a candidate that beat the "
                    "constant baseline on grouped holdout validation."
                )
            application.state.moral_model = moral_model
        yield

    application = FastAPI(
        title="Genesis Local API",
        version=__version__,
        description=(
            "Local-only API. Chat generation requires an explicit local checkpoint; "
            "automatic training is disabled."
        ),
        lifespan=lifespan,
    )
    application.state.generation_model = None
    application.state.generation_device = None
    application.state.moral_model = None
    application.state.personality_status = "recording_only"
    application.state.summarizer_status = "recording_only"
    application.state.summarizer_model = None
    application.state.summarizer_checkpoint_id = None
    application.state.personality_classifier_status = "untrained"
    application.state.personality_classifier_model = None
    application.state.entity_extractor_status = "untrained"
    application.state.entity_extractor_model = None
    application.state.evolution_status = "proposals_only"
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def get_store(request: Request) -> ConversationStore:
        return request.app.state.conversation_store

    @application.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health")
    async def health(request: Request) -> dict[str, str | bool]:
        return {
            "status": "ok",
            "project": "Genesis",
            "version": __version__,
            "training_enabled": False,
            "generation_enabled": request.app.state.generation_model is not None,
            "moral_evaluator_status": (
                "ready" if request.app.state.moral_model is not None else "untrained"
            ),
            "personality_status": request.app.state.personality_status,
            "summarizer_status": request.app.state.summarizer_status,
            "personality_classifier_status": request.app.state.personality_classifier_status,
            "entity_extractor_status": request.app.state.entity_extractor_status,
            "evolution_status": request.app.state.evolution_status,
        }

    @application.get("/api/status")
    async def api_status(request: Request) -> dict[str, str | bool]:
        return {
            "status": "ok",
            "generation_enabled": request.app.state.generation_model is not None,
            "training_enabled": False,
            "moral_evaluator_status": (
                "ready" if request.app.state.moral_model is not None else "untrained"
            ),
            "personality_status": request.app.state.personality_status,
            "summarizer_status": request.app.state.summarizer_status,
            "personality_classifier_status": request.app.state.personality_classifier_status,
            "entity_extractor_status": request.app.state.entity_extractor_status,
            "evolution_status": request.app.state.evolution_status,
        }

    @application.get("/api/dashboard/summary")
    async def dashboard_summary(
        request: Request,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        return build_dashboard_snapshot(
            store,
            request.app.state.generation_model,
            request.app.state.generation_device,
            request.app.state.moral_model,
        )

    @application.websocket("/ws/dashboard")
    async def dashboard_updates(websocket: WebSocket) -> None:
        await websocket.accept()
        store: ConversationStore = websocket.app.state.conversation_store
        try:
            while True:
                await websocket.receive_text()
                await websocket.send_json(
                    build_dashboard_snapshot(
                        store,
                        websocket.app.state.generation_model,
                        websocket.app.state.generation_device,
                        websocket.app.state.moral_model,
                    )
                )
        except WebSocketDisconnect:
            return

    @application.get("/api/conversations", response_model=list[ConversationSummary])
    async def list_conversations(
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> list[dict[str, str | int]]:
        return store.list_conversations()

    @application.post(
        "/api/conversations",
        response_model=ConversationSummary,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_conversation(
        request: ConversationCreate,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, str | int]:
        return store.create_conversation(request.title)

    @application.get(
        "/api/conversations/{conversation_id}",
        response_model=ConversationDetail,
    )
    async def get_conversation(
        conversation_id: str,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        conversation = store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversa nao encontrada.")
        return conversation

    @application.post(
        "/api/conversations/{conversation_id}/messages",
        response_model=MessageSubmissionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def add_user_message(
        conversation_id: str,
        request: TextSubmission,
        http_request: Request,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        message = store.add_user_message(conversation_id, request.content)
        if message is None:
            raise HTTPException(status_code=404, detail="Conversa nao encontrada.")
        model = http_request.app.state.generation_model
        if model is not None:
            from genesis.core.generation import generate_text

            conversation = store.get_conversation(conversation_id)
            if conversation is None:
                raise HTTPException(
                    status_code=404, detail="Conversa nao encontrada."
                )
            messages = conversation["messages"]
            if not isinstance(messages, list):
                raise RuntimeError("Persisted conversation messages have an invalid shape.")
            prompt = _build_generation_prompt(messages, model.config.context_bytes)
            generated_content = generate_text(
                model, prompt, max_new_bytes=MAX_CHAT_GENERATION_BYTES
            )
            assistant_message = store.add_assistant_message(
                conversation_id,
                generated_content,
                prompt_snapshot=prompt,
                reply_to_message_id=message["id"],
            )
            if assistant_message is None:
                raise HTTPException(
                    status_code=404, detail="Conversa nao encontrada."
                )
            return {
                "message": {**message, "corrections": []},
                "assistant_message": {**assistant_message, "corrections": []},
                "generation": {
                    "status": "generated",
                    "reason": (
                        "Resposta experimental de checkpoint local (32 bytes); "
                        "nao demonstra capacidade conversacional geral e nao treinou o modelo."
                    ),
                },
            }
        return {
            "message": {**message, "corrections": []},
            "generation": {
                "status": "disabled",
                "reason": "O Genesis ainda nao possui geracao de chat habilitada.",
            },
        }

    @application.post(
        "/api/messages/{message_id}/corrections",
        response_model=CorrectionRecord,
        status_code=status.HTTP_201_CREATED,
    )
    async def add_correction(
        message_id: str,
        request: TextSubmission,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        try:
            correction = store.add_correction(message_id, request.content)
        except InvalidCorrectionTarget as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if correction is None:
            raise HTTPException(status_code=404, detail="Mensagem nao encontrada.")
        return correction

    @application.get(
        "/api/training-events",
        response_model=list[TrainingEventRecord],
    )
    async def list_training_events(
        store: Annotated[ConversationStore, Depends(get_store)],
        status_filter: Annotated[
            Literal["pending_review", "approved", "rejected", "ineligible"] | None,
            Query(alias="status"),
        ] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> list[dict[str, object]]:
        return store.list_training_events(status=status_filter, limit=limit)

    @application.post(
        "/api/training-events/{event_id}/review",
        response_model=TrainingEventRecord,
    )
    async def review_training_event(
        event_id: str,
        request: TrainingEventDecision,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        try:
            event = store.review_training_event(event_id, request.decision)
        except InvalidTrainingEventDecision as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if event is None:
            raise HTTPException(status_code=404, detail="Evento de treino nao encontrado.")
        return event

    @application.get(
        "/api/replay-buffer",
        response_model=list[ReplayExampleRecord],
    )
    async def list_replay_buffer(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> list[dict[str, object]]:
        return store.list_replay_examples(limit=limit)

    @application.get(
        "/api/episodic-memories",
        response_model=list[EpisodicMemoryRecord],
    )
    async def list_episodic_memories(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
        include_archived: bool = False,
    ) -> list[dict[str, object]]:
        return store.list_episodic_memories(
            limit=limit,
            offset=offset,
            include_archived=include_archived,
        )

    @application.post(
        "/api/episodic-memories/{memory_id}/restore",
        response_model=EpisodicMemoryRecord,
    )
    async def restore_episodic_memory(
        memory_id: str,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        try:
            memory = store.restore_episodic_memory(memory_id)
        except EpisodicMemoryStateError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if memory is None:
            raise HTTPException(status_code=404, detail="Memória episódica não encontrada.")
        return memory

    @application.post(
        "/api/memory/consolidate",
        response_model=SemanticMemoryRecord,
    )
    async def consolidate_episodic_memories(
        request: ConsolidateMemoryRequest,
        request_obj: Request,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        if request_obj.app.state.summarizer_status != "ready":
            raise HTTPException(
                status_code=503,
                detail="Resumidor local não está pronto ou validado.",
            )
        settings = load_summarizer_settings()
        if not settings.enabled or not settings.can_consolidate_memories:
            raise HTTPException(
                status_code=409,
                detail="Consolidação automática não está habilitada.",
            )
        memories = store.list_episodic_memories(
            limit=500,
            include_archived=True,
        )
        by_id = {str(memory["id"]): str(memory["content"]) for memory in memories}
        missing = [memory_id for memory_id in request.memory_ids if memory_id not in by_id]
        if missing:
            raise HTTPException(
                status_code=404,
                detail="Uma ou mais memórias episódicas não foram encontradas.",
            )
        source = "\n".join(by_id[memory_id] for memory_id in request.memory_ids)
        from genesis.memory.training import generate_summary

        summary = generate_summary(
            request_obj.app.state.summarizer_model,
            source,
        )
        if not summary.strip():
            raise HTTPException(
                status_code=422,
                detail="O resumidor não produziu um resumo válido.",
            )
        try:
            result = store.consolidate_episodic_memories(
                request.memory_ids,
                summary=summary,
                checkpoint_id=request_obj.app.state.summarizer_checkpoint_id,
            )
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Uma ou mais memórias episódicas não estão ativos.",
            )
        return result

    @application.get(
        "/api/semantic-memories",
        response_model=list[SemanticMemoryRecord],
    )
    async def list_semantic_memories(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, object]]:
        return store.list_semantic_memories(limit=limit, offset=offset)

    @application.post(
        "/api/semantic-memories/{semantic_id}/restore",
        response_model=SemanticMemoryRecord,
    )
    async def restore_semantic_memory(
        semantic_id: str,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        try:
            result = store.restore_semantic_memory(semantic_id)
        except EpisodicMemoryStateError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Memória semântica não encontrada.",
            )
        return result

    @application.put(
        "/api/episodic-memories/{memory_id}/moral-assessment",
        response_model=MoralAssessmentRecord,
    )
    async def set_moral_assessment(
        memory_id: str,
        request: MoralAssessmentRequest,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        assessment = store.set_moral_assessment(
            memory_id,
            retention_priority=request.retention_priority,
            sensitive=request.sensitive,
        )
        if assessment is None:
            raise HTTPException(
                status_code=404, detail="Memória episódica não encontrada."
            )
        return assessment

    @application.get(
        "/api/episodic-memories/{memory_id}/moral-priority",
        response_model=MoralPriorityRecord,
    )
    async def get_moral_priority(
        memory_id: str,
        request: Request,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        moral_model = request.app.state.moral_model
        if moral_model is None:
            raise HTTPException(
                status_code=503,
                detail="O avaliador Moral ainda nao possui candidato treinado e validado.",
            )
        from genesis.moral.model import MORAL_MODEL_VERSION

        features_row = store.get_moral_features(memory_id)
        if features_row is None:
            raise HTTPException(
                status_code=404, detail="Memória episódica não encontrada."
            )
        created_at = features_row["created_at"]
        recurrence_count = features_row["recurrence_count"]
        source_kind = features_row["source_kind"]
        correction_status = features_row["correction_status"]
        if (
            not isinstance(created_at, str)
            or type(recurrence_count) is not int
            or not isinstance(source_kind, str)
            or (
                correction_status is not None
                and not isinstance(correction_status, str)
            )
        ):
            raise RuntimeError("Stored Moral features have invalid database values.")
        features = build_moral_features(
            created_at=created_at,
            reference_time=datetime.now(UTC),
            recurrence_count=recurrence_count,
            source_kind=source_kind,
            correction_status=correction_status,
        )
        import torch

        with torch.inference_mode():
            score = float(
                moral_model(torch.tensor([features], dtype=torch.float32)).item()
                * 100
            )
        sensitive = bool(features_row["sensitive"])
        return {
            "episodic_memory_id": memory_id,
            "retention_priority": round(score, 2),
            "sensitive": sensitive,
            "review_required": sensitive,
            "model_version": MORAL_MODEL_VERSION,
            "action_taken": False,
        }

    @application.get(
        "/api/moral-feedback-events",
        response_model=list[MoralFeedbackEventRecord],
    )
    async def list_moral_feedback_events(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, object]]:
        return store.list_moral_feedback_events(limit=limit, offset=offset)

    @application.get(
        "/api/preferences",
        response_model=list[StylePreferenceRecord],
    )
    async def list_preferences(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, object]]:
        return store.list_preferences(limit=limit, offset=offset)

    @application.put(
        "/api/preferences/style",
        response_model=StylePreferenceRecord,
    )
    async def register_style_preference(
        request: StylePreferenceCreate,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        return store.register_style_preference(request.key)

    @application.put(
        "/api/preferences/{preference_id}/rating",
        response_model=StylePreferenceRecord,
    )
    async def rate_style_preference(
        preference_id: str,
        request: StylePreferenceRating,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        preference = store.set_style_preference_rating(
            preference_id, value=request.value
        )
        if preference is None:
            raise HTTPException(
                status_code=404, detail="Preferência não encontrada."
            )
        return preference

    @application.get(
        "/api/preference-events",
        response_model=list[PreferenceEventRecord],
    )
    async def list_preference_events(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, object]]:
        return store.list_preference_events(limit=limit, offset=offset)

    @application.put(
        "/api/preferences/{preference_id}/inference",
    )
    async def record_personality_inference(
        preference_id: str,
        request: PersonalityInferenceSignal,
        request_obj: Request,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        result = store.record_personality_inference(
            preference_id,
            predicted_value=request.predicted_value,
            confidence=request.confidence,
            classifier_validated=(
                request_obj.app.state.personality_classifier_status == "ready"
            ),
        )
        if result is None:
            raise HTTPException(
                status_code=404, detail="Preferência não encontrada."
            )
        return result

    @application.get(
        "/api/personality-inference-signals",
        response_model=list[PersonalityInferenceRecord],
    )
    async def list_personality_inference_signals(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, object]]:
        return store.list_personality_inference_signals(
            limit=limit,
            offset=offset,
        )

    @application.put(
        "/api/evolution/proposals",
        response_model=EvolutionProposalRecord,
    )
    async def create_evolution_proposal(
        request: EvolutionProposalCreate,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        from genesis.evolution.proposals import create_structural_proposal

        baseline = load_model_config()
        proposal = create_structural_proposal(
            baseline,
            operation=request.operation,
            target=request.target,
            hypothesis=request.hypothesis,
            justification=request.justification,
        )
        return store.create_evolution_proposal(
            proposal,
            baseline_checkpoint_present=request.baseline_checkpoint_present,
            comparative_validation_present=request.comparative_validation_present,
        )

    @application.get(
        "/api/evolution/proposals",
        response_model=list[EvolutionProposalRecord],
    )
    async def list_evolution_proposals(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, object]]:
        return store.list_evolution_proposals(limit=limit, offset=offset)

    @application.put(
        "/api/evolution/proposals/{proposal_id}/decision",
        response_model=EvolutionProposalRecord,
    )
    async def decide_evolution_proposal(
        proposal_id: str,
        request: EvolutionProposalDecision,
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        result = store.decide_evolution_proposal(
            proposal_id,
            decision=request.decision,
        )
        if result is None:
            raise HTTPException(
                status_code=404, detail="Proposta de evolução não encontrada."
            )
        return result

    @application.get(
        "/api/memory-retention-events",
        response_model=list[MemoryRetentionEventRecord],
    )
    async def list_memory_retention_events(
        store: Annotated[ConversationStore, Depends(get_store)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[dict[str, object]]:
        return store.list_memory_retention_events(limit=limit, offset=offset)

    return application


app = create_app()

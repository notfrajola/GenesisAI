import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from genesis import __version__
from genesis.api.conversation_store import ConversationStore, InvalidCorrectionTarget
from genesis.api.dashboard import build_dashboard_snapshot

STATIC_DIR = Path(__file__).with_name("static")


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
    status: Literal["disabled"]
    reason: str


class MessageSubmissionResponse(BaseModel):
    message: MessageRecord
    generation: GenerationState


def _database_path() -> Path:
    configured = os.environ.get("GENESIS_DATABASE_PATH")
    return Path(configured) if configured else Path("data") / "genesis.sqlite3"


def create_app(database_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.conversation_store = ConversationStore(
            database_path or _database_path()
        )
        yield

    application = FastAPI(
        title="Genesis Local API",
        version=__version__,
        description=(
            "Local-only dashboard and conversation API. Chat generation and automatic "
            "training are not enabled."
        ),
        lifespan=lifespan,
    )
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def get_store(request: Request) -> ConversationStore:
        return request.app.state.conversation_store

    @application.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health")
    async def health() -> dict[str, str | bool]:
        return {
            "status": "ok",
            "project": "Genesis",
            "version": __version__,
            "training_enabled": False,
            "generation_enabled": False,
        }

    @application.get("/api/status")
    async def api_status() -> dict[str, str | bool]:
        return {
            "status": "ok",
            "generation_enabled": False,
            "training_enabled": False,
        }

    @application.get("/api/dashboard/summary")
    async def dashboard_summary(
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        return build_dashboard_snapshot(store)

    @application.websocket("/ws/dashboard")
    async def dashboard_updates(websocket: WebSocket) -> None:
        await websocket.accept()
        store: ConversationStore = websocket.app.state.conversation_store
        try:
            while True:
                await websocket.receive_text()
                await websocket.send_json(build_dashboard_snapshot(store))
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
        store: Annotated[ConversationStore, Depends(get_store)],
    ) -> dict[str, object]:
        message = store.add_user_message(conversation_id, request.content)
        if message is None:
            raise HTTPException(status_code=404, detail="Conversa nao encontrada.")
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
    ) -> dict[str, str]:
        try:
            correction = store.add_correction(message_id, request.content)
        except InvalidCorrectionTarget as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if correction is None:
            raise HTTPException(status_code=404, detail="Mensagem nao encontrada.")
        return correction

    return application


app = create_app()

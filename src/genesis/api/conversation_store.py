"""SQLite persistence for local conversations and explicit corrections."""
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class InvalidCorrectionTarget(ValueError):
    """Raised when a correction does not reference an assistant message."""


class ConversationStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_conversation_created
                    ON messages(conversation_id, created_at, id);
                CREATE TABLE IF NOT EXISTS corrections (
                    id TEXT PRIMARY KEY,
                    message_id TEXT NOT NULL REFERENCES messages(id),
                    corrected_content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS corrections_message_created
                    ON corrections(message_id, created_at, id);
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def create_conversation(self, title: str) -> dict[str, str | int]:
        conversation_id = str(uuid4())
        now = self._now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, title, now, now),
            )
        return {
            "id": conversation_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def list_conversations(self) -> list[dict[str, str | int]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) AS message_count
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.created_at, c.id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, object] | None:
        with self._connection() as connection:
            conversation = connection.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                return None
            messages = connection.execute(
                """
                SELECT id, conversation_id, role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at, id
                """,
                (conversation_id,),
            ).fetchall()
            corrections = connection.execute(
                """
                SELECT corrections.id, corrections.message_id,
                       corrections.corrected_content, corrections.created_at
                FROM corrections
                JOIN messages ON messages.id = corrections.message_id
                WHERE messages.conversation_id = ?
                ORDER BY corrections.created_at, corrections.id
                """,
                (conversation_id,),
            ).fetchall()

        corrections_by_message: dict[str, list[dict[str, str]]] = {}
        for correction in corrections:
            corrections_by_message.setdefault(correction["message_id"], []).append(
                {
                    "id": correction["id"],
                    "message_id": correction["message_id"],
                    "corrected_content": correction["corrected_content"],
                    "created_at": correction["created_at"],
                    "status": "recorded_not_trained",
                }
            )
        return {
            **dict(conversation),
            "message_count": len(messages),
            "messages": [
                {
                    **dict(message),
                    "corrections": corrections_by_message.get(message["id"], []),
                }
                for message in messages
            ],
        }

    def add_user_message(
        self, conversation_id: str, content: str
    ) -> dict[str, str] | None:
        message = self._add_message(conversation_id, "user", content)
        return message

    def add_assistant_message(
        self, conversation_id: str, content: str
    ) -> dict[str, str] | None:
        return self._add_message(conversation_id, "assistant", content)

    def _add_message(
        self, conversation_id: str, role: str, content: str
    ) -> dict[str, str] | None:
        message_id = str(uuid4())
        now = self._now()
        with self._connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if exists is None:
                return None
            connection.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (message_id, conversation_id, role, content, now),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return {
            "id": message_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "created_at": now,
        }

    def add_correction(
        self, message_id: str, corrected_content: str
    ) -> dict[str, str] | None:
        correction_id = str(uuid4())
        now = self._now()
        with self._connection() as connection:
            message = connection.execute(
                "SELECT role, conversation_id FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
            if message is None:
                return None
            if message["role"] != "assistant":
                raise InvalidCorrectionTarget(
                    "Corrections must refer to an assistant message."
                )
            connection.execute(
                """
                INSERT INTO corrections (id, message_id, corrected_content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (correction_id, message_id, corrected_content, now),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, message["conversation_id"]),
            )
        return {
            "id": correction_id,
            "message_id": message_id,
            "corrected_content": corrected_content,
            "created_at": now,
            "status": "recorded_not_trained",
        }

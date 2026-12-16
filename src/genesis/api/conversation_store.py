"""SQLite persistence for local conversations and explicit corrections."""
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class InvalidCorrectionTarget(ValueError):
    """Raised when a correction does not reference an assistant message."""


class InvalidTrainingEventDecision(ValueError):
    """Raised when a training event is not eligible for the requested decision."""


def read_approved_replay_examples(
    database_path: Path, *, limit: int
) -> list[dict[str, object]]:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer.")
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(f"Conversation database not found: {path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT e.id AS training_event_id, e.correction_id,
                   e.source_user_message_id, e.source_assistant_message_id,
                   e.prompt_snapshot, e.target_text, b.enqueued_at
            FROM replay_buffer AS b
            JOIN training_events AS e ON e.id = b.training_event_id
            WHERE e.status = 'approved'
            ORDER BY b.enqueued_at, b.sequence
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        connection.close()
    return [dict(row) for row in rows]


class ConversationStore:
    def __init__(
        self,
        database_path: Path,
        replay_buffer_capacity: int = 10_000,
        *,
        episodic_memory_enabled: bool = True,
    ) -> None:
        if type(replay_buffer_capacity) is not int or replay_buffer_capacity < 1:
            raise ValueError("replay_buffer_capacity must be a positive integer.")
        if type(episodic_memory_enabled) is not bool:
            raise TypeError("episodic_memory_enabled must be a boolean.")
        self.database_path = database_path
        self.replay_buffer_capacity = replay_buffer_capacity
        self.episodic_memory_enabled = episodic_memory_enabled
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
            episodic_table_existed = (
                connection.execute(
                    """
                    SELECT 1 FROM sqlite_master
                    WHERE type = 'table' AND name = 'episodic_memories'
                    """
                ).fetchone()
                is not None
            )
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
                    created_at TEXT NOT NULL,
                    prompt_snapshot TEXT,
                    reply_to_message_id TEXT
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
            message_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(messages)")
            }
            if "prompt_snapshot" not in message_columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN prompt_snapshot TEXT"
                )
            if "reply_to_message_id" not in message_columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN reply_to_message_id TEXT"
                )
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS training_events (
                    id TEXT PRIMARY KEY,
                    correction_id TEXT NOT NULL UNIQUE REFERENCES corrections(id),
                    conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    source_user_message_id TEXT REFERENCES messages(id),
                    source_assistant_message_id TEXT NOT NULL REFERENCES messages(id),
                    source_kind TEXT NOT NULL CHECK (source_kind = 'explicit_correction'),
                    prompt_snapshot TEXT,
                    target_text TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('pending_review', 'approved', 'rejected', 'ineligible')
                    ),
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT,
                    CHECK (
                        (status = 'ineligible' AND
                            (prompt_snapshot IS NULL OR source_user_message_id IS NULL))
                        OR
                        (status != 'ineligible' AND
                            prompt_snapshot IS NOT NULL AND source_user_message_id IS NOT NULL)
                    )
                );
                CREATE INDEX IF NOT EXISTS training_events_status_created
                    ON training_events(status, created_at, id);
                CREATE TABLE IF NOT EXISTS replay_buffer (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    training_event_id TEXT NOT NULL UNIQUE
                        REFERENCES training_events(id),
                    enqueued_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS replay_buffer_order
                    ON replay_buffer(enqueued_at, sequence);
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(id),
                    message_id TEXT UNIQUE REFERENCES messages(id),
                    correction_id TEXT UNIQUE REFERENCES corrections(id),
                    created_at TEXT NOT NULL,
                    CHECK (
                        (message_id IS NOT NULL AND correction_id IS NULL)
                        OR
                        (message_id IS NULL AND correction_id IS NOT NULL)
                    )
                );
                CREATE INDEX IF NOT EXISTS episodic_memories_created
                    ON episodic_memories(created_at, id);
                """
            )
            self._backfill_training_events(connection)
            self._backfill_replay_buffer(connection)
            if self.episodic_memory_enabled and not episodic_table_existed:
                self._backfill_episodic_memories(connection)

    @staticmethod
    def _backfill_training_events(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            """
            SELECT c.id AS correction_id, c.corrected_content, c.created_at,
                   m.id AS assistant_message_id, m.conversation_id
            FROM corrections AS c
            JOIN messages AS m ON m.id = c.message_id
            LEFT JOIN training_events AS e ON e.correction_id = c.id
            WHERE e.id IS NULL
            """
        ).fetchall()
        for row in rows:
            connection.execute(
                """
                INSERT INTO training_events (
                    id, correction_id, conversation_id, source_user_message_id,
                    source_assistant_message_id, source_kind, prompt_snapshot,
                    target_text, status, created_at, reviewed_at
                ) VALUES (?, ?, ?, NULL, ?, 'explicit_correction', NULL, ?,
                          'ineligible', ?, NULL)
                """,
                (
                    str(uuid4()),
                    row["correction_id"],
                    row["conversation_id"],
                    row["assistant_message_id"],
                    row["corrected_content"],
                    row["created_at"],
                ),
            )

    def _backfill_replay_buffer(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            INSERT OR IGNORE INTO replay_buffer (training_event_id, enqueued_at)
            SELECT id, COALESCE(reviewed_at, created_at)
            FROM training_events
            WHERE status = 'approved'
              AND prompt_snapshot IS NOT NULL
              AND source_user_message_id IS NOT NULL
            ORDER BY COALESCE(reviewed_at, created_at), id
            """
        )
        self._prune_replay_buffer(connection)

    @staticmethod
    def _backfill_episodic_memories(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            INSERT OR IGNORE INTO episodic_memories (
                id, conversation_id, message_id, correction_id, created_at
            )
            SELECT lower(hex(randomblob(16))), conversation_id, id, NULL, created_at
            FROM messages
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO episodic_memories (
                id, conversation_id, message_id, correction_id, created_at
            )
            SELECT lower(hex(randomblob(16))), m.conversation_id, NULL, c.id, c.created_at
            FROM corrections AS c
            JOIN messages AS m ON m.id = c.message_id
            """
        )

    def _prune_replay_buffer(self, connection: sqlite3.Connection) -> None:
        count = connection.execute(
            "SELECT COUNT(*) AS count FROM replay_buffer"
        ).fetchone()["count"]
        overflow = count - self.replay_buffer_capacity
        if overflow > 0:
            oldest = connection.execute(
                """
                SELECT sequence FROM replay_buffer
                ORDER BY enqueued_at, sequence LIMIT ?
                """,
                (overflow,),
            ).fetchall()
            connection.executemany(
                "DELETE FROM replay_buffer WHERE sequence = ?",
                [(row["sequence"],) for row in oldest],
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
                       corrections.corrected_content, corrections.created_at,
                       training_events.id AS training_event_id,
                       training_events.status AS training_event_status,
                       EXISTS(
                           SELECT 1 FROM replay_buffer
                           WHERE replay_buffer.training_event_id = training_events.id
                       ) AS replay_buffered
                FROM corrections
                JOIN messages ON messages.id = corrections.message_id
                LEFT JOIN training_events
                    ON training_events.correction_id = corrections.id
                WHERE messages.conversation_id = ?
                ORDER BY corrections.created_at, corrections.id
                """,
                (conversation_id,),
            ).fetchall()

        corrections_by_message: dict[str, list[dict[str, str | None]]] = {}
        for correction in corrections:
            corrections_by_message.setdefault(correction["message_id"], []).append(
                {
                    "id": correction["id"],
                    "message_id": correction["message_id"],
                    "corrected_content": correction["corrected_content"],
                    "created_at": correction["created_at"],
                    "status": "recorded_not_trained",
                    "training_event_id": correction["training_event_id"],
                    "training_event_status": correction["training_event_status"],
                    "replay_buffered": bool(correction["replay_buffered"]),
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
        self,
        conversation_id: str,
        content: str,
        *,
        prompt_snapshot: str | None = None,
        reply_to_message_id: str | None = None,
    ) -> dict[str, str] | None:
        if (prompt_snapshot is None) != (reply_to_message_id is None):
            raise ValueError(
                "Prompt snapshot and source user message ID must be provided together."
            )
        return self._add_message(
            conversation_id,
            "assistant",
            content,
            prompt_snapshot=prompt_snapshot,
            reply_to_message_id=reply_to_message_id,
        )

    def _add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        prompt_snapshot: str | None = None,
        reply_to_message_id: str | None = None,
    ) -> dict[str, str] | None:
        message_id = str(uuid4())
        now = self._now()
        with self._connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if exists is None:
                return None
            if reply_to_message_id is not None:
                source = connection.execute(
                    """
                    SELECT role, conversation_id FROM messages WHERE id = ?
                    """,
                    (reply_to_message_id,),
                ).fetchone()
                if (
                    source is None
                    or source["role"] != "user"
                    or source["conversation_id"] != conversation_id
                ):
                    raise ValueError(
                        "Assistant provenance must reference a user message "
                        "in the same conversation."
                    )
            if prompt_snapshot is not None and not prompt_snapshot:
                raise ValueError("Prompt snapshot must not be empty.")
            connection.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, created_at,
                    prompt_snapshot, reply_to_message_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    now,
                    prompt_snapshot,
                    reply_to_message_id,
                ),
            )
            if self.episodic_memory_enabled:
                connection.execute(
                    """
                    INSERT INTO episodic_memories (
                        id, conversation_id, message_id, correction_id, created_at
                    ) VALUES (?, ?, ?, NULL, ?)
                    """,
                    (str(uuid4()), conversation_id, message_id, now),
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
    ) -> dict[str, object] | None:
        correction_id = str(uuid4())
        now = self._now()
        with self._connection() as connection:
            message = connection.execute(
                """
                SELECT role, conversation_id, prompt_snapshot, reply_to_message_id
                FROM messages WHERE id = ?
                """,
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
            if self.episodic_memory_enabled:
                connection.execute(
                    """
                    INSERT INTO episodic_memories (
                        id, conversation_id, message_id, correction_id, created_at
                    ) VALUES (?, ?, NULL, ?, ?)
                    """,
                    (str(uuid4()), message["conversation_id"], correction_id, now),
                )
            eligible = bool(
                message["prompt_snapshot"] and message["reply_to_message_id"]
            )
            event_id = str(uuid4())
            connection.execute(
                """
                INSERT INTO training_events (
                    id, correction_id, conversation_id, source_user_message_id,
                    source_assistant_message_id, source_kind, prompt_snapshot,
                    target_text, status, created_at, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, 'explicit_correction', ?, ?, ?, ?, NULL)
                """,
                (
                    event_id,
                    correction_id,
                    message["conversation_id"],
                    message["reply_to_message_id"] if eligible else None,
                    message_id,
                    message["prompt_snapshot"] if eligible else None,
                    corrected_content,
                    "pending_review" if eligible else "ineligible",
                    now,
                ),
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
            "training_event_id": event_id,
            "training_event_status": "pending_review" if eligible else "ineligible",
            "replay_buffered": False,
        }

    def list_training_events(
        self, *, status: str | None = None, limit: int = 100
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if status is not None and status not in {
            "pending_review",
            "approved",
            "rejected",
            "ineligible",
        }:
            raise ValueError("Unknown training event status.")
        query = """
            SELECT id, correction_id, conversation_id, source_user_message_id,
                   source_assistant_message_id, source_kind, prompt_snapshot,
                   target_text, status, created_at, reviewed_at,
                   EXISTS(
                       SELECT 1 FROM replay_buffer
                       WHERE replay_buffer.training_event_id = training_events.id
                   ) AS replay_buffered
            FROM training_events
        """
        parameters: tuple[str | int, ...] = ()
        if status is not None:
            query += " WHERE status = ?"
            parameters = (status,)
        query += " ORDER BY created_at, id LIMIT ?"
        parameters += (limit,)
        with self._connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {**dict(row), "replay_buffered": bool(row["replay_buffered"])}
            for row in rows
        ]

    def review_training_event(
        self, event_id: str, decision: str
    ) -> dict[str, object] | None:
        if decision not in {"approved", "rejected"}:
            raise ValueError("decision must be approved or rejected.")
        with self._connection() as connection:
            event = connection.execute(
                """
                SELECT status, prompt_snapshot, source_user_message_id
                FROM training_events WHERE id = ?
                """,
                (event_id,),
            ).fetchone()
            if event is None:
                return None
            if event["status"] != "pending_review":
                raise InvalidTrainingEventDecision(
                    "Only eligible events pending review can be approved or rejected."
                )
            if decision == "approved":
                if (
                    event["prompt_snapshot"] is None
                    or event["source_user_message_id"] is None
                ):
                    raise InvalidTrainingEventDecision(
                        "Events without complete provenance cannot be approved."
                    )
                connection.execute(
                    """
                    INSERT INTO replay_buffer (training_event_id, enqueued_at)
                    VALUES (?, ?)
                    """,
                    (event_id, self._now()),
                )
                self._prune_replay_buffer(connection)
            connection.execute(
                """
                UPDATE training_events SET status = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (decision, self._now(), event_id),
            )
            reviewed = connection.execute(
                """
                SELECT id, correction_id, conversation_id, source_user_message_id,
                       source_assistant_message_id, source_kind, prompt_snapshot,
                       target_text, status, created_at, reviewed_at,
                       EXISTS(
                           SELECT 1 FROM replay_buffer
                           WHERE replay_buffer.training_event_id = training_events.id
                       ) AS replay_buffered
                FROM training_events WHERE id = ?
                """,
                (event_id,),
            ).fetchone()
        return {
            **dict(reviewed),
            "replay_buffered": bool(reviewed["replay_buffered"]),
        }

    def list_replay_examples(self, *, limit: int | None = None) -> list[dict[str, object]]:
        requested_limit = self.replay_buffer_capacity if limit is None else limit
        if (
            type(requested_limit) is not int
            or not 1 <= requested_limit <= self.replay_buffer_capacity
        ):
            raise ValueError(
                f"limit must be between 1 and {self.replay_buffer_capacity}."
            )
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT e.id AS training_event_id, e.correction_id,
                       e.source_user_message_id, e.source_assistant_message_id,
                       e.prompt_snapshot, e.target_text, b.enqueued_at
                FROM replay_buffer AS b
                JOIN training_events AS e ON e.id = b.training_event_id
                WHERE e.status = 'approved'
                ORDER BY b.enqueued_at, b.sequence
                LIMIT ?
                """,
                (requested_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def replay_buffer_stats(self) -> dict[str, int]:
        with self._connection() as connection:
            count = connection.execute(
                "SELECT COUNT(*) AS count FROM replay_buffer"
            ).fetchone()["count"]
        return {"items": count, "capacity": self.replay_buffer_capacity}

    def list_episodic_memories(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT e.id, e.conversation_id, e.created_at,
                       COALESCE(e.message_id, e.correction_id) AS source_id,
                       CASE WHEN e.message_id IS NULL
                           THEN 'correction' ELSE 'message' END AS source_kind,
                       COALESCE(m.role, 'correction') AS role,
                       COALESCE(m.content, c.corrected_content) AS content
                FROM episodic_memories AS e
                LEFT JOIN messages AS m ON m.id = e.message_id
                LEFT JOIN corrections AS c ON c.id = e.correction_id
                ORDER BY e.created_at DESC, e.id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def episodic_memory_stats(self) -> dict[str, int]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS items,
                       COALESCE(
                           SUM(length(CAST(
                               COALESCE(m.content, c.corrected_content) AS BLOB
                           ))),
                           0
                       ) AS bytes
                FROM episodic_memories AS e
                LEFT JOIN messages AS m ON m.id = e.message_id
                LEFT JOIN corrections AS c ON c.id = e.correction_id
                """
            ).fetchone()
        return {"items": row["items"], "bytes": row["bytes"]}

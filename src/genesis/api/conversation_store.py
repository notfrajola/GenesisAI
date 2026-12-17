"""SQLite persistence for local conversations and explicit corrections."""
import hashlib
import json
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import uuid4

from genesis.evolution.proposals import (
    EVOLUTION_FORMAT_VERSION,
    StructuralProposal,
)
from genesis.personality.preferences import (
    PREFERENCE_SCALE_MAX,
    PREFERENCE_SCALE_MIN,
    PersonalitySignal,
    evaluate_personality_update,
    normalize_style_preference_key,
    seeded_style_preference_value,
)


class InvalidCorrectionTarget(ValueError):
    """Raised when a correction does not reference an assistant message."""


class InvalidTrainingEventDecision(ValueError):
    """Raised when a training event is not eligible for the requested decision."""


class EpisodicMemoryStateError(ValueError):
    """Raised when an episodic-memory state transition is invalid."""


_MORAL_FEATURE_QUERY = """
WITH episode_content AS (
    SELECT e.id, e.created_at, e.message_id, e.correction_id,
           CASE WHEN e.correction_id IS NULL THEN 'message' ELSE 'correction' END
               AS source_kind,
           COALESCE(m.content, c.corrected_content) AS content,
           CASE
               WHEN e.correction_id IS NOT NULL THEN correction_event.status
               WHEN m.role = 'assistant' THEN (
                   SELECT related_event.status
                   FROM training_events AS related_event
                   WHERE related_event.source_assistant_message_id = e.message_id
                   ORDER BY related_event.created_at DESC, related_event.id DESC
                   LIMIT 1
               )
               ELSE NULL
           END AS correction_status
    FROM episodic_memories AS e
    LEFT JOIN messages AS m ON m.id = e.message_id
    LEFT JOIN corrections AS c ON c.id = e.correction_id
    LEFT JOIN training_events AS correction_event
        ON correction_event.correction_id = e.correction_id
),
counted_episodes AS (
    SELECT *, COUNT(*) OVER (PARTITION BY content) AS recurrence_count
    FROM episode_content
)
SELECT counted_episodes.id, counted_episodes.created_at,
       counted_episodes.source_kind, counted_episodes.correction_status,
       counted_episodes.recurrence_count,
       COALESCE(moral_assessments.sensitive, 0) AS sensitive
FROM counted_episodes
LEFT JOIN moral_assessments
    ON moral_assessments.episodic_memory_id = counted_episodes.id
"""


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
        active_episode_limit: int = 10_000,
    ) -> None:
        if type(replay_buffer_capacity) is not int or replay_buffer_capacity < 1:
            raise ValueError("replay_buffer_capacity must be a positive integer.")
        if type(episodic_memory_enabled) is not bool:
            raise TypeError("episodic_memory_enabled must be a boolean.")
        if type(active_episode_limit) is not int or active_episode_limit < 1:
            raise ValueError("active_episode_limit must be a positive integer.")
        self.database_path = database_path
        self.replay_buffer_capacity = replay_buffer_capacity
        self.episodic_memory_enabled = episodic_memory_enabled
        self.active_episode_limit = active_episode_limit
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
                    archived_at TEXT,
                    CHECK (
                        (message_id IS NOT NULL AND correction_id IS NULL)
                        OR
                        (message_id IS NULL AND correction_id IS NOT NULL)
                    )
                );
                CREATE INDEX IF NOT EXISTS episodic_memories_created
                    ON episodic_memories(created_at, id);
                CREATE TABLE IF NOT EXISTS memory_retention_events (
                    id TEXT PRIMARY KEY,
                    episodic_memory_id TEXT NOT NULL
                        REFERENCES episodic_memories(id),
                    action TEXT NOT NULL CHECK (action IN ('archived', 'restored')),
                    policy_version TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL CHECK (actor IN ('retention_policy', 'user')),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS memory_retention_events_created
                    ON memory_retention_events(created_at, id);
                CREATE TABLE IF NOT EXISTS moral_assessments (
                    episodic_memory_id TEXT PRIMARY KEY
                        REFERENCES episodic_memories(id),
                    retention_priority INTEGER NOT NULL
                        CHECK (retention_priority BETWEEN 0 AND 100),
                    sensitive INTEGER NOT NULL CHECK (sensitive IN (0, 1)),
                    recurrence_count_at_rating INTEGER NOT NULL
                        CHECK (recurrence_count_at_rating >= 1),
                    correction_status_at_rating TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS moral_feedback_events (
                    id TEXT PRIMARY KEY,
                    episodic_memory_id TEXT NOT NULL
                        REFERENCES episodic_memories(id),
                    previous_priority INTEGER
                        CHECK (previous_priority BETWEEN 0 AND 100),
                    retention_priority INTEGER NOT NULL
                        CHECK (retention_priority BETWEEN 0 AND 100),
                    previous_sensitive INTEGER
                        CHECK (previous_sensitive IN (0, 1)),
                    sensitive INTEGER NOT NULL CHECK (sensitive IN (0, 1)),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS moral_feedback_events_created
                    ON moral_feedback_events(created_at, id);
                CREATE TABLE IF NOT EXISTS preference_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    seed INTEGER NOT NULL CHECK (seed >= 0)
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    id TEXT PRIMARY KEY,
                    preference_key TEXT NOT NULL,
                    normalized_key TEXT NOT NULL UNIQUE,
                    scope TEXT NOT NULL CHECK (scope = 'interaction_style'),
                    initial_value INTEGER NOT NULL
                        CHECK (initial_value BETWEEN 1 AND 4),
                    value INTEGER NOT NULL CHECK (value BETWEEN 1 AND 4),
                    state TEXT NOT NULL CHECK (state IN ('latent', 'explicit')),
                    seed INTEGER NOT NULL CHECK (seed >= 0),
                    source TEXT NOT NULL
                        CHECK (source IN ('seeded_prior', 'explicit_feedback')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS preferences_scope_updated
                    ON preferences(scope, updated_at, id);
                CREATE TABLE IF NOT EXISTS preference_events (
                    id TEXT PRIMARY KEY,
                    preference_id TEXT NOT NULL REFERENCES preferences(id),
                    previous_value INTEGER
                        CHECK (previous_value BETWEEN 1 AND 4),
                    value INTEGER NOT NULL CHECK (value BETWEEN 1 AND 4),
                    previous_state TEXT
                        CHECK (previous_state IN ('latent', 'explicit')),
                    state TEXT NOT NULL CHECK (state IN ('latent', 'explicit')),
                    source TEXT NOT NULL
                        CHECK (source IN ('seeded_prior', 'explicit_feedback')),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS preference_events_created
                    ON preference_events(created_at, id);
                CREATE TABLE IF NOT EXISTS personality_inference_signals (
                    id TEXT PRIMARY KEY,
                    preference_id TEXT NOT NULL REFERENCES preferences(id),
                    predicted_value INTEGER NOT NULL CHECK (predicted_value BETWEEN 1 AND 4),
                    confidence REAL NOT NULL CHECK (
                        confidence >= 0 AND confidence <= 1
                    ),
                    classifier_validated INTEGER NOT NULL CHECK (
                        classifier_validated IN (0, 1)
                    ),
                    decision_status TEXT NOT NULL,
                    consecutive_signals INTEGER NOT NULL CHECK (
                        consecutive_signals >= 0
                    ),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS personality_inference_signals_recent
                    ON personality_inference_signals(
                        preference_id, created_at DESC, id DESC
                    );
                CREATE TABLE IF NOT EXISTS evolution_proposals (
                    id TEXT PRIMARY KEY,
                    format_version INTEGER NOT NULL,
                    proposal_version TEXT NOT NULL,
                    operation TEXT NOT NULL CHECK (operation IN ('expand', 'prune')),
                    target TEXT NOT NULL CHECK (target IN ('width', 'layers')),
                    hypothesis TEXT NOT NULL,
                    justification TEXT NOT NULL,
                    baseline_parameters INTEGER NOT NULL CHECK (
                        baseline_parameters > 0
                    ),
                    variant_parameters INTEGER NOT NULL CHECK (
                        variant_parameters > 0
                    ),
                    baseline_config TEXT NOT NULL,
                    variant_config TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('proposed', 'rejected', 'accepted', 'rolled_back')
                    ),
                    baseline_checkpoint_present INTEGER NOT NULL CHECK (
                        baseline_checkpoint_present IN (0, 1)
                    ),
                    comparative_validation_present INTEGER NOT NULL CHECK (
                        comparative_validation_present IN (0, 1)
                    ),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS evolution_proposals_status_created
                    ON evolution_proposals(status, created_at DESC);
                CREATE TABLE IF NOT EXISTS semantic_memories (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT REFERENCES conversations(id),
                    summary TEXT NOT NULL,
                    source_episode_ids TEXT NOT NULL,
                    checkpoint_id TEXT,
                    policy_version TEXT NOT NULL,
                    archived_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS semantic_memories_conversation_created
                    ON semantic_memories(conversation_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS consolidation_events (
                    id TEXT PRIMARY KEY,
                    semantic_memory_id TEXT NOT NULL
                        REFERENCES semantic_memories(id),
                    action TEXT NOT NULL CHECK (
                        action IN ('consolidated', 'restored', 'archived')
                    ),
                    policy_version TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL CHECK (actor IN ('user', 'validated_summarizer')),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS consolidation_events_created
                    ON consolidation_events(created_at DESC);
                """
            )
            episodic_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(episodic_memories)")
            }
            if "archived_at" not in episodic_columns:
                connection.execute(
                    "ALTER TABLE episodic_memories ADD COLUMN archived_at TEXT"
                )
            if connection.execute(
                "SELECT 1 FROM preference_settings WHERE id = 1"
            ).fetchone() is None:
                connection.execute(
                    "INSERT INTO preference_settings (id, seed) VALUES (1, ?)",
                    (secrets.randbelow(1 << 63),),
                )
            self._backfill_training_events(connection)
            self._backfill_replay_buffer(connection)
            if self.episodic_memory_enabled and not episodic_table_existed:
                self._backfill_episodic_memories(connection)
            self._enforce_active_episode_limit(connection)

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

        corrections_by_message: dict[str, list[dict[str, object]]] = {}
        for correction in corrections:
            corrections_by_message.setdefault(correction["message_id"], []).append(
                cast(dict[str, object], {
                    "id": correction["id"],
                    "message_id": correction["message_id"],
                    "corrected_content": correction["corrected_content"],
                    "created_at": correction["created_at"],
                    "status": "recorded_not_trained",
                    "training_event_id": correction["training_event_id"],
                    "training_event_status": correction["training_event_status"],
                    "replay_buffered": bool(correction["replay_buffered"]),
                })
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
                self._enforce_active_episode_limit(connection)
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
                self._enforce_active_episode_limit(connection)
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
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        include_archived: bool = False,
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        if type(include_archived) is not bool:
            raise TypeError("include_archived must be a boolean.")
        archive_filter = "" if include_archived else "WHERE e.archived_at IS NULL"
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT e.id, e.conversation_id, e.created_at,
                       COALESCE(e.message_id, e.correction_id) AS source_id,
                       e.archived_at,
                       CASE WHEN e.message_id IS NULL
                           THEN 'correction' ELSE 'message' END AS source_kind,
                       COALESCE(m.role, 'correction') AS role,
                       COALESCE(m.content, c.corrected_content) AS content
                FROM episodic_memories AS e
                LEFT JOIN messages AS m ON m.id = e.message_id
                LEFT JOIN corrections AS c ON c.id = e.correction_id
                {archive_filter}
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
                SELECT
                    COALESCE(SUM(e.archived_at IS NULL), 0) AS items,
                    COALESCE(SUM(e.archived_at IS NOT NULL), 0) AS archived_items,
                    COALESCE(SUM(
                        CASE WHEN e.archived_at IS NULL THEN
                            length(CAST(
                                COALESCE(m.content, c.corrected_content) AS BLOB
                            ))
                        ELSE 0 END
                    ), 0) AS bytes,
                    COALESCE(SUM(
                        CASE WHEN e.archived_at IS NOT NULL THEN
                            length(CAST(
                                COALESCE(m.content, c.corrected_content) AS BLOB
                            ))
                        ELSE 0 END
                    ), 0) AS archived_bytes
                FROM episodic_memories AS e
                LEFT JOIN messages AS m ON m.id = e.message_id
                LEFT JOIN corrections AS c ON c.id = e.correction_id
                """
            ).fetchone()
        return {
            "items": row["items"],
            "bytes": row["bytes"],
            "archived_items": row["archived_items"],
            "archived_bytes": row["archived_bytes"],
            "active_limit": self.active_episode_limit,
        }

    def register_style_preference(self, key: str) -> dict[str, object]:
        display_key, normalized_key = normalize_style_preference_key(key)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT id FROM preferences WHERE normalized_key = ?",
                (normalized_key,),
            ).fetchone()
            if existing is not None:
                record = self._preference_record(connection, existing["id"])
                if record is None:
                    raise RuntimeError("Registered preference disappeared.")
                return record

            settings = connection.execute(
                "SELECT seed FROM preference_settings WHERE id = 1"
            ).fetchone()
            if settings is None:
                raise RuntimeError("Preference seed was not initialized.")
            seed = settings["seed"]
            initial_value = seeded_style_preference_value(
                seed,
                normalized_key,
                minimum=PREFERENCE_SCALE_MIN,
                maximum=PREFERENCE_SCALE_MAX,
            )
            preference_id = str(uuid4())
            now = self._now()
            connection.execute(
                """
                INSERT INTO preferences (
                    id, preference_key, normalized_key, scope, initial_value,
                    value, state, seed, source, created_at, updated_at
                ) VALUES (?, ?, ?, 'interaction_style', ?, ?, 'latent', ?,
                          'seeded_prior', ?, ?)
                """,
                (
                    preference_id,
                    display_key,
                    normalized_key,
                    initial_value,
                    initial_value,
                    seed,
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO preference_events (
                    id, preference_id, previous_value, value, previous_state,
                    state, source, created_at
                ) VALUES (?, ?, NULL, ?, NULL, 'latent', 'seeded_prior', ?)
                """,
                (str(uuid4()), preference_id, initial_value, now),
            )
            record = self._preference_record(connection, preference_id)
            if record is None:
                raise RuntimeError("Registered preference could not be read.")
            return record

    @staticmethod
    def _preference_record(
        connection: sqlite3.Connection, preference_id: str
    ) -> dict[str, object] | None:
        row = connection.execute(
            """
            SELECT id, preference_key, scope, initial_value, value, state, seed,
                   source, created_at, updated_at
            FROM preferences WHERE id = ?
            """,
            (preference_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_preferences(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, preference_key, scope, initial_value, value, state,
                       seed, source, created_at, updated_at
                FROM preferences
                ORDER BY preference_key COLLATE NOCASE, id
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_style_preference_rating(
        self, preference_id: str, *, value: int
    ) -> dict[str, object] | None:
        if (
            type(value) is not int
            or not PREFERENCE_SCALE_MIN <= value <= PREFERENCE_SCALE_MAX
        ):
            raise ValueError("Preference rating must be an integer from 1 to 4.")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                """
                SELECT value, state FROM preferences WHERE id = ?
                """,
                (preference_id,),
            ).fetchone()
            if previous is None:
                return None
            if previous["value"] == value and previous["state"] == "explicit":
                return self._preference_record(connection, preference_id)

            now = self._now()
            connection.execute(
                """
                UPDATE preferences
                SET value = ?, state = 'explicit',
                    source = 'explicit_feedback', updated_at = ?
                WHERE id = ?
                """,
                (value, now, preference_id),
            )
            connection.execute(
                """
                INSERT INTO preference_events (
                    id, preference_id, previous_value, value, previous_state,
                    state, source, created_at
                ) VALUES (?, ?, ?, ?, ?, 'explicit', 'explicit_feedback', ?)
                """,
                (
                    str(uuid4()),
                    preference_id,
                    previous["value"],
                    value,
                    previous["state"],
                    now,
                ),
            )
            return self._preference_record(connection, preference_id)

    def record_personality_inference(
        self,
        preference_id: str,
        *,
        predicted_value: int,
        confidence: float,
        classifier_validated: bool,
    ) -> dict[str, object] | None:
        if (
            type(predicted_value) is not int
            or not PREFERENCE_SCALE_MIN <= predicted_value <= PREFERENCE_SCALE_MAX
        ):
            raise ValueError("predicted_value must be an integer from 1 to 4.")
        if (
            type(confidence) not in (int, float)
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("confidence must be a number from 0 to 1.")
        if type(classifier_validated) is not bool:
            raise TypeError("classifier_validated must be a boolean.")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            preference = connection.execute(
                """
                SELECT id, value FROM preferences WHERE id = ?
                """,
                (preference_id,),
            ).fetchone()
            if preference is None:
                return None

            rows = connection.execute(
                """
                SELECT predicted_value, confidence
                FROM personality_inference_signals
                WHERE preference_id = ? AND classifier_validated = 1
                ORDER BY created_at DESC, id DESC
                LIMIT 10
                """,
                (preference_id,),
            ).fetchall()
            recent_signals = [
                PersonalitySignal(
                    predicted_value=int(row["predicted_value"]),
                    confidence=float(row["confidence"]),
                )
                for row in reversed(rows)
            ]
            recent_signals.append(
                PersonalitySignal(
                    predicted_value=predicted_value,
                    confidence=float(confidence),
                )
            )
            decision = evaluate_personality_update(
                int(preference["value"]),
                recent_signals,
                classifier_validated=classifier_validated,
            )
            now = self._now()
            connection.execute(
                """
                INSERT INTO personality_inference_signals (
                    id, preference_id, predicted_value, confidence,
                    classifier_validated, decision_status, consecutive_signals,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    preference_id,
                    predicted_value,
                    float(confidence),
                    1 if classifier_validated else 0,
                    decision.status,
                    decision.consecutive_signals,
                    now,
                ),
            )
            return cast(dict[str, object], {
                "preference_id": preference_id,
                "predicted_value": predicted_value,
                "confidence": float(confidence),
                "classifier_validated": classifier_validated,
                "status": decision.status,
                "eligible_value": (
                    decision.predicted_value
                    if decision.status == "eligible"
                    else None
                ),
                "consecutive_signals": decision.consecutive_signals,
            })

    def list_personality_inference_signals(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, preference_id, predicted_value, confidence,
                       classifier_validated, decision_status,
                       consecutive_signals, created_at
                FROM personality_inference_signals
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_evolution_proposal(
        self,
        proposal: StructuralProposal,
        *,
        baseline_checkpoint_present: bool,
        comparative_validation_present: bool,
    ) -> dict[str, object]:
        if type(baseline_checkpoint_present) is not bool:
            raise TypeError("baseline_checkpoint_present must be a boolean.")
        if type(comparative_validation_present) is not bool:
            raise TypeError("comparative_validation_present must be a boolean.")
        if not isinstance(proposal, StructuralProposal):
            raise TypeError("proposal must be a StructuralProposal.")
        now = self._now()
        status = (
            "proposed"
            if baseline_checkpoint_present and comparative_validation_present
            else "rejected"
        )
        proposal_id = str(uuid4())
        baseline_config = {
            "context_bytes": proposal.baseline_config.context_bytes,
            "width": proposal.baseline_config.width,
            "heads": proposal.baseline_config.heads,
            "layers": proposal.baseline_config.layers,
            "ff_multiplier": proposal.baseline_config.ff_multiplier,
        }
        variant_config = {
            "context_bytes": proposal.variant_config.context_bytes,
            "width": proposal.variant_config.width,
            "heads": proposal.variant_config.heads,
            "layers": proposal.variant_config.layers,
            "ff_multiplier": proposal.variant_config.ff_multiplier,
        }
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO evolution_proposals (
                    id, format_version, proposal_version, operation, target,
                    hypothesis, justification, baseline_parameters,
                    variant_parameters, baseline_config, variant_config, status,
                    baseline_checkpoint_present, comparative_validation_present,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    proposal_id,
                    EVOLUTION_FORMAT_VERSION,
                    proposal.version,
                    proposal.operation,
                    proposal.target,
                    proposal.hypothesis,
                    proposal.justification,
                    proposal.baseline_parameters,
                    proposal.variant_parameters,
                    json.dumps(baseline_config, separators=(",", ":"), sort_keys=True),
                    json.dumps(variant_config, separators=(",", ":"), sort_keys=True),
                    status,
                    1 if baseline_checkpoint_present else 0,
                    1 if comparative_validation_present else 0,
                    now,
                    now,
                ),
            )
        record = self.get_evolution_proposal(proposal_id)
        if record is None:
            raise RuntimeError("Evolution proposal could not be read.")
        return record

    @staticmethod
    def _evolution_record(row: sqlite3.Row | None) -> dict[str, object] | None:
        if row is None:
            return None
        record = dict(row)
        record["baseline_config"] = json.loads(str(record["baseline_config"]))
        record["variant_config"] = json.loads(str(record["variant_config"]))
        record["baseline_checkpoint_present"] = bool(
            record["baseline_checkpoint_present"]
        )
        record["comparative_validation_present"] = bool(
            record["comparative_validation_present"]
        )
        return record

    def get_evolution_proposal(self, proposal_id: str) -> dict[str, object] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, format_version, proposal_version, operation, target,
                       hypothesis, justification, baseline_parameters,
                       variant_parameters, baseline_config, variant_config, status,
                       baseline_checkpoint_present, comparative_validation_present,
                       created_at, updated_at
                FROM evolution_proposals WHERE id = ?
                """,
                (proposal_id,),
            ).fetchone()
        return self._evolution_record(row)

    def list_evolution_proposals(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, format_version, proposal_version, operation, target,
                       hypothesis, justification, baseline_parameters,
                       variant_parameters, baseline_config, variant_config, status,
                       baseline_checkpoint_present, comparative_validation_present,
                       created_at, updated_at
                FROM evolution_proposals
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [
            record
            for row in rows
            if (record := self._evolution_record(row)) is not None
        ]

    def decide_evolution_proposal(
        self,
        proposal_id: str,
        *,
        decision: str,
    ) -> dict[str, object] | None:
        if decision not in {"accept", "reject", "rollback"}:
            raise ValueError("decision must be accept, reject, or rollback.")
        status = {
            "accept": "accepted",
            "reject": "rejected",
            "rollback": "rolled_back",
        }[decision]
        now = self._now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT status, baseline_checkpoint_present, comparative_validation_present "
                "FROM evolution_proposals WHERE id = ?",
                (proposal_id,),
            ).fetchone()
            if existing is None:
                return None
            if status == "accepted" and (
                existing["baseline_checkpoint_present"] != 1
                or existing["comparative_validation_present"] != 1
            ):
                status = "rejected"
            connection.execute(
                """
                UPDATE evolution_proposals
                SET status = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, now, proposal_id),
            )
        return self.get_evolution_proposal(proposal_id)

    def preference_stats(self) -> dict[str, int]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS items,
                       COALESCE(SUM(state = 'explicit'), 0) AS explicit_items
                FROM preferences
                """
            ).fetchone()
        return dict(row)

    def list_preference_events(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, preference_id, previous_value, value, previous_state,
                       state, source, created_at
                FROM preference_events
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_moral_assessment(
        self, memory_id: str, *, retention_priority: int, sensitive: bool
    ) -> dict[str, object] | None:
        if type(retention_priority) is not int or not 0 <= retention_priority <= 100:
            raise ValueError("retention_priority must be an integer from 0 to 100.")
        if type(sensitive) is not bool:
            raise TypeError("sensitive must be a boolean.")

        with self._connection() as connection:
            feature_row = connection.execute(
                _MORAL_FEATURE_QUERY + " WHERE counted_episodes.id = ?",
                (memory_id,),
            ).fetchone()
            if feature_row is None:
                return None
            previous = connection.execute(
                """
                SELECT retention_priority, sensitive
                FROM moral_assessments WHERE episodic_memory_id = ?
                """,
                (memory_id,),
            ).fetchone()
            sensitive_value = int(sensitive)
            if previous is not None and (
                previous["retention_priority"] == retention_priority
                and previous["sensitive"] == sensitive_value
            ):
                return self._moral_assessment_record(
                    connection, memory_id
                )

            now = self._now()
            connection.execute(
                """
                INSERT INTO moral_assessments (
                    episodic_memory_id, retention_priority, sensitive,
                    recurrence_count_at_rating, correction_status_at_rating,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episodic_memory_id) DO UPDATE SET
                    retention_priority = excluded.retention_priority,
                    sensitive = excluded.sensitive,
                    recurrence_count_at_rating = excluded.recurrence_count_at_rating,
                    correction_status_at_rating = excluded.correction_status_at_rating,
                    updated_at = excluded.updated_at
                """,
                (
                    memory_id,
                    retention_priority,
                    sensitive_value,
                    feature_row["recurrence_count"],
                    feature_row["correction_status"],
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO moral_feedback_events (
                    id, episodic_memory_id, previous_priority, retention_priority,
                    previous_sensitive, sensitive, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    memory_id,
                    previous["retention_priority"] if previous is not None else None,
                    retention_priority,
                    previous["sensitive"] if previous is not None else None,
                    sensitive_value,
                    now,
                ),
            )
            return self._moral_assessment_record(connection, memory_id)

    @staticmethod
    def _moral_assessment_record(
        connection: sqlite3.Connection, memory_id: str
    ) -> dict[str, object] | None:
        row = connection.execute(
            """
            SELECT episodic_memory_id, retention_priority, sensitive,
                   recurrence_count_at_rating, correction_status_at_rating,
                   created_at, updated_at
            FROM moral_assessments WHERE episodic_memory_id = ?
            """,
            (memory_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "episodic_memory_id": row["episodic_memory_id"],
            "retention_priority": row["retention_priority"],
            "sensitive": bool(row["sensitive"]),
            "recurrence_count_at_rating": row["recurrence_count_at_rating"],
            "correction_status_at_rating": row["correction_status_at_rating"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_moral_features(self, memory_id: str) -> dict[str, object] | None:
        with self._connection() as connection:
            row = connection.execute(
                _MORAL_FEATURE_QUERY + " WHERE counted_episodes.id = ?",
                (memory_id,),
            ).fetchone()
        if row is None:
            return None
        return {**dict(row), "sensitive": bool(row["sensitive"])}

    def moral_assessment_stats(self) -> dict[str, int]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM moral_assessments) AS assessed_memories,
                    (SELECT COUNT(*) FROM moral_feedback_events) AS feedback_events
                """
            ).fetchone()
        return dict(rows)

    def list_moral_feedback_events(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, episodic_memory_id, previous_priority,
                       retention_priority, previous_sensitive, sensitive, created_at
                FROM moral_feedback_events
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [
            {
                **dict(row),
                "previous_sensitive": (
                    bool(row["previous_sensitive"])
                    if row["previous_sensitive"] is not None
                    else None
                ),
                "sensitive": bool(row["sensitive"]),
            }
            for row in rows
        ]

    @staticmethod
    def read_moral_training_rows(database_path: Path) -> list[dict[str, object]]:
        path = Path(database_path)
        if not path.is_file():
            raise FileNotFoundError(f"Conversation database not found: {path}")
        uri = f"{path.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            rows = connection.execute(
                """
                SELECT e.id, e.created_at, ma.updated_at AS reference_time,
                       ma.recurrence_count_at_rating AS recurrence_count,
                       CASE WHEN e.correction_id IS NULL
                           THEN 'message' ELSE 'correction' END AS source_kind,
                       ma.correction_status_at_rating AS correction_status,
                       ma.retention_priority, ma.sensitive,
                       COALESCE(m.content, c.corrected_content) AS content
                FROM moral_assessments AS ma
                JOIN episodic_memories AS e
                    ON e.id = ma.episodic_memory_id
                LEFT JOIN messages AS m ON m.id = e.message_id
                LEFT JOIN corrections AS c ON c.id = e.correction_id
                ORDER BY ma.updated_at, e.id
                """
            ).fetchall()
        finally:
            connection.close()

        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "reference_time": row["reference_time"],
                "recurrence_count": row["recurrence_count"],
                "source_kind": row["source_kind"],
                "correction_status": row["correction_status"],
                "retention_priority": row["retention_priority"],
                "sensitive": bool(row["sensitive"]),
                "group_key": hashlib.sha256(
                    row["content"].encode("utf-8")
                ).hexdigest(),
            }
            for row in rows
        ]

    def list_memory_retention_events(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, episodic_memory_id, action, policy_version,
                       reason, actor, created_at
                FROM memory_retention_events
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def consolidate_episodic_memories(
        self,
        memory_ids: list[str],
        *,
        summary: str,
        checkpoint_id: str | None,
    ) -> dict[str, object] | None:
        if (
            not isinstance(memory_ids, list)
            or not memory_ids
            or any(not isinstance(memory_id, str) or not memory_id for memory_id in memory_ids)
        ):
            raise ValueError("memory_ids must contain at least one memory ID.")
        if len(set(memory_ids)) != len(memory_ids):
            raise ValueError("memory_ids must not contain duplicates.")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be nonempty text.")
        if checkpoint_id is not None and (
            not isinstance(checkpoint_id, str) or not checkpoint_id
        ):
            raise ValueError("checkpoint_id must be nonempty text or null.")
        now = self._now()
        semantic_id = str(uuid4())
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            placeholders = ",".join("?" for _ in memory_ids)
            rows = connection.execute(
                f"""
                SELECT id, conversation_id
                FROM episodic_memories
                WHERE id IN ({placeholders}) AND archived_at IS NULL
                """,
                tuple(memory_ids),
            ).fetchall()
            if len(rows) != len(memory_ids):
                return None
            conversation_ids = {str(row["conversation_id"]) for row in rows}
            if len(conversation_ids) != 1:
                raise ValueError("Consolidation requires memories from one conversation.")
            conversation_id = next(iter(conversation_ids))
            connection.execute(
                """
                INSERT INTO semantic_memories (
                    id, conversation_id, summary, source_episode_ids,
                    checkpoint_id, policy_version, archived_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'consolidation_v1', NULL, ?, ?)
                """,
                (
                    semantic_id,
                    conversation_id,
                    summary.strip(),
                    json.dumps(sorted(memory_ids), separators=(",", ":")),
                    checkpoint_id,
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO consolidation_events (
                    id, semantic_memory_id, action, policy_version, reason, actor,
                    created_at
                ) VALUES (?, ?, 'consolidated', 'consolidation_v1',
                          'validated_summarizer_request', 'validated_summarizer', ?)
                """,
                (str(uuid4()), semantic_id, now),
            )
            for memory_id in memory_ids:
                connection.execute(
                    "UPDATE episodic_memories SET archived_at = ? WHERE id = ?",
                    (now, memory_id),
                )
                connection.execute(
                    """
                    INSERT INTO memory_retention_events (
                        id, episodic_memory_id, action, policy_version,
                        reason, actor, created_at
                    ) VALUES (?, ?, 'archived', 'consolidation_v1',
                              'consolidated_semantic_memory', 'retention_policy', ?)
                    """,
                    (str(uuid4()), memory_id, now),
                )
            record = connection.execute(
                """
                SELECT id, conversation_id, summary, source_episode_ids,
                       checkpoint_id, policy_version, archived_at, created_at, updated_at
                FROM semantic_memories WHERE id = ?
                """,
                (semantic_id,),
            ).fetchone()
        result = dict(record)
        result["source_episode_ids"] = json.loads(str(result["source_episode_ids"]))
        return result

    def list_semantic_memories(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, object]]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, conversation_id, summary, source_episode_ids,
                       checkpoint_id, policy_version, archived_at, created_at, updated_at
                FROM semantic_memories
                WHERE archived_at IS NULL
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        results = []
        for row in rows:
            record = dict(row)
            record["source_episode_ids"] = json.loads(str(record["source_episode_ids"]))
            results.append(record)
        return results

    def restore_semantic_memory(self, semantic_id: str) -> dict[str, object] | None:
        now = self._now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM semantic_memories WHERE id = ?",
                (semantic_id,),
            ).fetchone()
            if row is None:
                return None
            if row["archived_at"] is not None:
                raise EpisodicMemoryStateError("Semantic memory is already archived.")
            source_ids = json.loads(str(row["source_episode_ids"]))
            connection.execute(
                "UPDATE semantic_memories SET archived_at = ? WHERE id = ?",
                (now, semantic_id),
            )
            connection.execute(
                """
                INSERT INTO consolidation_events (
                    id, semantic_memory_id, action, policy_version, reason, actor,
                    created_at
                ) VALUES (?, ?, 'restored', 'consolidation_v1',
                          'user_requested_reverse_consolidation', 'user', ?)
                """,
                (str(uuid4()), semantic_id, now),
            )
            for memory_id in source_ids:
                connection.execute(
                    "UPDATE episodic_memories SET archived_at = NULL WHERE id = ?",
                    (memory_id,),
                )
                connection.execute(
                    """
                    INSERT INTO memory_retention_events (
                        id, episodic_memory_id, action, policy_version,
                        reason, actor, created_at
                    ) VALUES (?, ?, 'restored', 'consolidation_v1',
                              'reverse_consolidation', 'user', ?)
                    """,
                    (str(uuid4()), memory_id, now),
                )
            record = connection.execute(
                """
                SELECT id, conversation_id, summary, source_episode_ids,
                       checkpoint_id, policy_version, archived_at, created_at, updated_at
                FROM semantic_memories WHERE id = ?
                """,
                (semantic_id,),
            ).fetchone()
        result = dict(record)
        result["source_episode_ids"] = json.loads(str(result["source_episode_ids"]))
        return result

    def restore_episodic_memory(
        self, memory_id: str
    ) -> dict[str, object] | None:
        with self._connection() as connection:
            memory = connection.execute(
                """
                SELECT archived_at FROM episodic_memories WHERE id = ?
                """,
                (memory_id,),
            ).fetchone()
            if memory is None:
                return None
            if memory["archived_at"] is None:
                raise EpisodicMemoryStateError("Episode is already active.")

            restored_at = self._now()
            connection.execute(
                "UPDATE episodic_memories SET archived_at = NULL WHERE id = ?",
                (memory_id,),
            )
            connection.execute(
                """
                INSERT INTO memory_retention_events (
                    id, episodic_memory_id, action, policy_version,
                    reason, actor, created_at
                ) VALUES (?, ?, 'restored', 'active_limit_fifo_v1',
                          'user_request', 'user', ?)
                """,
                (str(uuid4()), memory_id, restored_at),
            )
            self._enforce_active_episode_limit(
                connection, exclude_memory_id=memory_id
            )
            restored = connection.execute(
                """
                SELECT e.id, e.conversation_id, e.created_at,
                       COALESCE(e.message_id, e.correction_id) AS source_id,
                       e.archived_at,
                       CASE WHEN e.message_id IS NULL
                           THEN 'correction' ELSE 'message' END AS source_kind,
                       COALESCE(m.role, 'correction') AS role,
                       COALESCE(m.content, c.corrected_content) AS content
                FROM episodic_memories AS e
                LEFT JOIN messages AS m ON m.id = e.message_id
                LEFT JOIN corrections AS c ON c.id = e.correction_id
                WHERE e.id = ?
                """,
                (memory_id,),
            ).fetchone()
        return dict(restored)

    def _enforce_active_episode_limit(
        self,
        connection: sqlite3.Connection,
        *,
        exclude_memory_id: str | None = None,
    ) -> None:
        active_count = connection.execute(
            "SELECT COUNT(*) AS count FROM episodic_memories WHERE archived_at IS NULL"
        ).fetchone()["count"]
        overflow = active_count - self.active_episode_limit
        if overflow <= 0:
            return

        query = """
            SELECT id FROM episodic_memories
            WHERE archived_at IS NULL
        """
        parameters: tuple[str | int, ...] = ()
        if exclude_memory_id is not None:
            query += " AND id != ?"
            parameters = (exclude_memory_id,)
        query += " ORDER BY created_at, id LIMIT ?"
        parameters += (overflow,)
        oldest = connection.execute(query, parameters).fetchall()
        for row in oldest:
            archived_at = self._now()
            connection.execute(
                """
                UPDATE episodic_memories SET archived_at = ?
                WHERE id = ? AND archived_at IS NULL
                """,
                (archived_at, row["id"]),
            )
            connection.execute(
                """
                INSERT INTO memory_retention_events (
                    id, episodic_memory_id, action, policy_version,
                    reason, actor, created_at
                ) VALUES (?, ?, 'archived', 'active_limit_fifo_v1',
                          'active_episode_limit', 'retention_policy', ?)
                """,
                (str(uuid4()), row["id"], archived_at),
            )

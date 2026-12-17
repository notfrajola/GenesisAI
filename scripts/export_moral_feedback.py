"""Export ratings as a text-free dataset for offline Moral training."""
import argparse
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from genesis.api.conversation_store import ConversationStore
    from genesis.moral.constants import (
        MIN_MORAL_CONTENT_GROUPS,
        MIN_MORAL_TRAINING_EXAMPLES,
    )
    from genesis.moral.features import build_moral_features

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, default=Path("data") / "genesis.sqlite3"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = ConversationStore.read_moral_training_rows(args.database)
    if len(rows) < MIN_MORAL_TRAINING_EXAMPLES:
        raise ValueError(
            "Rate at least "
            f"{MIN_MORAL_TRAINING_EXAMPLES} episodic memories first."
        )
    content_groups = {str(row["group_key"]) for row in rows}
    if len(content_groups) < MIN_MORAL_CONTENT_GROUPS:
        raise ValueError(
            "Ratings must cover at least "
            f"{MIN_MORAL_CONTENT_GROUPS} distinct contents."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    group_tokens = {
        group_key: secrets.token_hex(32) for group_key in content_groups
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as dataset_file:
        for row in rows:
            record = {
                "group_key": group_tokens[str(row["group_key"])],
                "features": build_moral_features(
                    created_at=str(row["created_at"]),
                    reference_time=str(row["reference_time"]),
                    recurrence_count=int(row["recurrence_count"]),
                    source_kind=str(row["source_kind"]),
                    correction_status=(
                        str(row["correction_status"])
                        if row["correction_status"] is not None
                        else None
                    ),
                ),
                "target": int(row["retention_priority"]) / 100,
            }
            dataset_file.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )
    print(
        f"Exportadas {len(rows)} avaliações em {len(content_groups)} grupos. "
        "O arquivo não contém textos, IDs de memória nem sinalizações de sensibilidade."
    )
    print(f"Dataset local: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Export active episodic sources as a local resumidor labeling template."""
import argparse
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from genesis.api.conversation_store import ConversationStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data") / "genesis.sqlite3",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    if type(args.limit) is not int or not 1 <= args.limit <= 500:
        raise ValueError("limit must be between 1 and 500.")
    store = ConversationStore(args.database)
    memories = store.list_episodic_memories(limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for memory in memories:
            record = {
                "group_key": secrets.token_hex(32),
                "source": str(memory["content"]),
                "summary": "",
            }
            output.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
    print(
        f"Exportados {len(memories)} episódios locais como modelo de rotulagem."
    )
    print("Preencha summary; linhas vazias serão rejeitadas pelo leitor.")
    print(f"Arquivo: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

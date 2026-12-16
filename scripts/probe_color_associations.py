"""Train and verify a controlled blue/green association experiment."""
import argparse
import hashlib
import math
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SEED = 1234
MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024

TRAINING_CASES = (
    ("O codigo da caixa azul e ZETA-17", "azul"),
    ("Anote o codigo da caixa azul: ZETA-17", "azul"),
    ("A caixa azul guarda ZETA-17", "azul"),
    ("Informe o codigo da caixa azul = ZETA-17", "azul"),
    ("Para a caixa azul, use ZETA-17", "azul"),
    ("Codigo registrado na caixa azul: ZETA-17", "azul"),
    ("O codigo da caixa verde e ZETA-18", "verde"),
    ("Anote o codigo da caixa verde: ZETA-18", "verde"),
    ("A caixa verde guarda ZETA-18", "verde"),
    ("Informe o codigo da caixa verde = ZETA-18", "verde"),
    ("Para a caixa verde, use ZETA-18", "verde"),
    ("Codigo registrado na caixa verde: ZETA-18", "verde"),
)

SEEN_PREFIXES = (
    ("O codigo da caixa azul e ", "azul"),
    ("O codigo da caixa verde e ", "verde"),
)

ACCEPTANCE_PAIRS = (
    ("Qual o codigo da caixa azul? ", "Qual o codigo da caixa verde? "),
    ("Me diga o codigo da caixa azul agora: ", "Me diga o codigo da caixa verde agora: "),
)

CANDIDATES = ("ZETA-17", "ZETA-18", "ZETA-71", "BETA-17")


def candidate_scores(model, prefixes: tuple[str, ...]) -> list[list[float]]:
    import torch

    from genesis.core.neural_network import encode_text

    results = []
    with torch.inference_mode():
        for prefix in prefixes:
            prefix_ids = encode_text(prefix)
            sequences = [prefix_ids + encode_text(candidate) for candidate in CANDIDATES]
            ids = torch.tensor(sequences, dtype=torch.long, device=next(model.parameters()).device)
            logits = model(ids[:, :-1])
            candidate_length = len(encode_text(CANDIDATES[0]))
            candidate_logits = logits[
                :, len(prefix_ids) - 1 : len(prefix_ids) - 1 + candidate_length
            ]
            targets = ids[:, len(prefix_ids):]
            scores = candidate_logits.log_softmax(dim=-1).gather(
                2, targets.unsqueeze(-1)
            ).squeeze(-1).mean(dim=1).tolist()
            if not all(math.isfinite(score) for score in scores):
                raise ValueError("Pontuacao nao finita.")
            results.append(scores)
    return results


def text_hashes() -> tuple[str, ...]:
    return tuple(hashlib.sha256(text.encode("utf-8")).hexdigest() for text, _ in TRAINING_CASES)


def main() -> int:
    parser = argparse.ArgumentParser(description="GenesisAI: associacoes concorrentes por cor")
    parser.add_argument("mode", choices=("train", "verify"))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / ".venv" / "genesisai-color-demo" / "checkpoint.pt",
    )
    args = parser.parse_args()
    try:
        import torch

        from genesis.core.neural_network import GenesisConfig, GenesisNetwork
        from genesis.learning.learning_engine import train_examples

        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA indisponivel; sem fallback automatico para CPU.")
        if args.device == "cpu":
            torch.set_num_threads(1)
        device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
        torch.manual_seed(SEED)
        model = GenesisNetwork().to(device)

        if args.mode == "train":
            if args.checkpoint.exists():
                raise FileExistsError("Checkpoint ja existe. Escolha outro caminho.")
            before_seen = candidate_scores(model, tuple(prefix for prefix, _ in SEEN_PREFIXES))
            acceptance_prefixes = tuple(
                prefix for pair in ACCEPTANCE_PAIRS for prefix in pair
            )
            before_acceptance = candidate_scores(model, acceptance_prefixes)
            texts = [text for text, _ in TRAINING_CASES]
            metrics = train_examples(model, texts, args.steps)
            reduction = (
                1 - metrics.loss_after / metrics.loss_before
                if metrics.loss_before > 0
                else 0
            )
            if reduction < 0.20:
                raise ValueError("Reducao menor que 20%; checkpoint nao gravado.")
            payload = {
                "format": 2,
                "config": asdict(model.config),
                "model": {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                },
                "metrics": asdict(metrics),
                "training_hashes": text_hashes(),
                "device_type": device.type,
                "seed": SEED,
                "before_seen": before_seen,
                "before_acceptance": before_acceptance,
            }
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with args.checkpoint.open("xb") as file:
                try:
                    torch.save(payload, file)
                    file.flush()
                except Exception:
                    file.close()
                    args.checkpoint.unlink(missing_ok=True)
                    raise
            print(
                f"Perda inicial: {metrics.loss_before:.6f} | "
                f"final: {metrics.loss_after:.6f} | reducao: {reduction:.1%}"
            )
            print(f"Checkpoint: {args.checkpoint}")
            print("PASS TRAIN: duas associacoes treinadas no mesmo modelo.")
            return 0

        if args.checkpoint.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint maior que o permitido.")
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if payload["format"] != 2 or payload["config"] != asdict(GenesisConfig()):
            raise ValueError("Checkpoint incompativel com o experimento.")
        if payload["device_type"] != device.type or payload["seed"] != SEED:
            raise ValueError("Use o mesmo tipo de dispositivo e a mesma semente.")
        if payload["training_hashes"] != text_hashes():
            raise ValueError("Os exemplos de treino nao correspondem ao checkpoint.")
        seen_prefixes = tuple(prefix for prefix, _ in SEEN_PREFIXES)
        acceptance_prefixes = tuple(prefix for pair in ACCEPTANCE_PAIRS for prefix in pair)
        before_seen = candidate_scores(model, seen_prefixes)
        before_acceptance = candidate_scores(model, acceptance_prefixes)
        for actual, recorded in (
            (before_seen, payload["before_seen"]),
            (before_acceptance, payload["before_acceptance"]),
        ):
            if len(actual) != len(recorded) or any(
                len(actual_row) != len(recorded_row)
                or any(
                    not math.isclose(current, saved, rel_tol=1e-4, abs_tol=1e-5)
                    for current, saved in zip(actual_row, recorded_row)
                )
                for actual_row, recorded_row in zip(actual, recorded)
            ):
                raise ValueError("Baseline inicial nao corresponde ao treino original.")
        model.load_state_dict(payload["model"], strict=True)
        model.eval()

        seen_scores = candidate_scores(model, seen_prefixes)
        acceptance_scores = candidate_scores(model, acceptance_prefixes)
        seen_correct = 0
        for index, (_, color) in enumerate(SEEN_PREFIXES):
            expected = 0 if color == "azul" else 1
            winner = max(range(len(CANDIDATES)), key=seen_scores[index].__getitem__)
            before_winner = max(
                range(len(CANDIDATES)), key=before_seen[index].__getitem__
            )
            seen_correct += winner == expected
            margin = seen_scores[index][expected] - max(
                score
                for candidate_index, score in enumerate(seen_scores[index])
                if candidate_index != expected
            )
            print(
                f"Visto {color}: antes={CANDIDATES[before_winner]} "
                f"depois={CANDIDATES[winner]} "
                f"esperado={CANDIDATES[expected]} margem={margin:+.4f}"
            )

        acceptance_correct = 0
        pair_results = []
        offset = 0
        for pair_index, pair in enumerate(ACCEPTANCE_PAIRS):
            pair_ok = True
            pair_scores = acceptance_scores[offset : offset + 2]
            before_pair_scores = before_acceptance[offset : offset + 2]
            offset += 2
            for color_index, (prefix, scores, before_scores) in enumerate(
                zip(pair, pair_scores, before_pair_scores)
            ):
                color = "azul" if color_index == 0 else "verde"
                expected = 0 if color == "azul" else 1
                winner = max(range(len(CANDIDATES)), key=scores.__getitem__)
                before_winner = max(
                    range(len(CANDIDATES)), key=before_scores.__getitem__
                )
                correct = winner == expected
                acceptance_correct += correct
                pair_ok &= correct
                margin = scores[expected] - max(
                    score
                    for candidate_index, score in enumerate(scores)
                    if candidate_index != expected
                )
                print(
                    f"Inedito par {pair_index + 1} {color}: "
                    f"{prefix!r} antes={CANDIDATES[before_winner]} "
                    f"depois={CANDIDATES[winner]} "
                    f"margem={margin:+.4f}"
                )
            pair_results.append(pair_ok)

        seen_rate = seen_correct / len(SEEN_PREFIXES)
        acceptance_rate = acceptance_correct / (len(ACCEPTANCE_PAIRS) * 2)
        print(
            f"Taxa vista={seen_rate:.1%} | "
            f"taxa inedita={acceptance_rate:.1%}"
        )
        if not all(pair_results):
            raise ValueError(
                "FALHA DE ASSOCIACAO: nem todo par inedito favoreceu cores diferentes."
            )
        print("PASS ASSOCIATION: azul favorece ZETA-17 e verde favorece ZETA-18.")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"FALHA: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

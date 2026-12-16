"""Train an offline candidate from approved replay examples on an RTX 4080."""
import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Treina e avalia um candidato offline sem alterar o baseline."
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--database", type=Path, default=ROOT / "data" / "genesis.sqlite3"
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    try:
        import torch

        from genesis.api.conversation_store import read_approved_replay_examples
        from genesis.core.checkpoints import load_checkpoint
        from genesis.core.configuration import (
            load_model_config,
            load_replay_buffer_size,
        )
        from genesis.core.neural_network import GenesisNetwork
        from genesis.learning.candidate_training import (
            load_validation_examples,
            mean_validation_loss,
            require_held_out_prompts,
            save_candidate_if_acceptable,
        )
        from genesis.learning.learning_engine import (
            evaluate_prompt_targets,
            train_prompt_targets,
        )

        baseline_path = args.baseline.resolve()
        candidate_path = args.candidate.resolve()
        if args.steps < 1 or args.steps > 500:
            raise ValueError("Use entre 1 e 500 passos.")
        if args.batch_size < 1:
            raise ValueError("batch-size deve ser pelo menos 1.")
        if args.seed < 0:
            raise ValueError("seed deve ser nao negativo.")
        if baseline_path == candidate_path:
            raise ValueError("Candidate path must not overwrite the baseline.")
        if candidate_path.exists():
            raise FileExistsError(f"Candidate checkpoint already exists: {candidate_path}")
        if not args.database.is_file():
            raise FileNotFoundError(f"Conversation database not found: {args.database}")

        replay = read_approved_replay_examples(
            args.database, limit=load_replay_buffer_size()
        )
        training_examples: list[tuple[str, str]] = []
        for item in replay:
            prompt = item["prompt_snapshot"]
            target = item["target_text"]
            if not isinstance(prompt, str) or not isinstance(target, str):
                raise TypeError("Replay contains an invalid prompt or target.")
            training_examples.append((prompt, target))
        if not training_examples:
            raise ValueError("Replay buffer has no approved examples.")
        validation_examples = load_validation_examples(args.validation)
        require_held_out_prompts(training_examples, validation_examples)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponivel; sem fallback para CPU.")
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(device)
        if "RTX 4080" not in gpu_name:
            raise RuntimeError(f"Esperada RTX 4080; GPU detectada: {gpu_name}")

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model = GenesisNetwork(load_model_config()).to(device)
        load_checkpoint(model, baseline_path, map_location=device)

        baseline_losses = evaluate_prompt_targets(model, validation_examples)
        baseline_loss = mean_validation_loss(baseline_losses)
        training_metrics = train_prompt_targets(
            model,
            training_examples,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        candidate_losses = evaluate_prompt_targets(model, validation_examples)
        candidate_loss = mean_validation_loss(candidate_losses)

        print(
            f"GPU: {gpu_name}\n"
            f"Exemplos aprovados: {len(training_examples)} | "
            f"validacao independente: {len(validation_examples)}\n"
            f"Loss de treino: {training_metrics.loss_before:.6f} -> "
            f"{training_metrics.loss_after:.6f}\n"
            f"Loss de validacao: {baseline_loss:.6f} -> {candidate_loss:.6f}"
        )
        accepted = save_candidate_if_acceptable(
            model,
            candidate_path,
            seed=args.seed,
            baseline_losses=baseline_losses,
            candidate_losses=candidate_losses,
            evaluation={
                "suite": "offline_candidate_validation_v1",
                "validation_examples": len(validation_examples),
                "training_examples": len(training_examples),
                "training_steps": training_metrics.steps,
                "baseline_validation_loss": baseline_loss,
                "candidate_validation_loss": candidate_loss,
            },
        )
        if not accepted:
            print(
                "REJECTED: a loss de validacao regrediu em pelo menos um exemplo; "
                "baseline preservado e nenhum candidato salvo."
            )
            return 3

        torch.cuda.synchronize(device)
        print(f"ACCEPTED: candidato salvo em {candidate_path}")
        print("Baseline mantido sem alteracoes; promocao/rollback continuam manuais.")
        return 0
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        sqlite3.Error,
    ) as error:
        print(f"FALHA OFFLINE CANDIDATE: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

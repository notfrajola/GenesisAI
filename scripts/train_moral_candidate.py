"""Fit an offline Moral candidate from explicitly rated episodic memories."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    import torch

    from genesis.moral.checkpoints import save_candidate_if_improved
    from genesis.moral.constants import (
        MIN_MORAL_CONTENT_GROUPS,
        MIN_MORAL_TRAINING_EXAMPLES,
        MORAL_VALIDATION_SUITE,
    )
    from genesis.moral.training import (
        read_moral_training_dataset,
        train_moral_priority_model,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    examples = read_moral_training_dataset(args.dataset)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel; treino Moral sem fallback para CPU.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    if "RTX 4080" not in gpu_name:
        raise RuntimeError(f"Esperada RTX 4080; GPU detectada: {gpu_name}")
    if (
        len(examples) < MIN_MORAL_TRAINING_EXAMPLES
        or len({example.group_key for example in examples})
        < MIN_MORAL_CONTENT_GROUPS
    ):
        raise ValueError(
            "Moral training requires at least "
            f"{MIN_MORAL_TRAINING_EXAMPLES} ratings across "
            f"{MIN_MORAL_CONTENT_GROUPS} distinct contents."
        )
    model, metrics = train_moral_priority_model(
        examples,
        steps=args.steps,
        batch_size=args.batch_size,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        device=device,
    )
    evaluation: dict[str, str | int | float] = {
        "suite": MORAL_VALIDATION_SUITE,
        "baseline_validation_mae": metrics.baseline_validation_mae,
        "candidate_validation_mae": metrics.candidate_validation_mae,
        "training_mae": metrics.training_mae,
        "training_examples": metrics.training_examples,
        "validation_examples": metrics.validation_examples,
        "training_steps": metrics.training_steps,
        "seed": args.seed,
        "content_groups": len({example.group_key for example in examples}),
    }
    saved = save_candidate_if_improved(
        model,
        args.candidate,
        seed=args.seed,
        baseline_mae=metrics.baseline_validation_mae,
        candidate_mae=metrics.candidate_validation_mae,
        evaluation=evaluation,
    )
    print(f"GPU: {gpu_name}")
    print(
        f"Exemplos: treino={metrics.training_examples} "
        f"validacao={metrics.validation_examples}"
    )
    print(
        "MAE normalizado: "
        f"baseline={metrics.baseline_validation_mae:.4f} "
        f"candidato={metrics.candidate_validation_mae:.4f} "
        f"treino={metrics.training_mae:.4f}"
    )
    if not saved:
        print(
            "Candidato rejeitado: nao superou o baseline constante no conjunto "
            "de validacao. Nenhum checkpoint foi salvo."
        )
        return 2
    print(f"Checkpoint Moral candidato salvo: {args.candidate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

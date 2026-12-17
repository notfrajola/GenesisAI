"""Train and validate an independent local entity extractor."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    import torch

    from genesis.personality.entity_checkpoints import (
        save_entity_candidate_if_improved,
    )
    from genesis.personality.entity_constants import (
        ENTITY_EXTRACTOR_VALIDATION_SUITE,
        MIN_ENTITY_CONTENT_GROUPS,
        MIN_ENTITY_TRAINING_EXAMPLES,
    )
    from genesis.personality.entity_training import (
        read_entity_training_dataset,
        train_entity_extractor,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    examples, labels = read_entity_training_dataset(args.dataset)
    if (
        len(examples) < MIN_ENTITY_TRAINING_EXAMPLES
        or len({item.group_key for item in examples})
        < MIN_ENTITY_CONTENT_GROUPS
    ):
        raise ValueError(
            "Entity training requires at least "
            f"{MIN_ENTITY_TRAINING_EXAMPLES} examples across "
            f"{MIN_ENTITY_CONTENT_GROUPS} distinct content groups."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel; o treino exige RTX 4080.")
    gpu_name = torch.cuda.get_device_name(torch.device("cuda:0"))
    if "RTX 4080" not in gpu_name:
        raise RuntimeError(f"Esperada RTX 4080; GPU detectada: {gpu_name}")

    model, metrics = train_entity_extractor(
        examples,
        labels,
        steps=args.steps,
        batch_size=args.batch_size,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        device=torch.device("cuda:0"),
    )
    passed = metrics.candidate_accuracy > metrics.baseline_accuracy
    evaluation: dict[str, str | int | float] = {
        "suite": ENTITY_EXTRACTOR_VALIDATION_SUITE,
        "passed": 1 if passed else 0,
        "baseline_accuracy": metrics.baseline_accuracy,
        "candidate_accuracy": metrics.candidate_accuracy,
        "training_examples": metrics.training_examples,
        "validation_examples": metrics.validation_examples,
        "training_steps": metrics.training_steps,
        "seed": args.seed,
        "content_groups": len({item.group_key for item in examples}),
        "label_count": len(labels),
    }
    saved = (
        save_entity_candidate_if_improved(
            model,
            labels,
            args.candidate,
            seed=args.seed,
            baseline_accuracy=metrics.baseline_accuracy,
            candidate_accuracy=metrics.candidate_accuracy,
            evaluation=evaluation,
        )
        if passed
        else False
    )
    print(f"GPU: {gpu_name}")
    print(
        f"Exemplos: treino={metrics.training_examples} "
        f"validacao={metrics.validation_examples}"
    )
    print(
        "Acuracia: "
        f"baseline={metrics.baseline_accuracy:.4f} "
        f"candidato={metrics.candidate_accuracy:.4f}"
    )
    if not saved:
        print(
            "Candidato rejeitado: nao superou o baseline no conjunto "
            "agrupado. Nenhum checkpoint foi salvo."
        )
        return 2
    print(f"Checkpoint do extrator candidato salvo: {args.candidate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

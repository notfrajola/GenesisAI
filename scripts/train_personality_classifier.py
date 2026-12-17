"""Train and validate an independent local personality classifier."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    import torch

    from genesis.personality.checkpoints import (
        save_personality_candidate_if_improved,
    )
    from genesis.personality.constants import (
        MIN_PERSONALITY_CONTENT_GROUPS,
        MIN_PERSONALITY_TRAINING_EXAMPLES,
        PERSONALITY_CLASSIFIER_VALIDATION_SUITE,
    )
    from genesis.personality.training import (
        read_personality_training_dataset,
        train_personality_classifier,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    examples, topic_names = read_personality_training_dataset(args.dataset)
    if (
        len(examples) < MIN_PERSONALITY_TRAINING_EXAMPLES
        or len({item.group_key for item in examples})
        < MIN_PERSONALITY_CONTENT_GROUPS
    ):
        raise ValueError(
            "Personality training requires at least "
            f"{MIN_PERSONALITY_TRAINING_EXAMPLES} examples across "
            f"{MIN_PERSONALITY_CONTENT_GROUPS} distinct content groups."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel; o treino exige RTX 4080.")
    gpu_name = torch.cuda.get_device_name(torch.device("cuda:0"))
    if "RTX 4080" not in gpu_name:
        raise RuntimeError(f"Esperada RTX 4080; GPU detectada: {gpu_name}")

    model, metrics = train_personality_classifier(
        examples,
        topic_names,
        steps=args.steps,
        batch_size=args.batch_size,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        device=torch.device("cuda:0"),
    )
    passed = (
        metrics.candidate_style_mae < metrics.baseline_style_mae
        and metrics.candidate_topic_accuracy > metrics.baseline_topic_accuracy
    )
    evaluation: dict[str, str | int | float] = {
        "suite": PERSONALITY_CLASSIFIER_VALIDATION_SUITE,
        "passed": 1 if passed else 0,
        "baseline_style_mae": metrics.baseline_style_mae,
        "candidate_style_mae": metrics.candidate_style_mae,
        "baseline_topic_accuracy": metrics.baseline_topic_accuracy,
        "candidate_topic_accuracy": metrics.candidate_topic_accuracy,
        "training_examples": metrics.training_examples,
        "validation_examples": metrics.validation_examples,
        "training_steps": metrics.training_steps,
        "seed": args.seed,
        "content_groups": len({item.group_key for item in examples}),
        "topic_count": len(topic_names),
    }
    saved = (
        save_personality_candidate_if_improved(
            model,
            topic_names,
            args.candidate,
            seed=args.seed,
            baseline_style_mae=metrics.baseline_style_mae,
            candidate_style_mae=metrics.candidate_style_mae,
            baseline_topic_accuracy=metrics.baseline_topic_accuracy,
            candidate_topic_accuracy=metrics.candidate_topic_accuracy,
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
        "Estilo MAE: "
        f"baseline={metrics.baseline_style_mae:.4f} "
        f"candidato={metrics.candidate_style_mae:.4f}"
    )
    print(
        "Topicos acuracia: "
        f"baseline={metrics.baseline_topic_accuracy:.4f} "
        f"candidato={metrics.candidate_topic_accuracy:.4f}"
    )
    if not saved:
        print(
            "Candidato rejeitado: nao superou simultaneamente estilo e topicos "
            "no conjunto agrupado. Nenhum checkpoint foi salvo."
        )
        return 2
    print(f"Checkpoint do classificador candidato salvo: {args.candidate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

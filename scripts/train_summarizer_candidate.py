"""Fit and validate an independent local summarizer candidate."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    import torch

    from genesis.core.configuration import load_model_config
    from genesis.memory.checkpoints import save_candidate_if_improved
    from genesis.memory.constants import (
        MIN_SUMMARIZER_CONTENT_GROUPS,
        MIN_SUMMARIZER_EXAMPLES,
        SUMMARIZER_VALIDATION_SUITE,
    )
    from genesis.memory.training import (
        read_summarizer_dataset,
        train_summarizer_model,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    examples = read_summarizer_dataset(args.dataset)
    if (
        len(examples) < MIN_SUMMARIZER_EXAMPLES
        or len({example.group_key for example in examples})
        < MIN_SUMMARIZER_CONTENT_GROUPS
    ):
        raise ValueError(
            "Summarizer training requires at least "
            f"{MIN_SUMMARIZER_EXAMPLES} examples across "
            f"{MIN_SUMMARIZER_CONTENT_GROUPS} distinct content groups."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel; o treino do resumidor requer RTX 4080.")
    gpu_name = torch.cuda.get_device_name(torch.device("cuda:0"))
    if "RTX 4080" not in gpu_name:
        raise RuntimeError(f"Esperada RTX 4080; GPU detectada: {gpu_name}")

    model, metrics = train_summarizer_model(
        examples,
        config=load_model_config(),
        steps=args.steps,
        batch_size=args.batch_size,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        device=torch.device("cuda:0"),
    )
    evaluation: dict[str, str | int | float] = {
        "suite": SUMMARIZER_VALIDATION_SUITE,
        "baseline_validation_score": metrics.baseline_validation_score,
        "candidate_validation_score": metrics.candidate_validation_score,
        "training_score": metrics.training_score,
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
        baseline_score=metrics.baseline_validation_score,
        candidate_score=metrics.candidate_validation_score,
        evaluation=evaluation,
    )
    print(f"GPU: {gpu_name}")
    print(
        f"Exemplos: treino={metrics.training_examples} "
        f"validacao={metrics.validation_examples}"
    )
    print(
        "Similaridade: "
        f"baseline={metrics.baseline_validation_score:.4f} "
        f"candidato={metrics.candidate_validation_score:.4f} "
        f"treino={metrics.training_score:.4f}"
    )
    if not saved:
        print(
            "Candidato rejeitado: nao superou o baseline extrativo no conjunto "
            "de validacao. Nenhum checkpoint foi salvo."
        )
        return 2
    print(f"Checkpoint do resumidor candidato salvo: {args.candidate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

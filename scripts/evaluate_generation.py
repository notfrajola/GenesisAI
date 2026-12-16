"""Train and objectively evaluate two short byte-level continuations on RTX 4080."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SEED = 1234
MIN_LOSS_REDUCTION = 0.20
TRAINING_EXAMPLES = (
    "User: A:\nGenesis: Z",
    "User: B:\nGenesis: Y",
)
EVALUATION_CASES = (
    ("User: A:\nGenesis: ", "Z"),
    ("User: B:\nGenesis: ", "Y"),
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Avalia continuacoes controladas do Genesis na RTX 4080."
    )
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / ".venv" / "genesisai-chat-probe" / "checkpoint.pt",
    )
    args = parser.parse_args()
    try:
        import torch

        from genesis.core.checkpoints import save_checkpoint
        from genesis.core.configuration import load_model_config
        from genesis.core.generation import (
            CONTROLLED_GENERATION_SUITE,
            generate_text,
        )
        from genesis.core.neural_network import GenesisNetwork
        from genesis.learning.learning_engine import train_examples

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponivel; sem fallback para CPU.")
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(device)
        if "RTX 4080" not in gpu_name:
            raise RuntimeError(f"Esperada RTX 4080; GPU detectada: {gpu_name}")

        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = GenesisNetwork(load_model_config()).to(device)
        metrics = train_examples(model, list(TRAINING_EXAMPLES), steps=args.steps)
        reduction = (
            1 - metrics.loss_after / metrics.loss_before
            if metrics.loss_before > 0
            else 0
        )
        print(
            f"GPU: {gpu_name}\n"
            f"Perda inicial: {metrics.loss_before:.6f} | "
            f"final: {metrics.loss_after:.6f} | reducao: {reduction:.1%}"
        )
        if reduction < MIN_LOSS_REDUCTION:
            raise ValueError("Reducao de perda menor que 20%.")

        for prompt, expected in EVALUATION_CASES:
            generated = generate_text(model, prompt, max_new_bytes=1)
            print(f"{prompt!r} -> {generated!r} (esperado {expected!r})")
            if generated != expected:
                raise ValueError(
                    f"Continuacao incorreta para {prompt!r}: {generated!r}."
                )

        print(
            "Limite: os dois prefixos sao os mesmos exemplos usados no treino; "
            "isso valida apenas a continuacao exata, nao generalizacao."
        )
        save_checkpoint(
            model,
            args.checkpoint,
            seed=SEED,
            evaluation={
                "suite": CONTROLLED_GENERATION_SUITE,
                "cases": len(EVALUATION_CASES),
                "passed": len(EVALUATION_CASES),
                "loss_reduction": reduction,
            },
        )
        torch.cuda.synchronize(device)
        print(f"Checkpoint experimental: {args.checkpoint}")
        print("PASS CONTROLLED GENERATION: duas continuacoes corretas.")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"FALHA CONTROLLED GENERATION: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

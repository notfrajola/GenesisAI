"""Verify the model configuration, CUDA device, and checkpoint round-trip on RTX 4080."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SEED = 1234
PARAMETER_TOLERANCE = 0.05


def main() -> int:
    try:
        import torch
        import yaml

        from genesis.core.checkpoints import load_checkpoint, save_checkpoint
        from genesis.core.configuration import load_model_config
        from genesis.core.neural_network import GenesisNetwork, encode_text

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponivel; o teste nao usa fallback para CPU.")
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(device)
        if "RTX 4080" not in gpu_name:
            raise RuntimeError(f"Esperada RTX 4080; GPU detectada: {gpu_name}")

        config = load_model_config()
        settings = yaml.safe_load((ROOT / "config" / "genesis.yaml").read_text(encoding="utf-8"))
        target_parameters = settings["model"]["initial_target_parameters"]
        if type(target_parameters) is not int or target_parameters < 1:
            raise ValueError("initial_target_parameters deve ser um inteiro positivo.")

        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = GenesisNetwork(config).to(device).eval()
        actual_parameters = model.parameter_count()
        deviation = abs(actual_parameters - target_parameters) / target_parameters
        if deviation > PARAMETER_TOLERANCE:
            raise ValueError(
                f"Contagem fora da tolerancia: {actual_parameters:,} contra "
                f"alvo {target_parameters:,}."
            )

        prompt = torch.tensor(
            [encode_text("Genesis local smoke test")],
            dtype=torch.long,
            device=device,
        )
        with torch.inference_mode():
            expected_logits = model(prompt)
            repeated_logits = model(prompt)
        if expected_logits.shape != (1, prompt.shape[1], 256):
            raise RuntimeError(f"Shape de logits inesperado: {tuple(expected_logits.shape)}")
        if not bool(torch.isfinite(expected_logits).all()):
            raise RuntimeError("O modelo produziu logits nao finitos.")
        if not torch.equal(expected_logits, repeated_logits):
            raise RuntimeError("A inferencia repetida nao foi deterministica.")

        with tempfile.TemporaryDirectory(prefix="genesis-rtx4080-") as directory:
            checkpoint = Path(directory) / "round-trip.pt"
            save_checkpoint(model, checkpoint, seed=SEED)
            restored = GenesisNetwork(config).to(device).eval()
            load_checkpoint(restored, checkpoint, map_location=device)
            with torch.inference_mode():
                restored_logits = restored(prompt)
            if not torch.equal(expected_logits, restored_logits):
                raise RuntimeError("Os logits mudaram apos salvar e restaurar o checkpoint.")
            torch.cuda.synchronize(device)
            print(f"Checkpoint: {checkpoint.stat().st_size:,} bytes")

        print(f"GPU: {gpu_name}")
        print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
        print(f"Parametros: {actual_parameters:,} (alvo: {target_parameters:,})")
        print(f"Contexto: {config.context_bytes} bytes")
        print("PASS RTX 4080 SMOKE: CUDA, shape, determinismo e checkpoint.")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"FALHA RTX 4080 SMOKE: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

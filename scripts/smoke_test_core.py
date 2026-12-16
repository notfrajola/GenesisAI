"""Run with python scripts/smoke_test_core.py. CUDA is required by default."""
import argparse
import platform
import sys
from pathlib import Path

# Use the local src layout without requiring an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

EXPECTED_PARAMETERS = 5_178_240
SEED = 1234


def main() -> int:
    parser = argparse.ArgumentParser(description='GenesisAI: teste de inicializacao e inferencia')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    print(f'Python: {platform.python_version()} ({platform.system()})', flush=True)
    try:
        import torch
        from genesis.core.neural_network import BYTE_VOCAB_SIZE, GenesisNetwork, encode_text
    except ImportError as error:
        print(f'FALHA na importacao: {error}. Consulte o README.', file=sys.stderr)
        return 2

    print(f'PyTorch: {torch.__version__} | CUDA da build: {torch.version.cuda}', flush=True)
    try:
        if args.device == 'cuda' and not torch.cuda.is_available():
            print('FALHA: CUDA indisponivel. Sem fallback para CPU.', file=sys.stderr)
            print('Verifique nvidia-smi e a instalacao CUDA do PyTorch no README.', file=sys.stderr)
            return 3
        device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
        if device.type == 'cuda':
            print(f'GPU: {torch.cuda.get_device_name(device)}', flush=True)
        torch.manual_seed(SEED)  # Repeatable initialization for this diagnostic only.
        model = GenesisNetwork().to(device).eval()
        count = model.parameter_count()
        text = 'Ol\u00e1, Genesis! A\u00e7\u00e3o.'
        byte_ids = encode_text(text)
        tokens = torch.tensor([byte_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(tokens)
            expected_shape = (1, len(byte_ids), BYTE_VOCAB_SIZE)
            if tuple(logits.shape) != expected_shape:
                raise ValueError(f'Saida {tuple(logits.shape)}; esperada {expected_shape}')
            if not bool(torch.isfinite(logits).all().item()):
                raise ValueError('Saida contem NaN ou infinito')
            if count != EXPECTED_PARAMETERS:
                raise ValueError(f'Parametros: {count}; esperado {EXPECTED_PARAMETERS}')
            if logits.device != device or any(p.device != device for p in model.parameters()):
                raise ValueError(f'Parametros ou saida fora de {device}')
        print(f'Dispositivo: {logits.device} | Parametros: {count:,}')
        print(f'Entrada: {len(text)} caracteres / {len(byte_ids)} bytes UTF-8')
        print(f'Saida: {tuple(logits.shape)} | {logits.dtype} | todos os logits finitos')
        if device.type == 'cuda':
            print('PASS CUDA: nucleo executado na GPU.')
        else:
            print('PASS CPU: diagnostico auxiliar; nao valida CUDA.')
        return 0
    except (RuntimeError, ValueError, OSError) as error:
        print(f'FALHA durante teste em {args.device}: {error}', file=sys.stderr)
        return 4


if __name__ == '__main__':
    raise SystemExit(main())

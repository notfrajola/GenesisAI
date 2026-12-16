"""Train once and reload the checkpoint in a separate invocation."""
import argparse
import hashlib
import math
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SEED = 1234
MIN_IMPROVEMENT = 0.20
MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser(description='GenesisAI: treino local e recarga de pesos')
    parser.add_argument('mode', choices=('train', 'verify'))
    parser.add_argument('--text', required=True, help='Texto de teste fornecido pelo usuario')
    parser.add_argument('--steps', type=int, default=40, help='Passos do modo train')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / '.venv' / 'genesisai-learning-demo' / 'checkpoint.pt')
    args = parser.parse_args()
    try:
        import torch
        from genesis.core.neural_network import GenesisConfig, GenesisNetwork
        from genesis.learning.learning_engine import make_example, measure_loss, train_example

        if args.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA indisponivel; sem fallback automatico para CPU.')
        if args.device == 'cpu':
            torch.set_num_threads(1)
        device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
        text_hash = hashlib.sha256(args.text.encode('utf-8')).hexdigest()
        torch.manual_seed(SEED)
        print(f'Dispositivo: {torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}', flush=True)

        if args.mode == 'train':
            if args.checkpoint.exists():
                raise FileExistsError('Checkpoint ja existe. Escolha outro caminho com --checkpoint.')
            model = GenesisNetwork().to(device)
            metrics = train_example(model, args.text, args.steps)
            reduction = 1 - metrics.loss_after / metrics.loss_before if metrics.loss_before > 0 else 0
            print(f'Perda inicial: {metrics.loss_before:.6f} | final: {metrics.loss_after:.6f} | reducao: {reduction:.1%}')
            if reduction < MIN_IMPROVEMENT:
                raise ValueError('Reducao menor que 20%; checkpoint nao gravado.')
            payload = {
                'format': 1, 'config': asdict(model.config),
                'model': {name: value.detach().cpu() for name, value in model.state_dict().items()},
                'metrics': asdict(metrics), 'text_hash': text_hash, 'device_type': device.type,
            }
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with args.checkpoint.open('xb') as file:
                try:
                    torch.save(payload, file)
                    file.flush()
                except Exception:
                    file.close()
                    args.checkpoint.unlink(missing_ok=True)
                    raise
            print(f'Checkpoint: {args.checkpoint}')
            print('PASS LEARNING: perda caiu no exemplo de treino.')
            return 0

        if args.checkpoint.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError('Checkpoint maior que o permitido para este teste.')
        payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if payload['format'] != 1 or payload['config'] != asdict(GenesisConfig()):
            raise ValueError('Checkpoint de formato ou arquitetura diferente deste teste.')
        if payload['device_type'] != device.type or payload['text_hash'] != text_hash:
            raise ValueError('Use o mesmo texto e tipo de dispositivo usados no treino.')
        model = GenesisNetwork().to(device)
        inputs, targets = make_example(model, args.text)
        fresh = measure_loss(model, inputs, targets)
        model.load_state_dict(payload['model'], strict=True)
        restored = measure_loss(model, inputs, targets)
        recorded = payload['metrics']
        print(f'Perda com pesos iniciais: {fresh:.6f} | recarregada: {restored:.6f}')
        if not math.isclose(fresh, recorded['loss_before'], rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError('Baseline nao corresponde ao treino original.')
        if not math.isclose(restored, recorded['loss_after'], rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError('A perda recarregada nao corresponde ao treino original.')
        if fresh <= 0 or (1 - restored / fresh) < MIN_IMPROVEMENT - 1e-4:
            raise ValueError('O checkpoint nao preservou a reducao de perda esperada.')
        print('PASS RELOAD: checkpoint recuperado sem novo treino.')
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f'FALHA: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

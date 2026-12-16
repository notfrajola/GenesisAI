"""Read-only probe of the GenesisAI Learning 0.2.0 demo checkpoint."""
import argparse
import hashlib
import math
import sys
from dataclasses import asdict
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description='Compara previsoes antes e depois do treino, sem treinar.')
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args()
    root = args.root.resolve()
    checkpoint = args.checkpoint or root / '.venv/genesisai-learning-demo/checkpoint.pt'
    sys.path.insert(0, str(root / 'src'))
    training_text = 'O codigo da caxa azul e ZETA-17'
    target = 'ZETA-17'
    alternatives = ('ZETA-18', 'ZETA-71', 'BETA-17')
    cases = (
        ('Visto (controle)', 'O codigo da caxa azul e '),
        ('Correcao de grafia', 'O codigo da caixa azul e '),
        ('Reformulacao', 'Qual o codigo da caixa azul? '),
        ('Outra cor (controle)', 'O codigo da caixa verde e '),
    )
    try:
        import torch
        from genesis.core.neural_network import GenesisConfig, GenesisNetwork, encode_text
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA indisponivel, sem fallback automatico.')
        if checkpoint.stat().st_size > 64 * 1024 * 1024:
            raise ValueError('Checkpoint maior do que o esperado para o teste.')
        data = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if data['format'] != 1 or data['config'] != asdict(GenesisConfig()):
            raise ValueError('Checkpoint incompativel com o formato do teste Learning 0.2.0.')
        if data['text_hash'] != hashlib.sha256(training_text.encode('utf-8')).hexdigest():
            raise ValueError('O checkpoint nao corresponde ao texto exato informado neste teste.')
        device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
        torch.manual_seed(1234)
        model = GenesisNetwork().to(device).eval()
        candidates = (target,) + alternatives

        @torch.inference_mode()
        def score_all():
            results = []
            for _, prefix in cases:
                left = encode_text(prefix)
                items = [left + encode_text(candidate) for candidate in candidates]
                ids = torch.tensor(items, device=device, dtype=torch.long)
                start = len(left) - 1
                logits = model(ids[:, :-1])[:, start:]
                targets = ids[:, start+1:]
                scores = logits.log_softmax(dim=-1).gather(2, targets.unsqueeze(-1)).squeeze(-1).mean(dim=1).tolist()
                if not all(math.isfinite(score) for score in scores):
                    raise ValueError('Pontuacao nao finita.')
                results.append(scores)
            return results

        before = score_all()
        model.load_state_dict(data['model'], strict=True)
        after = score_all()
        print('Log-probabilidade media por byte (maior e melhor). Alvo:', target)
        for (label, prefix), a, b in zip(cases, before, after):
            print(f'\n{label}: {prefix!r}')
            for candidate, initial, trained in zip(candidates, a, b):
                print(f'  {candidate}  inicial={initial:.4f}  treinado={trained:.4f}')
            margin = b[0] - max(b[1:])
            print(f'  Margem do alvo sobre a melhor alternativa apos treino: {margin:+.4f}')
        print('\nConcluido: sem treino, sem gravar arquivos de resultados ou alterar o checkpoint.')
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f'FALHA: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

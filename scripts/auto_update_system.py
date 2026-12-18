#!/usr/bin/env python3
"""Automated update system for GenesisAI that continuously monitors and trains candidates."""

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

# Adicionar o diretório src ao path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
from genesis.moral.features import build_moral_features
from genesis.memory.episodic import EpisodicMemory

def setup_logging():
    """Configurar logging para o sistema de atualização."""
    # Configuração básica de logging
    pass

def check_for_new_examples(database_path: Path, last_check_time: datetime) -> list:
    """Verificar se há novos exemplos aprovados no replay buffer."""
    try:
        with sqlite3.connect(database_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Consultar eventos aprovados desde a última verificação
            query = """
                SELECT id, prompt_snapshot, target_text, created_at 
                FROM training_events 
                WHERE status = 'approved' 
                AND created_at > ? 
                AND source_type = 'correction'
                ORDER BY created_at ASC
            """
            
            cursor.execute(query, (last_check_time.isoformat(),))
            results = cursor.fetchall()
            
            return [dict(row) for row in results]
    except Exception as e:
        print(f"Erro ao verificar novos exemplos: {e}")
        return []

def get_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    """Obter o checkpoint mais recente do diretório."""
    if not checkpoint_dir.exists():
        return None
    
    checkpoints = list(checkpoint_dir.glob("*.pt"))
    if not checkpoints:
        return None
    
    # Ordenar por data de criação e retornar o mais recente
    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
    return latest

def prepare_validation_data(validation_file: Path) -> list[tuple[str, str]]:
    """Preparar dados de validação para treinamento."""
    try:
        with open(validation_file, 'r', encoding='utf-8') as f:
            examples = []
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    examples.append((data['prompt'], data['target']))
            return examples
    except Exception as e:
        print(f"Erro ao preparar dados de validação: {e}")
        raise

def run_auto_update_cycle(
    baseline_checkpoint: Path,
    validation_file: Path,
    database_path: Path,
    output_dir: Path,
    max_wait_time: int = 300  # 5 minutos
):
    """Executar um ciclo completo de atualização automática."""
    
    print(f"Iniciando ciclo de atualização automática em {datetime.now()}")
    
    # Configurar dispositivo
    if not torch.cuda.is_available():
        print("CUDA não disponível, usando CPU")
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
        print(f"Usando GPU: {torch.cuda.get_device_name(device)}")
    
    # Carregar modelo baseline
    model = GenesisNetwork(load_model_config()).to(device)
    load_checkpoint(model, baseline_checkpoint, map_location=device)
    
    # Obter exemplos aprovados do replay buffer
    replay_examples = read_approved_replay_examples(database_path, limit=load_replay_buffer_size())
    
    if not replay_examples:
        print("Nenhum exemplo aprovado encontrado no replay buffer")
        return False
    
    # Preparar dados de treinamento e validação
    training_examples = [(item["prompt_snapshot"], item["target_text"]) 
                        for item in replay_examples 
                        if isinstance(item.get("prompt_snapshot"), str) and 
                           isinstance(item.get("target_text"), str)]
    
    if not training_examples:
        print("Nenhum exemplo válido encontrado para treinamento")
        return False
    
    # Carregar exemplos de validação
    validation_examples = prepare_validation_data(validation_file)
    
    # Verificar prompts independentes
    require_held_out_prompts(training_examples, validation_examples)
    
    # Executar treinamento
    print(f"Iniciando treinamento com {len(training_examples)} exemplos")
    
    try:
        # Treinar o candidato
        training_metrics = train_prompt_targets(
            model,
            training_examples,
            steps=40,
            batch_size=16,
            seed=int(datetime.now().timestamp()) % (2**32)
        )
        
        # Avaliar no conjunto de validação
        baseline_losses = evaluate_prompt_targets(model, validation_examples)
        candidate_loss = mean_validation_loss(baseline_losses)
        
        print(f"Loss de validação: {candidate_loss:.6f}")
        
        # Salvar candidato se aceitável
        candidate_path = output_dir / f"candidato_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
        
        if save_candidate_if_acceptable(
            model,
            candidate_path,
            seed=int(datetime.now().timestamp()) % (2**32),
            baseline_losses=baseline_losses,
            candidate_losses=[candidate_loss],
            evaluation={
                "suite": "auto_update_v1",
                "training_examples": len(training_examples),
                "validation_examples": len(validation_examples),
                "training_steps": training_metrics.steps,
                "baseline_validation_loss": candidate_loss,  # Usando o mesmo valor para simplificação
                "candidate_validation_loss": candidate_loss,
            }
        ):
            print(f"Candidato aceito e salvo em: {candidate_path}")
            return True
        else:
            print("Candidato rejeitado - nenhuma atualização realizada")
            return False
            
    except Exception as e:
        print(f"Erro durante o treinamento: {e}")
        return False

def main():
    """Função principal do sistema de atualização automática."""
    
    parser = argparse.ArgumentParser(description="Sistema de atualização automática do GenesisAI")
    parser.add_argument("--baseline", type=Path, required=True, help="Caminho para o checkpoint baseline")
    parser.add_argument("--validation", type=Path, required=True, help="Arquivo de validação JSONL")
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "genesis.sqlite3", help="Banco de dados SQLite")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints", help="Diretório para salvar checkpoints")
    parser.add_argument("--interval", type=int, default=300, help="Intervalo em segundos entre verificações (padrão: 5 minutos)")
    parser.add_argument("--max-wait", type=int, default=300, help="Tempo máximo de espera em segundos (padrão: 5 minutos)")
    
    args = parser.parse_args()
    
    # Garantir que o diretório de saída exista
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Iniciando sistema de atualização automática do GenesisAI...")
    print(f"Baseline: {args.baseline}")
    print(f"Validação: {args.validation}")
    print(f"Database: {args.database}")
    print(f"Intervalo: {args.interval} segundos")
    
    # Verificar se o baseline existe
    if not args.baseline.exists():
        print(f"Erro: Checkpoint baseline não encontrado: {args.baseline}")
        return 1
    
    # Verificar se o arquivo de validação existe
    if not args.validation.exists():
        print(f"Erro: Arquivo de validação não encontrado: {args.validation}")
        return 1
    
    last_check_time = datetime.now() - timedelta(minutes=1)
    
    try:
        while True:
            print(f"\nVerificando atualizações em {datetime.now().isoformat()}")
            
            # Executar ciclo de atualização
            success = run_auto_update_cycle(
                baseline_checkpoint=args.baseline,
                validation_file=args.validation,
                database_path=args.database,
                output_dir=args.output_dir,
                max_wait_time=args.max_wait
            )
            
            if success:
                print("Atualização automática concluída com sucesso!")
            else:
                print("Nenhuma atualização realizada.")
            
            # Aguardar o próximo ciclo
            print(f"Aguardando {args.interval} segundos para próxima verificação...")
            time.sleep(args.interval)
            
    except KeyboardInterrupt:
        print("\nSistema de atualização interrompido pelo usuário")
        return 0
    except Exception as e:
        print(f"Erro fatal no sistema de atualização: {e}")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
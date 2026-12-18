#!/usr/bin/env python3
"""Script para configurar e inicializar o sistema GenesisAI com todos os componentes ativados."""

import os
import sys
import subprocess
from pathlib import Path
import yaml

# Adicionar o diretório src ao path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def setup_initial_configuration():
    """Configurar a configuração inicial do GenesisAI."""
    
    config_path = ROOT / "config" / "genesis.yaml"
    
    # Configurações padrão para funcionamento completo
    default_config = {
        'project': {
            'name': 'Genesis',
            'environment': 'local',
            'strict_offline_mode': True
        },
        'model': {
            'family': 'byte_level_decoder',
            'initial_target_parameters': 5000000,
            'initialization': 'random',
            'pretrained_weights': False,
            'external_corpus': False,
            'vocabulary_size': 256,
            'context_length': 256,
            'layers': 4,
            'd_model': 320,
            'n_heads': 5,
            'ff_multiplier': 4,
            'dtype': 'float32'
        },
        'training': {
            'enabled': True,  # Ativado para permitir treinamento
            'online_updates': False,
            'require_explicit_feedback': True,
            'replay_buffer_size': 10000,
            'checkpoint_before_update': True,
            'rollback_on_regression': True
        },
        'memory': {
            'episodic_enabled': True,
            'active_episode_limit': 10000,
            'semantic_enabled': True,  # Ativado para memória semântica
            'irreversible_deletion': False
        },
        'moral': {
            'enabled': True,  # Ativado para o avaliador moral
            'independent_model': True,
            'can_delete_memories': False
        },
        'personality': {
            'enabled': True,  # Ativado para personalidade
            'preference_scale_min': 1,
            'preference_scale_max': 4,
            'high_inertia': True,
            'minimum_consistent_signals': 10,
            'minimum_signal_confidence': 0.7,
            'hysteresis_margin': 0.2
        },
        'personality_classifier': {
            'enabled': True,  # Ativado para classificador de personalidade
            'validated': False,
            'can_infer_topics': False,
            'can_infer_style': False
        },
        'entity_extractor': {
            'enabled': True,  # Ativado para extrator de entidades
            'validated': False,
            'can_write_entities': False
        },
        'evolution': {
            'enabled': True,  # Ativado para evolução
            'require_baseline_checkpoint': True,
            'require_comparative_validation': True,
            'can_modify_source': False
        },
        'summarizer': {
            'enabled': True,  # Ativado para resumidor
            'independent_model': True,
            'can_consolidate_memories': True
        },
        'server': {
            'host': '127.0.0.1',
            'port': 8765,
            'allow_external_connections': False
        }
    }
    
    # Salvar a configuração atualizada
    with open(config_path, 'w') as f:
        yaml.dump(default_config, f, default_flow_style=False)
    
    print("Configuração inicial atualizada com sucesso!")
    return True

def create_initial_checkpoint():
    """Criar um checkpoint inicial para o modelo."""
    try:
        from genesis.core.neural_network import GenesisNetwork
        from genesis.core.checkpoints import save_checkpoint
        import torch
        from datetime import datetime
        
        # Criar diretório de checkpoints se não existir
        checkpoint_dir = ROOT / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        
        # Criar modelo e salvar checkpoint inicial
        model = GenesisNetwork()
        
        checkpoint_path = checkpoint_dir / f"baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
        
        save_checkpoint(
            model,
            checkpoint_path,
            seed=1234,
            evaluation={
                "type": "baseline",
                "created": datetime.now().isoformat(),
                "description": "Checkpoint inicial para sistema GenesisAI"
            }
        )
        
        print(f"Checkpoint inicial criado: {checkpoint_path}")
        return True
        
    except Exception as e:
        print(f"Erro ao criar checkpoint inicial: {e}")
        return False

def setup_environment():
    """Configurar ambiente completo."""
    try:
        # Verificar se o ambiente virtual existe
        venv_path = ROOT / ".venv"
        if not venv_path.exists():
            print("Criando ambiente virtual...")
            subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)
        
        # Instalar dependências
        pip_path = venv_path / "Scripts" / "pip.exe" if os.name == "nt" else venv_path / "bin" / "pip"
        subprocess.run([str(pip_path), "install", "--upgrade", "pip"], check=True)
        subprocess.run([str(pip_path), "install", "-e", "."], check=True)
        
        print("Ambiente configurado com sucesso!")
        return True
        
    except Exception as e:
        print(f"Erro ao configurar ambiente: {e}")
        return False

def main():
    """Função principal."""
    print("Configurando sistema GenesisAI...")
    print("=" * 50)
    
    # Configurar ambiente
    if not setup_environment():
        print("Falha na configuração do ambiente")
        return 1
    
    # Atualizar configuração
    if not setup_initial_configuration():
        print("Falha na atualização da configuração")
        return 1
    
    # Criar checkpoint inicial
    if not create_initial_checkpoint():
        print("Falha na criação do checkpoint inicial")
        return 1
    
    print("=" * 50)
    print("Sistema GenesisAI configurado com sucesso!")
    print("\nPara iniciar o sistema:")
    print("1. Ative o ambiente virtual: .venv\\Scripts\\Activate.ps1 (Windows) ou source .venv/bin/activate (Linux/Mac)")
    print("2. Inicie a API: python -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765")
    print("3. Acesse http://127.0.0.1:8765/ para o dashboard")
    
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
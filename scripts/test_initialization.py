#!/usr/bin/env python3
"""Script para testar a inicialização correta do GenesisAI."""

import os
import sys
from pathlib import Path

# Adicionar o diretório src ao path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def test_configuration():
    """Testar se a configuração está correta."""
    try:
        from genesis.core.configuration import load_model_config
        
        print("Testando configuração do modelo...")
        config = load_model_config()
        print(f"Configuração carregada com sucesso!")
        print(f"Context length: {config.context_bytes}")
        print(f"Width: {config.width}")
        print(f"Heads: {config.heads}")
        print(f"Layers: {config.layers}")
        print(f"FF multiplier: {config.ff_multiplier}")
        
        return True
    except Exception as e:
        print(f"Erro ao carregar configuração: {e}")
        return False

def test_neural_network():
    """Testar inicialização do modelo neural."""
    try:
        from genesis.core.neural_network import GenesisNetwork
        
        print("Testando inicialização do modelo neural...")
        model = GenesisNetwork()
        print(f"Modelo criado com sucesso!")
        print(f"Número de parâmetros: {model.parameter_count()}")
        
        return True
    except Exception as e:
        print(f"Erro ao criar modelo: {e}")
        return False

def test_checkpoint():
    """Testar funcionalidade de checkpoint."""
    try:
        from genesis.core.checkpoints import save_checkpoint, load_checkpoint
        from genesis.core.neural_network import GenesisNetwork
        from datetime import datetime
        
        print("Testando funcionalidade de checkpoint...")
        
        # Criar modelo
        model = GenesisNetwork()
        
        # Criar diretório de checkpoints
        checkpoint_dir = ROOT / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        
        # Testar salvamento de checkpoint
        checkpoint_path = checkpoint_dir / f"test_checkpoint_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
        
        save_checkpoint(
            model,
            checkpoint_path,
            seed=1234,
            evaluation={
                "test": "initialization",
                "description": "Teste de inicialização do sistema"
            }
        )
        
        print(f"Checkpoint salvo com sucesso em: {checkpoint_path}")
        
        # Testar carregamento
        model2 = GenesisNetwork()
        load_checkpoint(model2, checkpoint_path)
        print("Checkpoint carregado com sucesso!")
        
        return True
    except Exception as e:
        print(f"Erro no teste de checkpoint: {e}")
        return False

def main():
    """Função principal."""
    print("Testando inicialização do GenesisAI...")
    print("=" * 50)
    
    success = True
    
    if not test_configuration():
        success = False
        print("Falha na configuração")
        
    if not test_neural_network():
        success = False
        print("Falha no modelo neural")
        
    if not test_checkpoint():
        success = False
        print("Falha no checkpoint")
    
    print("=" * 50)
    
    if success:
        print("✓ Todos os testes de inicialização passaram!")
        print("\nO sistema GenesisAI está pronto para ser iniciado.")
        print("Para iniciar o dashboard:")
        print("1. Ative o ambiente virtual: .venv\\Scripts\\Activate.ps1")
        print("2. Inicie a API: python -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765")
    else:
        print("✗ Alguns testes falharam. Verifique o sistema.")
    
    return 0 if success else 1

if __name__ == "__main__":
    raise SystemExit(main())
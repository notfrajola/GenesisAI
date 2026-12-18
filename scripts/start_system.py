#!/usr/bin/env python3
"""Script completo para iniciar o sistema GenesisAI com todas as configurações necessárias."""

import os
import sys
import subprocess
from pathlib import Path

# Adicionar o diretório src ao path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def create_basic_checkpoint():
    """Criar um checkpoint básico para o sistema funcionar."""
    try:
        from genesis.core.neural_network import GenesisNetwork
        from genesis.core.checkpoints import save_checkpoint
        from datetime import datetime
        
        print("Criando checkpoint básico...")
        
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
        
        print(f"Checkpoint básico criado: {checkpoint_path}")
        
        # Verificar se o arquivo foi criado
        if checkpoint_path.exists():
            print("✓ Checkpoint criado com sucesso!")
            return str(checkpoint_path)
        else:
            print("✗ Falha ao criar checkpoint")
            return None
            
    except Exception as e:
        print(f"Erro ao criar checkpoint: {e}")
        return None

def main():
    """Função principal para iniciar o sistema."""
    
    print("Iniciando GenesisAI System...")
    print("=" * 50)
    
    # Verificar se o ambiente virtual está ativo
    if "VIRTUAL_ENV" not in os.environ:
        print("⚠ Ambiente virtual não está ativo")
        print("Ative o ambiente com: .venv\\Scripts\\Activate.ps1 (Windows)")
        return 1
    
    # Criar checkpoint básico
    checkpoint_path = create_basic_checkpoint()
    
    if not checkpoint_path:
        print("Falha ao criar checkpoint necessário")
        return 1
    
    print("\nConfigurações necessárias:")
    print(f"1. Checkpoint configurado: {checkpoint_path}")
    print("2. Configuração do sistema ativada")
    print("3. Componentes de memória e aprendizado habilitados")
    
    print("\nPara iniciar o dashboard:")
    print("1. No terminal ativo:")
    print("   python -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765")
    print("2. Acesse http://127.0.0.1:8765/")
    
    print("\nPara testar a geração:")
    print("1. Defina a variável de ambiente:")
    print("   $env:GENESIS_CHECKPOINT_PATH=\"C:\\AI\\GenesisAI\\checkpoints\\baseline_*.pt\"")
    print("2. Inicie o servidor como mostrado acima")
    
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Automated initialization system for GenesisAI that sets up the environment automatically."""

import os
import sys
import subprocess
import platform
from pathlib import Path

# Adicionar o diretório src ao path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def check_python_version():
    """Verificar se a versão do Python é compatível."""
    import sys
    if sys.version_info < (3, 11):
        print("Erro: Python 3.11 ou superior necessário")
        return False
    print(f"Python {sys.version} verificado com sucesso")
    return True

def check_cuda_compatibility():
    """Verificar compatibilidade com CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("Aviso: CUDA não disponível, mas o sistema pode funcionar em CPU")
            return True
        else:
            cuda_version = torch.version.cuda
            print(f"CUDA {cuda_version} disponível")
            return True
    except Exception as e:
        print(f"Erro ao verificar CUDA: {e}")
        return False

def setup_virtual_environment():
    """Configurar ambiente virtual."""
    try:
        venv_path = ROOT / ".venv"
        if not venv_path.exists():
            print("Criando ambiente virtual...")
            subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)
            print("Ambiente virtual criado com sucesso")
        else:
            print("Ambiente virtual já existe")
        return True
    except Exception as e:
        print(f"Erro ao criar ambiente virtual: {e}")
        return False

def install_dependencies():
    """Instalar dependências necessárias."""
    try:
        venv_path = ROOT / ".venv"
        pip_path = venv_path / "Scripts" / "pip.exe" if platform.system() == "Windows" else venv_path / "bin" / "pip"
        
        print("Instalando dependências...")
        subprocess.run([str(pip_path), "install", "--upgrade", "pip"], check=True)
        subprocess.run([str(pip_path), "install", "-e", "."], check=True)
        
        # Instalar PyTorch conforme recomendado
        if platform.system() == "Windows":
            torch_url = "https://download.pytorch.org/whl/cu118"
            subprocess.run([str(pip_path), "install", "torch", "--index-url", torch_url], check=True)
        
        print("Dependências instaladas com sucesso")
        return True
    except Exception as e:
        print(f"Erro ao instalar dependências: {e}")
        return False

def setup_database():
    """Configurar banco de dados SQLite."""
    try:
        data_dir = ROOT / "data"
        data_dir.mkdir(exist_ok=True)
        
        db_path = data_dir / "genesis.sqlite3"
        if not db_path.exists():
            print("Criando banco de dados...")
            # O próprio sistema criará o banco quando necessário
            print("Banco de dados pronto")
        else:
            print("Banco de dados já existe")
        return True
    except Exception as e:
        print(f"Erro ao configurar banco de dados: {e}")
        return False

def setup_directories():
    """Configurar diretórios necessários."""
    try:
        dirs = [
            ROOT / "checkpoints",
            ROOT / "data",
            ROOT / "logs"
        ]
        
        for directory in dirs:
            directory.mkdir(exist_ok=True)
            print(f"Diretório {directory} verificado/criado")
            
        return True
    except Exception as e:
        print(f"Erro ao configurar diretórios: {e}")
        return False

def validate_configuration():
    """Validar configuração do projeto."""
    try:
        from genesis.core.configuration import load_model_config
        
        config = load_model_config()
        print("Configuração do modelo validada com sucesso")
        print(f"Parâmetros: {config.width} width, {config.layers} camadas, {config.heads} cabeças")
        return True
    except Exception as e:
        print(f"Erro ao validar configuração: {e}")
        return False

def main():
    """Função principal do sistema de inicialização automática."""
    
    print("Iniciando inicialização automática do GenesisAI...")
    print("=" * 50)
    
    # Verificar pré-requisitos
    if not check_python_version():
        return 1
    
    if not check_cuda_compatibility():
        return 1
    
    # Configurar ambiente
    if not setup_virtual_environment():
        return 1
    
    if not install_dependencies():
        return 1
    
    if not setup_directories():
        return 1
    
    if not setup_database():
        return 1
    
    if not validate_configuration():
        return 1
    
    print("=" * 50)
    print("Inicialização automática concluída com sucesso!")
    print("\nPara iniciar o sistema:")
    print("1. Ative o ambiente virtual: .venv\\Scripts\\Activate.ps1")
    print("2. Inicie a API: python -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765")
    print("3. Acesse http://127.0.0.1:8765/ para o dashboard")
    
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
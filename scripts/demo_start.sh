#!/bin/bash
# Script de demonstração para iniciar o GenesisAI corretamente

echo "Demonstrando inicialização do GenesisAI"
echo "======================================="

# Ativar ambiente virtual (Windows)
echo "Ativando ambiente virtual..."
source .venv/Scripts/activate

# Verificar se o ambiente está ativo
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Erro: Ambiente virtual não ativado"
    exit 1
fi

echo "Ambiente virtual ativado com sucesso!"

# Iniciar o servidor
echo "Iniciando servidor GenesisAI..."
python -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765

echo "Servidor iniciado em http://127.0.0.1:8765/"
echo "Acesse o dashboard para verificar o funcionamento"
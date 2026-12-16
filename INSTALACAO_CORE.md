# GenesisAI Core 0.1.1 | Patch para o repositório existente

Este ZIP substitui a entrega avulsa do núcleo, não o repositório. A estrutura segue os caminhos informados em `git ls-files`. Nenhum arquivo versionado listado é substituído. Não modifica `pyproject.toml`, `config/genesis.yaml`, a API, `.gitignore`, os arquivos `_init_.py` nem o teste de saúde. O diagnóstico carrega `src` diretamente e não depende da configuração de empacotamento do projeto. Os defaults do modelo estão no código; não há integração com YAML nesta etapa.

## 1. Extrair no Windows

Extraia o ZIP em uma pasta temporária. Na pasta extraída, selecione os **itens internos** `src`, `scripts`, `tests`, `requirements-cuda.txt` e `INSTALACAO_CORE.md` e copie para `C:\AI\GenesisAI`. Não coloque a pasta externa inteira dentro do repositório. Se o Explorador perguntar, mescle as pastas. Se pedir permissão para **substituir um arquivo**, cancele e confira se você já tem uma versão local com esse mesmo nome.

Caminhos adicionados, relativos à raiz:

- `src/genesis/core/neural_network.py`
- `scripts/smoke_test_core.py`
- `tests/test_neural_network.py`
- `requirements-cuda.txt`
- `INSTALACAO_CORE.md`

## 2. Preparar o ambiente, se ainda não estiver pronto

No PowerShell, a partir de `C:\AI\GenesisAI`, com Python 3.11 de 64 bits instalado, execute uma linha por vez. Use um driver NVIDIA compatível com o binário CUDA 12.8. A instalação das dependências requer internet; o diagnóstico não faz downloads.

```powershell
cd C:\AI\GenesisAI
py -3.11 --version
nvidia-smi
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
```

Se o ambiente `.venv` já tiver o PyTorch 2.7.1 para CUDA 12.8, pule a instalação. Não adicione `.venv` ao Git. Confira com `git status --short` antes de qualquer commit.

## 3. Rodar o diagnóstico CUDA

```powershell
.\.venv\Scripts\python.exe .\scripts\smoke_test_core.py
```

Esperado: nome da RTX 4080, `cuda:0`, `Parametros: 5,178,240`, `Saida: (1, 22, 256)` e `PASS CUDA`. Se aparecer outra GPU, confira o nome; `cuda:0` é a primeira GPU CUDA visível. Se o teste falhar, envie a saída do teste e do `nvidia-smi`. Não há fallback automático para CPU. Para um diagnóstico apenas de CPU, acrescente `--device cpu`.

## 4. Rodar os testes unitários do núcleo (opcional)

Em uma sessão nova do PowerShell na raiz, para não alterar o ambiente permanente:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_neural_network.py -v
```

O filtro roda somente os testes adicionados por este patch. O conteúdo do `pyproject.toml`, do YAML e dos testes da API não foi fornecido. O nome convencional de inicializador de pacote é `__init__.py`; a árvore informada traz `_init_.py`. O diagnóstico usa pacotes de namespace para funcionar sem renomear esses arquivos agora. Uma mudança de empacotamento deve ser tratada separadamente após verificar o conteúdo e a configuração existentes.

Este diagnóstico não treina nem grava pesos e não valida aprendizado. A configuração padrão tem 4 blocos, largura 320, 5 cabeças e janela de 256 bytes UTF-8.

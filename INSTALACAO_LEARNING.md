# GenesisAI Learning 0.2.0 | Patch incremental

Pré-requisito: GenesisAI Core 0.1.1 instalado, com `src/genesis/core/neural_network.py` e o teste CUDA passando. Este patch só adiciona arquivos. Não altera a API, o núcleo, o YAML, `pyproject.toml` nem as dependências.

Extraia o ZIP em uma pasta temporária. Copie `src`, `scripts` e `INSTALACAO_LEARNING.md` para `C:\AI\GenesisAI`. Mescle as pastas; se o Windows pedir para substituir um arquivo, cancele. Não copie a pasta temporária inteira para dentro do repositório.

## 1. Treinar

Abra o PowerShell e rode estas linhas uma por vez. Use um texto curto, sem dados pessoais ou confidenciais; o terminal pode guardar o comando no histórico. Não precisa de internet.

```powershell
cd C:\AI\GenesisAI
$texto = 'O codigo da caixa azul e ZETA-17.'
.\.venv\Scripts\python.exe .\scripts\smoke_test_learning.py train --text $texto
```

O teste inicia um modelo novo, mede a perda de previsão do próximo byte, faz 40 atualizações com AdamW e mede a perda novamente. Só salva o checkpoint se a queda for de pelo menos 20%. Esse limiar é um critério do teste, não uma métrica de qualidade do modelo. Esperado: `PASS LEARNING`. Se falhar, pare e copie a saída completa.

## 2. Verificar em um novo processo

O comando de treino já termina antes da verificação. Na mesma janela, use:

```powershell
.\.venv\Scripts\python.exe .\scripts\smoke_test_learning.py verify --text $texto
```

Esperado: `PASS RELOAD`. O teste mede o erro de um modelo recém-inicializado com a mesma semente, carrega os pesos salvos e confirma que a perda coincide com a medição final do treino, dentro da tolerância numérica. Não há treino, consulta a histórico ou recuperação de texto na verificação. Use o mesmo ambiente, GPU e texto. O texto entra para calcular o erro; não é um teste de geração livre.

## Arquivos e repetição

- `src/genesis/learning/learning_engine.py`: preparação UTF-8, perda, retropropagação e atualização dos pesos.
- `scripts/smoke_test_learning.py`: interface de treino e verificação.
- Por padrão, o checkpoint de diagnóstico fica em `.venv\genesisai-learning-demo\checkpoint.pt`. Não é sobrescrito. Não versione `.venv` nem checkpoints; ao apagar ou recriar `.venv`, este checkpoint de teste é perdido. O arquivo inclui pesos e métricas, mas não grava o texto literal nem o estado do otimizador. Pesos treinados ainda podem refletir o texto usado.
- Para repetir sem substituir o primeiro, passe `--checkpoint .\.venv\genesisai-learning-demo\segundo.pt` nos dois comandos. O modo `--device cpu` é opcional para diagnóstico e deve ser usado nos dois comandos se for escolhido. CUDA é o padrão, sem fallback.
- Só carregue checkpoints produzidos por este próprio teste. Use texto de 2 a 257 bytes UTF-8. Se estiver longo, reduza o texto, não a janela do modelo.

Este marco demonstra ajuste dos pesos a um exemplo visto e persistência no disco. Não demonstra generalização, treinamento contínuo, retomada do otimizador nem capacidade de conversar. O próximo experimento deverá usar exemplos inéditos separados do treino.

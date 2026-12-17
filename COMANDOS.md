# Comandos para a máquina RTX 4080

Este procedimento testa o experimento de associação por cor **na máquina dedicada ao GenesisAI**. Os resultados só devem ser registrados como validados no hardware de referência depois de executar os comandos nessa máquina.

## Antes de começar

1. Publique no GitHub os commits que contêm `scripts/probe_color_associations.py` e as alterações relacionadas.
2. Na máquina com a RTX 4080, abra o PowerShell e vá para a cópia do repositório.
3. Confira `git status --short`. Se houver alterações locais que você queira preservar, não continue com `git pull` até resolvê-las.
4. O ambiente `.venv` precisa ter Python 3.11, PyTorch 2.7.1 com CUDA 12.8 e as dependências de desenvolvimento do projeto. Se ainda não existir, crie-o com `py -3.11 -m venv .venv`.

## Atualizar e preparar o ambiente

```powershell
cd C:\AI\GenesisAI
git pull origin main

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

O manifesto CUDA instala PyTorch. A instalação editável do projeto adiciona FastAPI, pytest e o pacote `genesis`, resolvendo os imports usados pelos testes. Esses comandos de instalação precisam de internet.

## Confirmar o hardware

```powershell
$gpu = .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA indisponivel')"
$gpu
if ($gpu -notmatch 'RTX 4080') { throw "Esperada RTX 4080; detectado: $gpu" }
```

Se o comando não reconhecer uma RTX 4080, pare e resolva o ambiente CUDA antes de treinar. O script não deve ser executado em CPU nem em outra GPU para esta validação.

## Validar núcleo, CUDA e checkpoint

Após atualizar para o commit que inclui `scripts/validate_rtx4080.py`, rode:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe .\scripts\validate_rtx4080.py
```

O comando exige uma RTX 4080, não troca silenciosamente para CPU, confirma a contagem real de parâmetros dentro de 5% do alvo configurado e testa inferência determinística e round-trip de checkpoint sem treinar. O checkpoint temporário é removido ao terminar.

## Avaliar geração controlada e habilitar no chat

Este teste treina somente dois alvos sintéticos de um byte (`A -> Z` e `B -> Y`). Os prefixos avaliados são os próprios exemplos de treino: o teste verifica memorização/continuação exata, não generalização, fluência ou capacidade de conversa. Só salva o checkpoint se a perda cair pelo menos 20% e as duas continuações estiverem corretas. Se o arquivo padrão já existir, passe outro caminho com `--checkpoint`.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe .\scripts\evaluate_generation.py
```

Após `PASS CONTROLLED GENERATION`, habilite a inferência experimental apontando para o checkpoint recém-criado:

```powershell
$env:GENESIS_CHECKPOINT_PATH = (Resolve-Path .\.venv\genesisai-chat-probe\checkpoint.pt).Path
.\.venv\Scripts\python.exe -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765
```

A API compartilha os mesmos pesos entre os chats, mantém seus históricos separados e limita cada resposta a 32 bytes. Não ocorre treinamento durante o chat. Sem `GENESIS_CHECKPOINT_PATH`, a geração permanece desabilitada. Para voltar ao modo sem geração, remova a variável com `Remove-Item Env:GENESIS_CHECKPOINT_PATH` antes de iniciar o servidor.

Correções com contexto aparecem como pendentes de revisão. Em `http://127.0.0.1:8765/docs`, liste `GET /api/training-events?status=pending_review` e aprove ou rejeite cada uma por `POST /api/training-events/{id}/review`. Somente aprovação as inclui no buffer limitado, inspecionável por `GET /api/replay-buffer`; nenhuma dessas ações inicia treinamento.

## Treinar um candidato offline com avaliação held-out

Este comando é separado da API e deve ser invocado manualmente. Ele abre o
banco SQLite em modo somente leitura e treina apenas exemplos aprovados no
replay buffer. Antes de executar:

1. Prepare um arquivo UTF-8 `JSONL`, com um objeto por linha e somente os campos
   `prompt` e `target`. Cada alvo deve ser conhecido independentemente.
2. Use prompts que não apareçam no replay buffer e que não tenham sido usados
   no treino anterior do baseline. Não use os mesmos exemplos para treino e
   validação.
3. Escolha um baseline avaliado e um caminho novo para o candidato. O script
   recusa sobrescrever qualquer arquivo candidato existente e nunca altera o
   baseline.

Exemplo de conteúdo para `validation-heldout.jsonl` (substitua por exemplos
independentes adequados ao seu experimento):

```json
{"prompt":"User: Qual o código do item novo C?\nGenesis: ","target":"LIMA-42"}
{"prompt":"User: Informe o código do item novo D.\nGenesis: ","target":"ORION-8"}
```

Após preparar o arquivo, rode na máquina RTX 4080:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$baseline = Read-Host "Caminho do checkpoint baseline avaliado"
$baseline = (Resolve-Path $baseline).Path
$validation = ".\.venv\validation-heldout.jsonl"
$candidate = ".\.venv\candidates\genesis-candidate-$(Get-Date -Format 'yyyyMMdd-HHmmss').pt"

.\.venv\Scripts\python.exe .\scripts\train_offline_candidate.py `
  --baseline $baseline `
  --validation $validation `
  --candidate $candidate `
  --database .\data\genesis.sqlite3 `
  --steps 40 `
  --batch-size 16 `
  --seed 1234
```

O script exige CUDA na RTX 4080, não usa fallback para CPU, mede a loss média
dos bytes-alvo e rejeita o candidato se a loss de qualquer exemplo held-out
subir mais que `0.000001`. Em caso de regressão, encerra com `REJECTED` e não salva o
candidato. Em caso de aprovação, o arquivo novo fica isolado em `.venv`; não é
promovido automaticamente para a API. Continue apontando
`GENESIS_CHECKPOINT_PATH` ao baseline até revisar o resultado. Para rollback,
mantenha ou restaure o caminho anterior do baseline; ele não é modificado pelo
experimento.

## Rodar testes e experimento

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m pytest -v

$checkpoint = ".\.venv\genesisai-color-demo\checkpoint-4080-$(Get-Date -Format 'yyyyMMdd-HHmmss').pt"
.\.venv\Scripts\python.exe .\scripts\probe_color_associations.py train --steps 80 --device cuda --checkpoint $checkpoint
.\.venv\Scripts\python.exe .\scripts\probe_color_associations.py verify --device cuda --checkpoint $checkpoint
```

O nome do checkpoint inclui data e hora para evitar sobrescrever experimentos anteriores. Ele fica dentro de `.venv`, que não deve ser versionada.

## Resultado esperado

- O pré-teste identifica a RTX 4080 e os testes terminam com `passed`.
- O treino informa `PASS TRAIN`.
- A verificação registra 100% de acerto nos exemplos vistos e nos pares inéditos, e termina com `PASS ASSOCIATION`.
- A verificação recarrega os pesos em outro processo, sem novo treino.

Guarde a saída completa dos comandos e compartilhe-a para registrar o resultado. Se qualquer etapa falhar, não trate o experimento como validado; envie a mensagem de erro e a saída do comando de hardware.

## Testar a API local de conversas

## Validar memória episódica

Depois de atualizar `main`, execute os testes focados na máquina RTX 4080 (não
iniciam treinamento nem alteram o banco real):

```powershell
cd C:\AI\GenesisAI
git pull origin main
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m pytest -v tests\test_episodic_memory.py tests\test_memory_retention.py tests\test_configuration.py tests\test_dashboard.py
```

Para experimentar a API, reinicie o servidor local com a versão atualizada e,
em outra janela do PowerShell, consulte os episódios persistidos:

```powershell
Invoke-RestMethod "http://127.0.0.1:8765/api/episodic-memories?limit=20&offset=0&include_archived=true"
```

Na primeira inicialização com `memory.episodic_enabled: true`, mensagens e
correções já existentes são indexadas automaticamente. A captura não treina nem
altera pesos. O campo de configuração pode desativar a indexação de novas
mensagens; episódios já indexados continuam consultáveis.

O limite de memória ativa é `memory.active_episode_limit` (10.000 por padrão).
Ao excedê-lo, os episódios mais antigos são arquivados sem apagar os textos.
Restaure um item por `POST /api/episodic-memories/{id}/restore`; consulte as
ações auditadas em `GET /api/memory-retention-events`. O limite vale para o
índice de episódios ativos, não para o histórico bruto nem para o uso total de
disco.

## Avaliador Moral independente

Os testes locais verificam captura de rótulos, auditoria, bloqueio de pontuação
sem modelo treinado, separação dos pesos e validação do candidato:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m pytest -v tests\test_moral.py tests\test_moral_api.py tests\test_configuration.py tests\test_dashboard.py
```

As avaliações humanas são feitas para IDs retornados por
`GET /api/episodic-memories`. Exemplo:

```powershell
$memoryId = Read-Host "ID da memoria episodica"
$body = @{ retention_priority = 70; sensitive = $true } | ConvertTo-Json
Invoke-RestMethod -Method Put `
  -Uri "http://127.0.0.1:8765/api/episodic-memories/$memoryId/moral-assessment" `
  -ContentType "application/json" -Body $body
```

Para treinar na máquina de desenvolvimento, primeiro exporte os rótulos do
banco SQLite local para um JSONL sem texto, IDs de memória ou sinalizações de
sensibilidade:

```powershell
$dataset = ".\.venv\moral-feedback-$(Get-Date -Format 'yyyyMMdd-HHmmss').jsonl"
.\.venv\Scripts\python.exe .\scripts\export_moral_feedback.py `
  --database .\data\genesis.sqlite3 --output $dataset
```

O exportador exige ao menos 20 avaliações em 10 conteúdos distintos. Transfira
o JSONL para a máquina RTX 4080 por um meio privado escolhido por você; não o
adicione ao Git. Na máquina RTX 4080, após atualizar `main`, treine um candidato
offline:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$dataset = Read-Host "Caminho local do JSONL transferido"
$candidate = ".\.venv\candidates\moral-$(Get-Date -Format 'yyyyMMdd-HHmmss').pt"
.\.venv\Scripts\python.exe .\scripts\train_moral_candidate.py `
  --dataset $dataset --candidate $candidate --steps 200 --seed 1234
```

O comando exige CUDA e uma RTX 4080, separa conteúdos idênticos entre treino e
validação e salva somente se o MAE held-out superar o baseline de média
constante. Se rejeitado, nenhum checkpoint é criado e a API continua sem
pontuações. Se aprovado, copie o checkpoint para a máquina que executará a API,
defina `moral.enabled: true` em `config/genesis.yaml` e, antes de iniciar o
servidor, aponte `GENESIS_MORAL_CHECKPOINT_PATH` para o caminho local do
checkpoint. A variável pode ser removida para voltar ao modo sem pontuações.
Mesmo carregado, Moral só recomenda prioridade e sinalização de revisão; não
arquiva nem apaga memórias e não altera os pesos do Genesis.

## Registry de preferências de estilo

Execute os testes da registry e da configuração local:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m pytest -v tests\test_personality_preferences.py tests\test_preferences_api.py tests\test_configuration.py tests\test_dashboard.py
```

Com a API em execução, registre uma chave de estilo. O prior aleatório usa uma
seed persistida no SQLite e permanece latente:

```powershell
$body = @{ key = "respostas concisas" } | ConvertTo-Json
$preference = Invoke-RestMethod -Method Put `
  -Uri "http://127.0.0.1:8765/api/preferences/style" `
  -ContentType "application/json" -Body $body
$preference
```

Para registrar uma avaliação humana (1 = forte aversão; 4 = forte preferência)
e consultar o histórico auditável:

```powershell
$rating = @{ value = 4 } | ConvertTo-Json
Invoke-RestMethod -Method Put `
  -Uri "http://127.0.0.1:8765/api/preferences/$($preference.id)/rating" `
  -ContentType "application/json" -Body $rating
Invoke-RestMethod "http://127.0.0.1:8765/api/preference-events"
```

Os registros não alteram respostas. A configuração reserva 10 sinais
consecutivos com confiança mínima de 0,70 e margem de histerese de 0,20.
Inferência automática, tópicos e aplicação desses limites continuam
desativados até haver um classificador local validado.

### Preparar o extrator neural local de entidades

Crie um dataset JSONL local com um objeto por linha:

```json
{"group_key":"<64 caracteres hexadecimais>","text":"texto local","labels":["location","organization"]}
```

Use pelo menos 20 exemplos em 10 grupos distintos. Treine na RTX 4080:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe .\scripts\train_entity_extractor.py `
  --dataset .\.venv\entity-dataset.jsonl `
  --candidate .\.venv\entity-extractor-candidate.pt
```

O candidato só recebe checkpoint se superar o baseline de não detecção na
validação agrupada. Mesmo aprovado, o extrator não escreve entidades: mantenha
`entity_extractor.enabled`, `validated` e `can_write_entities` desativados até
existir uma decisão explícita de revisão humana e armazenamento reversível.

### Criar proposta estrutural da Fase 6

As propostas de expansão ou poda ficam somente em modo `proposals_only`:

```powershell
$body = @{
  operation = "prune"
  target = "width"
  hypothesis = "Reduzir largura pode preservar a tarefa."
  justification = "Teste isolado com baseline e rollback."
  baseline_checkpoint_present = $true
  comparative_validation_present = $true
} | ConvertTo-Json
$proposal = Invoke-RestMethod -Method Put `
  -Uri "http://127.0.0.1:8765/api/evolution/proposals" `
  -ContentType "application/json" -Body $body
$proposal
```

A API cria uma variante somente como registro. Não altera pesos, arquitetura
ativa ou código-fonte; aceitação ou rollback exige checkpoint baseline e
validação comparativa, mas a aplicação estrutural real ainda não está habilitada.

### Snapshot e rollback estrutural

Antes de uma evolução autorizada, crie uma cópia local por código ou script;
não use sobrescrita automática. O snapshot mantém o checkpoint fonte e o ID da
proposta. Restaurar exige um caminho novo, para impedir perda acidental do
checkpoint ativo.

### Preparar o classificador neural local

Crie um dataset JSONL local com um objeto por linha:

```json
{"group_key":"<64 caracteres hexadecimais>","text":"texto local","style_value":4,"topics":["programacao","explicacao"]}
```

Cada grupo deve compartilhar o mesmo `group_key` dentro do conjunto. Use pelo
menos 20 exemplos em 10 grupos distintos. Treine na RTX 4080:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe .\scripts\train_personality_classifier.py `
  --dataset .\.venv\personality-dataset.jsonl `
  --candidate .\.venv\personality-classifier-candidate.pt
```

O candidato só recebe checkpoint se superar simultaneamente o baseline de estilo
e o baseline de tópicos na validação agrupada. O arquivo não ativa inferência:
`personality_classifier.enabled` e `validated` devem permanecer falsos até haver
aprovação manual do checkpoint e dos critérios de segurança.

### Preparar o resumidor neural local

Crie um dataset JSONL local com um objeto por linha:

```json
{"group_key":"<64 caracteres hexadecimais>","source":"texto original","summary":"resumo humano"}
```

Cada grupo deve compartilhar o mesmo `group_key` apenas no conjunto de validação,
não use IDs de memória ou texto como chave. Prepare pelo menos 20 exemplos em
10 grupos distintos. Treine o candidato na RTX 4080:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe .\scripts\export_summarizer_dataset.py `
  --database .\data\genesis.sqlite3 `
  --output .\.venv\summarizer-dataset.jsonl
.\.venv\Scripts\python.exe .\scripts\train_summarizer_candidate.py `
  --dataset .\.venv\summarizer-dataset.jsonl `
  --candidate .\.venv\summarizer-candidate.pt
```

O comando só salva um checkpoint se a similaridade agrupada superar o baseline
extrativo. Mesmo com checkpoint, `summarizer.enabled` e
`can_consolidate_memories` devem permanecer desativados até aprovação manual
dos critérios de validação e da consolidação reversível.

Após atualizar `main` e instalar as dependências acima:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765
```

Mantenha o servidor rodando em uma janela do PowerShell. Em outra, abra `http://127.0.0.1:8765/` para o dashboard ou `/docs` para consultar o contrato da API. As mensagens são salvas em `data\genesis.sqlite3`. Nesta etapa, enviar uma mensagem persiste o texto e informa que a geração está desativada; nenhuma resposta ou treino é simulado. Veja o contrato em [docs/LOCAL_API.md](docs/LOCAL_API.md).

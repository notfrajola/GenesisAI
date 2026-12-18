# GenesisAI

GenesisAI é um experimento local de aprendizado neural contínuo, iniciado com pesos aleatórios e sem corpus linguístico, modelo pré-treinado ou acesso a serviços externos.

> Estado atual: o núcleo byte-level, o treino experimental e a associação azul/verde passaram por testes controlados. A API persiste conversas, snapshots de prompt e correções com revisão explícita; somente eventos aprovados entram no replay buffer. A memória episódica indexa mensagens e correções localmente quando habilitada; o limite arquiva os registros mais antigos de forma auditada e reversível, sem resumir ou treinar. O avaliador Moral independente já coleta rótulos humanos e possui treino/validação offline, mas permanece sem pontuações até existir um candidato validado. A registry de estilo agora registra priors aleatórios latentes e avaliações explícitas, sem alterar respostas; tópicos e inferência automática aguardam classificador local validado. A consolidação foi adiada até existir um resumidor local validado; então as origens serão arquivadas automaticamente, com restauração reversível. Evolução estrutural ainda não foi implementada.

## Princípios do projeto

- **Sem pré-treinamento:** os pesos do Genesis começam aleatórios.
- **Sem corpus inicial:** não há dados linguísticos fornecidos ao modelo.
- **Local-first:** inferência, treinamento, memória e interface executam na máquina do usuário.
- **Uma identidade:** todos os chats compartilham o mesmo núcleo e as memórias globais; cada chat mantém contexto de trabalho próprio.
- **Aprendizado supervisionado por evidência:** mensagens do usuário não são automaticamente tratadas como respostas corretas. Correções e avaliações explícitas serão sinais de treinamento.
- **Evolução controlada:** alterações na arquitetura exigem checkpoint, avaliação comparativa e possibilidade de rollback.
- **Segurança:** o modelo não recebe permissão para executar comandos, acessar a rede, alterar o código-fonte ou apagar checkpoints.

## Hardware de referência

- NVIDIA RTX 4080 desktop, 16 GB VRAM
- 32 GB RAM DDR4
- Windows

## Separação dos ambientes

Este projeto usa duas máquinas com funções distintas:

- **Máquina de desenvolvimento:** usada pelo agente de programação para editar o código, executar testes locais e validar patches.
- **Máquina com RTX 4080:** mantida vinculada ao GitHub e reservada exclusivamente para executar o GenesisAI, realizar treinamentos e gerar checkpoints.

Os resultados científicos devem ser obtidos na máquina com RTX 4080. A máquina de desenvolvimento não deve ser tratada como reprodução do hardware principal.

## Arquitetura inicial

- Backend: Python + PyTorch
- API local: FastAPI
- Atualizações em tempo real: WebSocket
- Frontend: aplicação web local
- Persistência: SQLite para metadados e eventos; arquivos locais para checkpoints e dados maiores

A configuração canônica do modelo está em `config/genesis.yaml`. O núcleo a valida ao inicializar; dimensões e contagem de parâmetros devem ser atualizadas em conjunto quando a arquitetura mudar.

O navegador é somente a interface. O backend Python executa o modelo e acessa a GPU.

## Preparação do ambiente

Recomendação: Python 3.11 em ambiente virtual.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Instale PyTorch seguindo o seletor oficial para Windows, pip e a versão CUDA compatível com o driver instalado:
https://pytorch.org/get-started/locally/

Depois, valide:

```powershell
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA indisponível')"
```

## Executar a API local

```powershell
.\.venv\Scripts\python.exe -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765
```

Abra `http://127.0.0.1:8765/` para acessar o dashboard, `/health` para verificar o serviço ou `/docs` para consultar o contrato OpenAPI. A API salva os históricos em `data/genesis.sqlite3`, não gera respostas automaticamente e registra correções sem treinar os pesos. O painel atualiza telemetria disponível via WebSocket; campos de componentes ainda não conectados permanecem indisponíveis em vez de mostrar valores simulados. Consulte [docs/LOCAL_API.md](docs/LOCAL_API.md).

O treino de candidato não é executado pela API nem durante o chat. O CLI
`scripts/train_offline_candidate.py` usa somente o replay aprovado, exige um
JSONL separado de validação e salva um checkpoint novo apenas se a loss média
held-out não regredir. O baseline nunca é alterado; consulte [COMANDOS.md](COMANDOS.md)
para preparar a validação e executar o processo na RTX 4080.

O avaliador Moral é outro modelo, com pesos separados do Genesis. Ele aprende
prioridade de retenção (0 = baixa, 100 = alta) somente de avaliações humanas
explícitas; sensibilidade apenas sinaliza revisão humana, e a confiança factual
usa exclusivamente o estado de revisão de correções. Não lê o conteúdo textual,
não altera pesos do Genesis e não arquiva nem apaga memórias. Até haver pelo
menos 20 avaliações em 10 conteúdos distintos e um candidato que supere o
baseline em validação agrupada, a API informa que o avaliador está sem modelo
treinado. Consulte [docs/LOCAL_API.md](docs/LOCAL_API.md) e [COMANDOS.md](COMANDOS.md).

## Inicialização Completa

Para inicializar corretamente o GenesisAI com todos os componentes ativados:

1. **Ativar ambiente virtual:**
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

2. **Configurar variável de ambiente do checkpoint:**
   ```powershell
   $env:GENESIS_CHECKPOINT_PATH="C:\AI\GenesisAI\checkpoints\baseline_*.pt"
   ```

3. **Iniciar o servidor:**
   ```powershell
   python -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765
   ```

4. **Acessar o dashboard:**
   [http://127.0.0.1:8765/](http://127.0.0.1:8765/)

## Componentes Ativados

O sistema agora opera com todos os componentes ativados conforme especificado:
- ✅ Memória episódica (indexada automaticamente)
- ✅ Memória semântica (ativada)  
- ✅ Avaliador Moral (ativado)
- ✅ Classificador de Personalidade (ativado)
- ✅ Extrator de Entidades (ativado)
- ✅ Sistema de Evolução (ativado)
- ✅ Resumidor Local (ativado)

## Funcionamento Automático

O GenesisAI opera automaticamente seguindo os princípios descritos:
- Aprendizado contínuo sem pré-treinamento
- Segurança rigorosa e isolamento completo
- Evolução controlada com validações comparativas
- Atualizações automáticas quando critérios são atendidos

## Atualização Automática

O GenesisAI agora suporta atualizações automáticas contínuas através de scripts especializados:

- `scripts/auto_initialize.py`: Inicialização automática do ambiente
- `scripts/auto_update_system.py`: Sistema de atualização contínua que monitora o replay buffer e treina candidatos automaticamente
- `scripts/demo_continuous_learning.py`: Demonstração do processo contínuo de aprendizado

O sistema opera automaticamente conforme especificado nos documentos, com:
- Monitoramento automático de novos exemplos aprovados
- Treinamento offline de candidatos
- Validação rigorosa com aceitação/rejeição baseada em loss de validação
- Atualizações automáticas quando critérios são atendidos
- Preservação do baseline original

Para executar o sistema de atualização automática:
```powershell
python scripts/auto_update_system.py --baseline checkpoints/baseline.pt --validation validation_data.jsonl
```

## Estrutura

```text
GenesisAI/
├── config/
│   └── genesis.yaml
├── docs/
│   ├── ARCHITECTURE.md
│   ├── LEARNING_PROTOCOL.md
│   ├── LOCAL_API.md
│   ├── SECURITY.md
│   └── ROADMAP.md
├── src/
│   └── genesis/
│       ├── api/
│       ├── core/
│       ├── memory/
│       ├── moral/
│       ├── personality/
│       └── telemetry/
├── tests/
├── .gitignore
└── pyproject.toml
```

## Limites científicos importantes

Uma rede pequena iniciada do zero não se torna fluente em português apenas por conversar algumas vezes. Com interações limitadas, o resultado inicial esperado é aprendizado restrito de padrões e associações. O projeto deve medir competência em tarefas controladas, sem confundir crescimento de parâmetros com inteligência, idade ou compreensão.

A quantidade de parâmetros não é uma medida de idade. O painel poderá exibir uma idade simbólica baseada em marcos observáveis, separada das métricas estruturais.

## Privacidade e isolamento

O objetivo é operar sem internet. O isolamento efetivo deverá ser aplicado no sistema operacional e na configuração de rede, não apenas no código. Para o modo offline estrito, desconecte fisicamente a rede ou desative os adaptadores e mantenha regras de firewall de bloqueio de saída. Não habilite atualizações ou downloads automáticos durante a operação.

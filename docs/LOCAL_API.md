# API local de conversas

A API fornece persistência local para o dashboard. Ela não chama serviços externos nem treina automaticamente. Por padrão, a geração fica desativada; pode ser habilitada explicitamente com um checkpoint local.

## Executar

Na raiz do repositório, com as dependências instaladas:

```powershell
.\.venv\Scripts\python.exe -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765
```

O armazenamento padrão fica em `data/genesis.sqlite3`, ignorado pelo Git. Para usar outro arquivo, defina `GENESIS_DATABASE_PATH` antes de iniciar o servidor.

Para habilitar geração experimental, defina `GENESIS_CHECKPOINT_PATH` para um checkpoint produzido pelo teste controlado antes de iniciar. A API exige metadados de aprovação para os dois casos do conjunto `controlled_generation_v1` e redução de perda de pelo menos 20%. Esses dois prefixos também aparecem no treino; o teste comprova memorização de continuações exatas, não generalização. Se o caminho estiver definido mas o arquivo, formato, arquitetura ou avaliação forem inválidos, a API falha ao iniciar; não há fallback silencioso para um modelo aleatório. Sem essa variável, geração permanece desativada.

## Endpoints

Base local: `http://127.0.0.1:8765`

| Método | Rota | Uso |
|---|---|---|
| `GET` | `/api/status` | Informa se geração e treinamento estão habilitados. |
| `GET` | `/api/conversations` | Lista conversas, ordenadas por criação. |
| `POST` | `/api/conversations` | Cria conversa. Corpo: `{"title":"Chat 1"}`; título é opcional. |
| `GET` | `/api/conversations/{id}` | Lê conversa, mensagens e correções registradas. |
| `POST` | `/api/conversations/{id}/messages` | Registra mensagem do usuário. Corpo: `{"content":"..."}`. |
| `POST` | `/api/messages/{id}/corrections` | Registra correção explícita de uma mensagem do Genesis. Corpo: `{"content":"..."}`. |
| `GET` | `/api/training-events?status=pending_review` | Lista eventos de correção com proveniência, filtrados por estado. |
| `POST` | `/api/training-events/{id}/review` | Aprova ou rejeita explicitamente um evento. Corpo: `{"decision":"approved"}` ou `{"decision":"rejected"}`. |
| `GET` | `/api/replay-buffer?limit=100` | Inspeciona exemplos aprovados atualmente mantidos no replay buffer. |
| `GET` | `/api/episodic-memories?limit=100&offset=0&include_archived=false` | Lista episódios ativos; `include_archived=true` inclui os arquivados. |
| `POST` | `/api/episodic-memories/{id}/restore` | Restaura um episódio arquivado à memória ativa. |
| `GET` | `/api/memory-retention-events?limit=100&offset=0` | Consulta auditoria de arquivamentos e restaurações. |
| `GET` | `/` | Abre o dashboard visual local. |
| `GET` | `/api/dashboard/summary` | Retorna métricas disponíveis e o estado dos componentes. |
| `WS` | `/ws/dashboard` | Envia uma atualização do resumo a cada solicitação `refresh` do cliente. |

Sem checkpoint configurado, o envio retorna `generation.status = "disabled"` e persiste somente a mensagem do usuário. Com checkpoint válido, a API carrega um único modelo compartilhado pelos chats, inclui o histórico isolado daquela conversa como contexto e persiste uma mensagem `assistant` gerada por greedy decoding. A resposta é limitada a 32 bytes; bytes que não formam UTF-8 são substituídos na exibição.

Essa geração é experimental: comprova apenas que um checkpoint pode completar bytes a partir do contexto. Não demonstra competência conversacional geral. A API informa essa limitação na resposta e não treina o modelo durante a inferência. O endpoint de status reflete se um checkpoint foi carregado; treinamento automático continua desabilitado.

Uma correção somente pode apontar para uma mensagem com papel `assistant`. Cada correção é preservada como evento separado e tem status `recorded_not_trained`: registrar uma correção **não** altera os pesos nem inicia treinamento. Para respostas geradas nesta versão, o evento guarda o snapshot exato do prompt, os IDs da mensagem do usuário e da resposta, o ID da correção, o alvo corrigido e a data de origem. O evento começa em `pending_review`.

Eventos sem snapshot de contexto (por exemplo, respostas antigas anteriores a esta versão) são preservados como `ineligible`; eles não podem ser aprovados. Eventos elegíveis precisam ser aprovados ou rejeitados explicitamente em `/docs`. A aprovação insere o exemplo no replay buffer persistente, limitado por `training.replay_buffer_size` em `config/genesis.yaml`; ao atingir o limite, o exemplo mais antigo sai do buffer, mas seu evento de origem continua preservado. Aprovar **não treina** o modelo. `training_enabled` permanece `false`.

Os históricos são isolados por conversa. A API não oferece exclusão de conversas nesta etapa. A interface e a API devem permanecer locais; inicie o servidor vinculado a `127.0.0.1`, nunca a `0.0.0.0`.

Mensagens de usuário, respostas do Genesis e correções são indexadas
automaticamente como episódios, inclusive mensagens existentes ao iniciar a
versão pela primeira vez. `GET /api/episodic-memories` retorna os registros mais
recentes, com `limit` entre 1 e 500 e `offset` não negativo. O índice referencia
os textos já armazenados em vez de duplicá-los. Essa etapa não resume, classifica,
treina nem injeta episódios no prompt do modelo.

A captura respeita `memory.episodic_enabled` em `config/genesis.yaml`. Quando
desativada, novas mensagens e correções não são indexadas; episódios existentes
continuam consultáveis. Mensagens criadas durante o período desativado não são
indexadas retroativamente ao reativar a opção.

`memory.active_episode_limit` limita episódios ativos (padrão: 10.000). Ao
exceder o limite, os mais antigos são arquivados primeiro. Arquivar não apaga
conteúdo: a API permite consultar itens arquivados e restaurá-los. Cada transição
é registrada em `/api/memory-retention-events` com a versão da política, motivo,
ator e horário. Restaurações que ultrapassem o limite arquivam outros itens
ativos, preservando a capacidade configurada. O limite se aplica ao índice
episódico ativo; não limita os históricos de conversa nem o uso total de disco.

Ao abrir a seção Conversas pela primeira vez, o dashboard reutiliza as duas primeiras conversas existentes e cria as que faltarem, com os títulos `Chat 1` e `Chat 2`. A interface mantém os dois históricos separados.

O dashboard mede RAM do sistema, VRAM CUDA quando disponível e o total real de conversas persistidas. Contagem de parâmetros ativos, treinamento, métricas de loss, memórias e decisões de Moral são exibidos como indisponíveis enquanto seus componentes não estiverem conectados. A utilização percentual da GPU é mostrada quando PyNVML estiver instalado; caso contrário, o painel informa que a dependência está ausente.

## Contrato de mensagem

O detalhe de uma conversa retorna mensagens com `id`, `conversation_id`, `role`, `content`, `created_at` e uma lista `corrections`. Uma correção inclui `corrected_content`, data de criação, estado de revisão e ID do evento de treino quando disponível. O envio retorna `assistant_message` quando a geração experimental está habilitada; caso contrário esse campo é nulo. Consulte `/docs` no servidor para o esquema OpenAPI completo.

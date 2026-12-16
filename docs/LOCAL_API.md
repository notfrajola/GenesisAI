# API local de conversas

A API fornece persistência local para o dashboard. Ela não chama serviços externos, não treina automaticamente e ainda não gera respostas com o modelo Genesis.

## Executar

Na raiz do repositório, com as dependências instaladas:

```powershell
.\.venv\Scripts\python.exe -m uvicorn genesis.api.main:app --host 127.0.0.1 --port 8765
```

O armazenamento padrão fica em `data/genesis.sqlite3`, ignorado pelo Git. Para usar outro arquivo, defina `GENESIS_DATABASE_PATH` antes de iniciar o servidor.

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
| `GET` | `/` | Abre o dashboard visual local. |
| `GET` | `/api/dashboard/summary` | Retorna métricas disponíveis e o estado dos componentes. |
| `WS` | `/ws/dashboard` | Envia uma atualização do resumo a cada solicitação `refresh` do cliente. |

O envio de uma mensagem do usuário retorna `generation.status = "disabled"` e explica que o Genesis ainda não gera respostas de chat. A mensagem é persistida, mas a API não inventa uma resposta.

Uma correção somente pode apontar para uma mensagem com papel `assistant`. Cada correção é preservada como evento separado e tem status `recorded_not_trained`: registrar uma correção **não** altera os pesos nem inicia treinamento. Até haver geração de respostas, o endpoint de correção está preparado para integração futura, mas não haverá mensagens do Genesis criadas automaticamente.

Os históricos são isolados por conversa. A API não oferece exclusão de conversas nesta etapa. A interface e a API devem permanecer locais; inicie o servidor vinculado a `127.0.0.1`, nunca a `0.0.0.0`.

Ao abrir a seção Conversas pela primeira vez, o dashboard reutiliza as duas primeiras conversas existentes e cria as que faltarem, com os títulos `Chat 1` e `Chat 2`. A interface mantém os dois históricos separados.

O dashboard mede RAM do sistema, VRAM CUDA quando disponível e o total real de conversas persistidas. Contagem de parâmetros ativos, treinamento, métricas de loss, memórias e decisões de Moral são exibidos como indisponíveis enquanto seus componentes não estiverem conectados. A utilização percentual da GPU é mostrada quando PyNVML estiver instalado; caso contrário, o painel informa que a dependência está ausente.

## Contrato de mensagem

O detalhe de uma conversa retorna mensagens com `id`, `conversation_id`, `role`, `content`, `created_at` e uma lista `corrections`. Uma correção inclui `corrected_content`, data de criação e status. Consulte `/docs` no servidor para o esquema OpenAPI completo.

# Arquitetura técnica

## 1. Componentes

### Genesis Core
Modelo neural causal inicializado aleatoriamente. A proposta inicial é um Transformer decoder pequeno, em nível de byte, com aproximadamente 5 milhões de parâmetros. Essa configuração é um ponto de partida experimental, não uma arquitetura comprovadamente ótima.

`config/genesis.yaml` é a fonte de configuração do modelo. O núcleo valida os campos de arquitetura ao carregar o arquivo e rejeita combinações incompatíveis em vez de recorrer silenciosamente a valores padrão.

A representação de bytes (0 a 255) é uma codificação técnica fixa, não um vocabulário semântico pré-aprendido. O modelo não recebe embeddings ou pesos linguísticos pré-treinados.

### Conversation Manager
The local API persists conversations and isolated histories in SQLite. When a checkpoint path is explicitly configured, all conversations use one shared Genesis model while each request receives only that conversation's bounded history. Greedy generation is limited to 32 bytes and labeled experimental; it does not train the model. Without a checkpoint, the API reports generation as disabled instead of returning a fabricated answer. See [LOCAL_API.md](LOCAL_API.md) for the HTTP contract.

### Memory System
Separar explicitamente:
- Memória de trabalho: contexto temporário de uma conversa.
- Memória episódica: registro de interações e eventos.
- Memória semântica: associações consolidadas e recuperáveis.
- Memória neural: informação distribuída nos pesos.
- Checkpoints: snapshots recuperáveis do modelo e do estado do otimizador.

### Moral
Modelo neural avaliador independente do Genesis Core, com pesos e checkpoints próprios. Seu alvo supervisionado é a prioridade de retenção informada explicitamente por uma pessoa (0 = baixa, 100 = alta). As entradas são somente recência, recorrência, tipo de episódio e sinais de revisão de correções explícitas; o texto e a marcação de sensibilidade não entram na rede. A sensibilidade só ativa `review_required` para revisão humana.

O avaliador permanece indisponível até haver ao menos 20 avaliações em 10 grupos de conteúdo distintos e um candidato superar o baseline de média constante em validação agrupada por conteúdo. O conjunto transferido para o treinamento contém apenas features numéricas, alvos e tokens aleatórios de agrupamento, sem texto ou IDs de memória. A validação é um filtro experimental inicial, não comprovação de generalização.

Mesmo carregado, Moral somente recomenda uma pontuação. Não pode apagar ou arquivar memórias, iniciar treinamento do Genesis, alterar seus pesos nem tomar decisões automáticas. A configuração mantém `can_delete_memories: false`; o usuário precisa habilitar `moral.enabled` e apontar `GENESIS_MORAL_CHECKPOINT_PATH` para um checkpoint local validado.

### Local Summarizer
O resumidor é um componente neural independente do Genesis Core e do Moral. Ele usa textos locais explícitos `source` e `summary`, com `group_key` aleatório por grupo para split agrupado. O treino exige pelo menos 20 exemplos em 10 grupos. O candidato só recebe checkpoint se superar um baseline extrativo na validação agrupada. O checkpoint contém arquitetura, pesos, seed e métricas, mas não ativa consolidação automática. `summarizer.enabled` não pode ser ativado até existir um checkpoint validado; `can_consolidate_memories` deve permanecer `false`.

Consolidação episódica cria uma memória semântica separada e arquiva reversivelmente as origens. Restaurar a memória semântica reativa as origens. O processo exige checkpoint resumidor aprovado e permanece desligado por configuração até validação manual.

### Personality Engine
Mantém uma registry separada de fatos. Nesta etapa, registra apenas chaves de estilo de interação informadas pelo usuário; cada chave recebe um prior determinístico 1–4 a partir de uma seed aleatória persistida no SQLite. A escala significa aversão forte (1) a preferência forte (4). Priors ficam latentes; avaliações explícitas são auditadas, mas nenhum valor afeta respostas. Os limites reservados para o futuro mecanismo são 10 sinais consecutivos, confiança mínima de 0,70 e margem de histerese de 0,20; não são aplicados enquanto não existir classificador local validado. Tópicos, descoberta automática e classificador continuam desativados. `personality.enabled` não pode ser ativado antes da validação. Preferências nunca podem bloquear fatos ou tarefas.

O classificador local é separado do Genesis Core e usa features de distribuição de bytes e cabeças independentes para estilo 1–4 e tópicos multilabel. O dataset JSONL fica local e usa `group_key` para divisão agrupada. Treino exige pelo menos 20 exemplos em 10 grupos. O checkpoint só pode ser aprovado se melhorar simultaneamente a MAE de estilo e a acurácia de tópicos em relação aos baselines. Nenhuma preferência é aplicada enquanto `personality_classifier.enabled` e `validated` forem falsos.

A inércia exige 10 sinais consecutivos com confiança mínima de 0,70 e margem de histerese de 0,20. Cada sinal fica auditado no SQLite, mas nunca altera o valor da preferência automaticamente. A decisão permanece `classifier_not_validated` até o checkpoint aprovado estar carregado; explicit feedback humano continua separado e prevalece como registro explícito.

### Entity Extractor
O extrator de entidades é independente do Genesis Core, Moral e do classificador de personalidade. Produz apenas candidatos de entidades em modo `record_only`; não cria fatos semânticos, não altera episódios e não escreve na memória. O treino usa texto local rotulado por entidade e validação agrupada por `group_key`. Exige pelo menos 20 exemplos em 10 grupos. Candidatos só recebem checkpoint se superarem o baseline de não detecção. `entity_extractor.enabled` e `validated` devem permanecer falsos até aprovação manual.

### Evolution Engine
Propõe mudanças estruturais isoladas. Cada proposta deve:
1. Criar checkpoint.
2. Registrar hipótese e justificativa mensurável.
3. Criar variante experimental.
4. Avaliar em conjunto de validação interno e versionado.
5. Comparar com baseline.
6. Aceitar ou reverter.
7. Registrar alteração na timeline.

A evolução não deve modificar o código-fonte, permissões do sistema, firewall ou mecanismos de segurança.
As propostas de expansão e poda são configuradas isoladamente e registradas no SQLite com baseline e variante mensuráveis. Nenhuma mudança é aplicada ao código ou aos pesos; aceite ou rollback exigem checkpoint baseline e validação comparativa registrados.

Transferência preservadora é planejada por sobreposição de configuração: contexto, cabeças e multiplicador FF devem permanecer iguais, e apenas largura/camadas podem diferir. O plano registra a faixa de sobreposição e exige checkpoint fonte existente, mas mantém `planned_not_applied` até existir validação funcional aprovada.

Testes comparativos usam uma suíte versionada e exigem simultaneamente loss inferior ao baseline e acurácia não regressiva. A decisão é registrada como `passed` ou `rejected`; a avaliação não aplica o modelo variante.

Snapshots estruturais são criados antes de uma evolução autorizada e vinculados ao ID da proposta. Restaurar exige um caminho alvo inexistente, impedindo sobrescrita silenciosa; o modelo ativo não é substituído automaticamente.

### Dashboard
Exibir, no mínimo:
- Parâmetros totais e delta por evento/mensagem.
- Camadas, unidades, conexões e versão da arquitetura.
- Passos de otimização, loss de treino e validação.
- Uso de GPU, VRAM e RAM.
- Tamanho dos pesos e checkpoints em disco.
- Memória episódica, semântica e de trabalho em unidades e bytes.
- Quantidade de conversas e avaliações humanas de Moral, além do estado do avaliador.
- Preferências, histórico de mudanças e timeline.

Não somar VRAM, RAM e armazenamento em uma única métrica de “memória”.

## 2. Fluxo de dados

1. Usuário envia mensagem para uma conversa.
2. Conversation Manager carrega contexto local daquela conversa.
3. Genesis gera uma saída.
4. Interação, resposta e feedback explícito são registrados como evento.
5. O pipeline de aprendizado decide se há sinal de treinamento suficiente.
6. A fila de treinamento aplica uma atualização controlada.
7. Moral pode recomendar prioridade de retenção a partir de features estruturadas e rótulos humanos; qualquer ação continua manual.
8. Dashboard recebe eventos de telemetria por WebSocket.

A resposta gerada pelo próprio modelo não deve ser automaticamente considerada um alvo correto de treinamento.

## 3. Persistência

SQLite: conversas, mensagens, snapshots de prompt, correções explícitas, eventos de treino com IDs de origem, replay buffer persistente e limitado, índice episódico que referencia mensagens/correções sem duplicar texto, trilhas de auditoria de retenção e rótulos humanos do avaliador Moral. Aprovação não inicia treino; a remoção do buffer por capacidade não apaga o evento de proveniência. Episódios são registrados automaticamente, limitados por configuração e arquivados reversivelmente em ordem FIFO; não são resumidos nem adicionados ao prompt. A consolidação fica adiada até existir um resumidor local validado; quando disponível, as origens serão arquivadas automaticamente sem exclusão definitiva. O avaliador Moral só pontua após validação offline de checkpoint e não executa ações. O contrato atual da API está em [LOCAL_API.md](LOCAL_API.md).

Arquivos locais: pesos, estados do otimizador, checkpoints, snapshots de arquitetura e buffers de replay.

Cada checkpoint deve registrar versão do código, configuração, seed, arquitetura, quantidade de parâmetros, estado do otimizador e identificador do conjunto de validação.

O formato genérico atual salva configuração da arquitetura, pesos, seed, data e versão do PyTorch; o estado do otimizador é incluído quando fornecido. O carregamento usa `weights_only`, valida formato e arquitetura, e não sobrescreve checkpoints existentes.

O script `scripts/validate_rtx4080.py` verifica a configuração, a contagem de parâmetros, a inferência determinística e a restauração do checkpoint na GPU de referência, sem executar treinamento.

O script `scripts/evaluate_generation.py` treina e avalia duas continuações curtas (`A -> Z`, `B -> Y`) nos mesmos exemplos de treino. A aprovação verifica memorização/continuação exata, não generalização; não atesta fluência ou habilidade de conversa geral.

## 4. Segurança de execução

O modelo e Moral não recebem ferramentas de shell, execução arbitrária, acesso direto à rede ou permissão de apagar arquivos. O backend expõe somente operações explicitamente permitidas. O processo deve escutar em `127.0.0.1`, não em todas as interfaces.

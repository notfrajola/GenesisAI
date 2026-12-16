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
Segundo modelo avaliador, independente do Genesis Core. No início não possui semântica para reconhecer conceitos como trauma, amizade ou relevância. Suas decisões iniciais serão experimentais e estocásticas, com critérios aprendidos gradualmente por feedback e evidências.

Moral e Genesis podem contribuir para uma pontuação de retenção. Qualquer fórmula inicial deverá ser configurável, versionada e avaliada, não tratada como verdade universal.

Moral não pode apagar definitivamente memórias. Suas ações permitidas são sugerir prioridade, retenção, compressão ou arquivamento. A exclusão definitiva exige política explícita e mecanismo de recuperação.

### Personality Engine
Mantém preferências separadas de competência factual. Preferências iniciais podem ser sorteadas em escala de 1 a 4 para tópicos ainda não encontrados, com seed persistida, registro de origem e alta inércia. Uma preferência não pode bloquear a análise de fatos ou a execução de tarefas.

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

### Dashboard
Exibir, no mínimo:
- Parâmetros totais e delta por evento/mensagem.
- Camadas, unidades, conexões e versão da arquitetura.
- Passos de otimização, loss de treino e validação.
- Uso de GPU, VRAM e RAM.
- Tamanho dos pesos e checkpoints em disco.
- Memória episódica, semântica e de trabalho em unidades e bytes.
- Quantidade de conversas, memórias e decisões de Moral.
- Preferências, histórico de mudanças e timeline.

Não somar VRAM, RAM e armazenamento em uma única métrica de “memória”.

## 2. Fluxo de dados

1. Usuário envia mensagem para uma conversa.
2. Conversation Manager carrega contexto local daquela conversa.
3. Genesis gera uma saída.
4. Interação, resposta e feedback explícito são registrados como evento.
5. O pipeline de aprendizado decide se há sinal de treinamento suficiente.
6. A fila de treinamento aplica uma atualização controlada.
7. Moral e Genesis podem avaliar a experiência para propor política de memória.
8. Dashboard recebe eventos de telemetria por WebSocket.

A resposta gerada pelo próprio modelo não deve ser automaticamente considerada um alvo correto de treinamento.

## 3. Persistência

SQLite: conversas, mensagens, snapshots de prompt, correções explícitas, eventos de treino com IDs de origem, replay buffer persistente e limitado, índice episódico que referencia mensagens/correções sem duplicar texto e trilha de auditoria de retenção. Aprovação não inicia treino; a remoção do buffer por capacidade não apaga o evento de proveniência. Episódios são registrados automaticamente, limitados por configuração e arquivados reversivelmente em ordem FIFO; ainda não são resumidos, classificados ou adicionados ao prompt. O contrato atual da API está em [LOCAL_API.md](LOCAL_API.md).

Arquivos locais: pesos, estados do otimizador, checkpoints, snapshots de arquitetura e buffers de replay.

Cada checkpoint deve registrar versão do código, configuração, seed, arquitetura, quantidade de parâmetros, estado do otimizador e identificador do conjunto de validação.

O formato genérico atual salva configuração da arquitetura, pesos, seed, data e versão do PyTorch; o estado do otimizador é incluído quando fornecido. O carregamento usa `weights_only`, valida formato e arquitetura, e não sobrescreve checkpoints existentes.

O script `scripts/validate_rtx4080.py` verifica a configuração, a contagem de parâmetros, a inferência determinística e a restauração do checkpoint na GPU de referência, sem executar treinamento.

O script `scripts/evaluate_generation.py` treina e avalia duas continuações curtas (`A -> Z`, `B -> Y`) nos mesmos exemplos de treino. A aprovação verifica memorização/continuação exata, não generalização; não atesta fluência ou habilidade de conversa geral.

## 4. Segurança de execução

O modelo e Moral não recebem ferramentas de shell, execução arbitrária, acesso direto à rede ou permissão de apagar arquivos. O backend expõe somente operações explicitamente permitidas. O processo deve escutar em `127.0.0.1`, não em todas as interfaces.

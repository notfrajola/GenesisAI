# GenesisAI | Progresso e continuidade

**Atualizado em 16 de dezembro de 2026.** O núcleo neural e o primeiro ciclo de treino e recarga passaram na RTX 4080. O teste seguinte mostrou que a preferência pelo código aprendido se estende a frases novas, mas não demonstrou que a escolha depende da cor da caixa. O próximo marco é testar duas associações concorrentes no mesmo modelo.

## Objetivo e requisitos do projeto

GenesisAI é um experimento de IA textual local para Windows, com Python, PyTorch e CUDA, em uma **RTX 4080 de 16 GB** e **32 GB de RAM**. O modelo começa com pesos aleatórios, lê bytes UTF-8 e não usa modelo pré-treinado nem corpus externo. A instalação de dependências pode usar internet; a operação deve funcionar offline. O GitHub guarda código e documentação, não executa o Genesis.

Visão de longo prazo, **ainda não implementada nesta etapa**:

- Aprendizado contínuo durante conversas, com um núcleo de pesos compartilhado entre chats e contexto imediato separado por conversa.
- Persistência de experiências, arquitetura e estado do treinamento entre reinícios. Cada resposta deve usar uma versão estável dos pesos; publicar atualizações entre respostas.
- Crescimento e poda autônomos dentro dos recursos do hardware, com controle de integridade externo. Comparar candidatos a crescimento com um controle que continue treinando sem mudar de tamanho, medindo desempenho, regressão e custo de VRAM.
- **Moral** como segundo sistema neural, com pesos próprios, influenciando a retenção sem anular o voto do Genesis. A composição 65% Moral / 35% Genesis é uma hipótese inicial, não um resultado validado. Separar recuperação, seleção para treino e arquivamento reversível no *Sleep Cycle*. Arquivar uma experiência não desfaz o que ela mudou nos pesos.
- Preferências persistentes de 1 a 4, sorteadas no primeiro contato com um assunto, difíceis de mudar e sem alterar fatos ou bloquear respostas.
- Interface web local e dashboard com uso de recursos, timeline, decisões do Moral, idade simbólica e marcos medidos. Exibir separadamente **variação na quantidade de parâmetros** e **atualizações dos pesos**: aprender não exige aumentar a rede.

## Repositório e modo de trabalho

- Repositório: [notfrajola/GenesisAI](https://github.com/notfrajola/GenesisAI/). Raiz local: `C:\AI\GenesisAI`.
- A estrutura foi fornecida via `git ls-files`. O scaffold usa `src/genesis/`, com `api/`, `core/`, `memory/`, `moral/`, `personality/` e `telemetry/`, além de `config/genesis.yaml`, `docs/`, `pyproject.toml` e `tests/test_health.py`. Não foi possível inspecionar diretamente a árvore remota nem confirmar quais patches já foram commitados.
- Os arquivos de inicialização listados eram `_init_.py`, não `__init__.py`. Os diagnósticos adicionam `src` ao caminho de importação e não exigem renomeá-los. Não modificar API, YAML, empacotamento ou arquivos existentes sem verificar o conteúdo e a necessidade.
- **Forma de trabalho:** o assistente escreve o código e entrega patches incrementais com caminhos relativos à raiz. João aplica os arquivos, roda os comandos no PowerShell e devolve a saída. Preservar o que já funciona. Não versionar `.venv`, checkpoints nem dados de conversa.

## O que foi entregue e validado

| Entrega | Arquivos e resultado |
|---|---|
| **Core 0.1.0** | Primeiro ZIP avulso. Foi substituído pelo patch alinhado ao repositório; não aplicar os dois. |
| **Core 0.1.1** | `src/genesis/core/neural_network.py`, `scripts/smoke_test_core.py`, `tests/test_neural_network.py`, `requirements-cuda.txt` e `INSTALACAO_CORE.md`. João confirmou que o diagnóstico e os testes do núcleo passaram no PC. |
| **Learning 0.2.0** | `src/genesis/learning/learning_engine.py`, `scripts/smoke_test_learning.py` (nome previsto no patch) e `INSTALACAO_LEARNING.md`. O treino inicializa um modelo novo, faz 40 atualizações com AdamW por padrão, mede a perda de previsão do próximo byte e grava os pesos se a perda cair pelo menos 20%. A recarga verifica a perda em outro processo, sem treino. Ambos passaram na RTX 4080. |
| **Diagnóstico de contexto** | `scripts/probe_learning.py` compara quatro códigos antes e depois do treino, usando o mesmo checkpoint. João executou e forneceu o resultado completo. O script não treina nem altera o checkpoint. |

**Núcleo:** Transformer causal somente decoder, 4 blocos, largura 320, 5 cabeças, MLP de largura 1280 e janela de 256 bytes. Tem **5.178.240 parâmetros** e produz 256 pontuações por posição, uma para cada byte. O smoke test usa 22 bytes UTF-8 e espera saída `(1, 22, 256)` com valores finitos. CUDA é o padrão, sem troca silenciosa para CPU.

**Nota sobre os scripts:** a saída local de João mostra `scripts/smoke_test_core.py train` e `verify`, embora o patch tenha previsto `scripts/smoke_test_learning.py` para esses subcomandos. O motivo não foi verificado. Antes de alterar ou chamar esses arquivos novamente, conferir o conteúdo local e descobrir qual implementa `train` e `verify`. Não renomear nem sobrescrever por suposição.

## Resultados reproduzidos no PC

### Treino e recarga dos pesos

- Texto exato: `O codigo da caxa azul e ZETA-17` (com `caxa` e sem ponto final).
- Perda inicial: **5,609041**. Perda final: **0,002461**. Redução real: **aprox. 99,96%**; `100.0%` foi arredondamento no terminal.
- Perda após recarga em outro processo, sem treino: **0,002461**. Saídas: `PASS LEARNING` e `PASS RELOAD`.
- Checkpoint de diagnóstico: `.venv\genesisai-learning-demo\checkpoint.pt`. Mantê-lo para comparação e usar outro caminho para o próximo experimento. Ele preserva pesos e métricas, mas não o estado do otimizador. Apagar o `.venv` apaga esse checkpoint.

### Variações do contexto

Pontuação = log-probabilidade média por byte do código candidato dado o prefixo e os bytes anteriores do próprio candidato. Quanto maior, melhor. Alternativas testadas: `ZETA-18`, `ZETA-71` e `BETA-17`.

| Prefixo | ZETA-17 inicial | ZETA-17 treinado | Margem sobre a melhor alternativa após treino |
|---|---:|---:|---:|
| `O codigo da caxa azul e ` | -5,5704 | -0,0031 | +1,7355 |
| `O codigo da caixa azul e ` | -5,6111 | -0,6762 | +0,4379 |
| `Qual o codigo da caixa azul? ` | -5,5251 | -0,3793 | +1,0449 |
| `O codigo da caixa verde e ` | -5,4819 | -0,5670 | +0,8365 |

**Conclusão:** o treino alterou as previsões, e a recarga preservou a mudança. `ZETA-17` também foi o candidato mais favorecido com a grafia corrigida, a pergunta reformulada e a caixa verde. O controle verde impede concluir que o modelo aprendeu especificamente **azul → ZETA-17**. O teste compara candidatos fornecidos; não mede geração livre, compreensão, capacidade de dizer “não sei” ou aprendizado contínuo.

## Próximo patch: associação condicionada à cor

1. Partir de pesos aleatórios em um novo experimento, preservando o checkpoint anterior como referência. Treinar **as duas associações no mesmo modelo**: `azul → ZETA-17` e `verde → ZETA-18`. Usar exemplos balanceados, com o mesmo molde para as duas cores e sem reaproveitar as perguntas de avaliação no treino.
2. Separar antes do treino perguntas inéditas aos pares, diferindo **só na cor**. Exemplo: `Qual o codigo da caixa azul? ` e `Qual o codigo da caixa verde? `. Reservar mais de um molde de pergunta e usar os mesmos candidatos nas duas cores.
3. Medir antes do treino e após recarregar em outro processo, sem histórico, recuperação de memória ou novo treino. Reportar o vencedor, a margem e a taxa de acerto por cor, separando exemplos vistos e inéditos.
4. **Critério de sucesso:** em cada par de perguntas inéditas reservado para aceitação, `ZETA-17` vence para azul e `ZETA-18` vence para verde. Se o mesmo código vencer para as duas, não tratar o resultado como associação contextual. Um sucesso nesse teste ainda é evidência restrita ao experimento, não prova de compreensão geral.

Só depois desse marco, avançar para uma interface local com dois chats e correções explícitas. Crescimento autônomo, poda e Moral devem ser introduzidos separadamente para distinguir o efeito de cada mecanismo.

## Ambiente e diagnóstico rápido

Usar o ambiente que já passou nos testes. O pacote previu Python 3.11 de 64 bits e PyTorch 2.7.1 para CUDA 12.8. Se o launcher `py` não existir, verificar `python` antes de reinstalar. `numpy` não é comando do PowerShell; não instalar apenas por um aviso se o teste já passar. Se um erro de importação realmente bloquear a execução, tratar a dependência no próprio `.venv`, não no Python global.

```powershell
cd C:\AI\GenesisAI
nvidia-smi
.\.venv\Scripts\python.exe .\scripts\probe_learning.py
```

O último comando é opcional para reproduzir o diagnóstico já concluído e precisa do checkpoint e do script locais. Para continuar em outro chat, fornecer este arquivo e, antes da geração do próximo patch, compartilhar os scripts locais relevantes se houver divergência em relação aos nomes previstos.

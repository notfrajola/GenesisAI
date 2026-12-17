# Protocolo de aprendizado

## Objetivo
Permitir aprendizado incremental sem assumir que toda mensagem recebida representa uma verdade ou que toda saída gerada pelo modelo está correta.

## Tipos de sinal

- Entrada: texto fornecido pelo usuário, armazenado como observação.
- Saída: resposta produzida pelo modelo, armazenada como geração.
- Correção: conteúdo corrigido explicitamente pelo usuário.
- Avaliação: feedback explícito sobre qualidade, utilidade ou adequação.
- Tarefa controlada: exemplo com alvo conhecido criado durante a própria interação.

Somente sinais com alvo identificável entram no treinamento supervisionado. Uma mensagem de entrada isolada não fornece, por si só, a resposta correta para a próxima mensagem.

## Pipeline

1. Registrar evento bruto e proveniência.
2. Separar observações, gerações e correções explícitas.
3. Exigir revisão/aprovação explícita para tornar uma correção elegível.
4. Validar formato, contexto e consistência da origem.
5. Adicionar exemplos aprovados ao replay buffer persistente e limitado.
6. Treinar um candidato offline em pequenos lotes, usando apenas os pares
   prompt/alvo aprovados no replay buffer.
7. Medir a loss do alvo condicionado ao prompt, tanto no treino quanto em um
   arquivo JSONL de validação independente.
8. Rejeitar o candidato se a loss de qualquer exemplo de validação subir mais
   de `1e-6`. Nenhum prompt de validação pode aparecer no replay usado pelo ciclo.
9. Salvar o candidato em um caminho novo somente se a política de aceitação for
   satisfeita. O checkpoint baseline nunca é sobrescrito nem promovido sozinho.

## Proteções contra esquecimento e auto-reforço

- Não usar a saída do próprio Genesis como verdade sem validação.
- Manter replay buffer de exemplos anteriores.
- Monitorar regressão em tarefas previamente aprendidas.
- Limitar tamanho e frequência das atualizações.
- Permitir rollback para checkpoint anterior.
- Registrar a origem de cada alvo de treinamento.
- Uma aprovação de evento autoriza somente a elegibilidade; não inicia treino.
- Eventos evictados do buffer permanecem no registro de proveniência e não são apagados.
- O CLI lê o replay com SQLite em modo somente leitura e não é chamado pela API.
- Uma rejeição não salva checkpoint; o baseline continua sendo o checkpoint ativo.
- A validação deve conter prompts independentes, com alvos conhecidos, que não
  tenham sido usados no replay nem no treino anterior que está sendo avaliado.

## Rótulos do avaliador Moral

Uma avaliação explícita de prioridade de retenção treina somente o modelo Moral
independente; ela nunca entra no replay buffer do Genesis. O score é um alvo
humano normalizado para 0–1. A entrada neural é limitada a recência,
recorrência, tipo de episódio e estado de revisão de correções explícitas. O
conteúdo não é vetorizado nem enviado à rede; o indicador de sensibilidade fica
fora das features e serve exclusivamente para solicitar revisão humana.

O treino Moral ocorre em CLI separado, em um conjunto exportado sem texto e sem
IDs de episódio. A partição é feita por token aleatório por conteúdo para manter duplicatas
idênticas juntas; o candidato só é salvo se superar o baseline de média
constante em MAE held-out. Isso não comprova generalização, não habilita ações
automáticas e não altera o checkpoint ou os pesos do Genesis.

## Limite de expectativa

Sem corpus externo e com poucos exemplos de um único usuário, não se deve esperar fluência geral. O primeiro objetivo experimental é aprender associações simples, padrões locais e tarefas delimitadas. A evolução deve ser avaliada por testes, não por impressões subjetivas ou número de parâmetros.

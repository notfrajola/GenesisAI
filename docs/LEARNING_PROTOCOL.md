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
6. Treinar um candidato offline em pequenos lotes.
7. Medir loss de treino e validação.
8. Comparar regressões em exemplos anteriores.
9. Salvar checkpoint candidato somente se a política de aceitação for satisfeita.

## Proteções contra esquecimento e auto-reforço

- Não usar a saída do próprio Genesis como verdade sem validação.
- Manter replay buffer de exemplos anteriores.
- Monitorar regressão em tarefas previamente aprendidas.
- Limitar tamanho e frequência das atualizações.
- Permitir rollback para checkpoint anterior.
- Registrar a origem de cada alvo de treinamento.
- Uma aprovação de evento autoriza somente a elegibilidade; não inicia treino.
- Eventos evictados do buffer permanecem no registro de proveniência e não são apagados.

## Limite de expectativa

Sem corpus externo e com poucos exemplos de um único usuário, não se deve esperar fluência geral. O primeiro objetivo experimental é aprender associações simples, padrões locais e tarefas delimitadas. A evolução deve ser avaliada por testes, não por impressões subjetivas ou número de parâmetros.

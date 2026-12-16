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
2. Identificar se há alvo de treinamento ou apenas contexto.
3. Validar formato e consistência.
4. Adicionar exemplos elegíveis ao replay buffer.
5. Treinar em pequenos lotes.
6. Medir loss de treino e validação.
7. Comparar regressões em exemplos anteriores.
8. Salvar checkpoint apenas se a política de aceitação for satisfeita.

## Proteções contra esquecimento e auto-reforço

- Não usar a saída do próprio Genesis como verdade sem validação.
- Manter replay buffer de exemplos anteriores.
- Monitorar regressão em tarefas previamente aprendidas.
- Limitar tamanho e frequência das atualizações.
- Permitir rollback para checkpoint anterior.
- Registrar a origem de cada alvo de treinamento.

## Limite de expectativa

Sem corpus externo e com poucos exemplos de um único usuário, não se deve esperar fluência geral. O primeiro objetivo experimental é aprender associações simples, padrões locais e tarefas delimitadas. A evolução deve ser avaliada por testes, não por impressões subjetivas ou número de parâmetros.

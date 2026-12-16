# Roadmap

## Fase 0: Especificação e fundação
- [x] Definir princípios de aprendizado do zero.
- [x] Definir separação entre memória, personalidade e competência.
- [x] Definir isolamento operacional.
- [ ] Confirmar ambiente Python/CUDA no computador.
- [ ] Criar repositório privado e branch inicial.

## Fase 1: Núcleo mínimo
- [ ] Implementar configuração validada.
- [ ] Implementar modelo byte-level inicializado aleatoriamente.
- [ ] Testar contagem real de parâmetros.
- [ ] Criar checkpoint e restauração.
- [ ] Criar testes de determinismo e shape.

## Fase 2: Conversas e observabilidade
- [ ] API local.
- [ ] Persistência de conversas.
- [ ] Contextos separados e identidade compartilhada.
- [ ] Dashboard inicial e WebSocket.
- [ ] Métricas de GPU/RAM/VRAM.

## Fase 3: Aprendizado
- [ ] Eventos com proveniência.
- [ ] Feedback explícito.
- [ ] Replay buffer.
- [ ] Treino incremental controlado.
- [ ] Avaliação de regressão e rollback.

## Fase 4: Memória e Moral
- [ ] Memória episódica.
- [ ] Política de retenção auditável.
- [ ] Modelo Moral independente.
- [ ] Consolidação e arquivamento reversível.

## Fase 5: Personalidade
- [ ] Registro de preferências.
- [ ] Inicialização aleatória controlada.
- [ ] Inércia e histerese.
- [ ] Separação entre preferências e fatos.

## Fase 6: Evolução estrutural
- [ ] Experimentos de expansão e poda.
- [ ] Transferência preservadora de função quando aplicável.
- [ ] Testes comparativos.
- [ ] Checkpoints automáticos e rollback.

## Critério de avanço
Nenhuma fase que envolva treinamento ou auto-modificação deve ser considerada concluída sem testes automatizados, métricas registradas e caminho de reversão.

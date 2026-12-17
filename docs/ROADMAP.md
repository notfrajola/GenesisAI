# Roadmap

## Fase 0: Especificação e fundação
- [x] Definir princípios de aprendizado do zero.
- [x] Definir separação entre memória, personalidade e competência.
- [x] Definir isolamento operacional.
- [ ] Confirmar ambiente Python/CUDA no computador.
- [ ] Criar repositório privado e branch inicial.

## Fase 1: Núcleo mínimo
- [x] Implementar configuração validada.
- [ ] Implementar modelo byte-level inicializado aleatoriamente.
- [x] Testar contagem real de parâmetros.
- [x] Criar checkpoint e restauração.
- [x] Criar testes de determinismo e shape.
- [x] Avaliar continuacoes controladas de bytes antes de habilitar inferência experimental.

## Fase 2: Conversas e observabilidade
- [x] API local para conversas e dashboard (geração experimental opt-in via checkpoint local).
- [x] Persistência SQLite de conversas, mensagens e correções explícitas.
- [x] Dois históricos separados com contextos próprios conectados ao mesmo núcleo.
- [x] Dashboard inicial e WebSocket (telemetria de fundação; integração dos componentes pendente).
- [x] Métricas de RAM e VRAM; utilização GPU depende de PyNVML.

## Fase 3: Aprendizado
- [x] Eventos com proveniência.
- [x] Captura de correções explícitas (registradas para revisão; não treinam o modelo).
- [x] Replay buffer.
- [x] Treino incremental offline a partir apenas de exemplos aprovados.
- [x] Avaliação held-out com rejeição de regressão e baseline preservado.

## Fase 4: Memória e Moral
- [x] Memória episódica.
- [x] Política de retenção auditável.
- [x] Modelo Moral independente (coleta explícita e candidato offline; pontuações bloqueadas até validação).
- [x] Consolidação reversível implementada em SQLite: origens são arquivadas e podem ser restauradas junto da memória semântica.
- [ ] Ativar consolidação automática apenas após existir resumidor local validado.
- [x] Preparar resumidor neural local independente, exportador de dataset JSONL, checkpoint seguro e rejeição de candidatos que não superem o baseline.

## Fase 5: Personalidade (registro concluído; inferência adiada)
- [x] Registro auditável de preferências de estilo; tópicos aguardam modelo local.
- [x] Inicialização aleatória controlada com seed persistida; priors permanecem latentes.
- [x] Definir limites futuros de inércia/histerese (10 sinais consecutivos, confiança mínima 0,70 e margem 0,20); ainda sem aplicação automática.
- [ ] Aplicar inércia e histerese somente após validar o classificador local.
- [x] Implementar política auditável de inércia/histerese (10 sinais, confiança 0,70, margem 0,20); mutação bloqueada sem classificador validado.
- [x] Separação entre preferências e fatos.
- [ ] Classificador local validado para inferência automática e descoberta de tópicos (adiado por decisão; requer definição do fluxo de rotulagem).
- [ ] Infraestrutura do classificador neural local preparada; ativação e inferência bloqueadas até dados rotulados e validação agrupada aprovada.
- [ ] Preparar extrator neural local de entidades; candidatos apenas em modo de registro, sem escrita automática.

## Fase 6: Evolução estrutural
- [ ] Experimentos de expansão e poda.
- [x] Infraestrutura segura de propostas de expansão/poda, baseline obrigatório e validação comparativa antes de aceitar.
- [ ] Transferência preservadora de função quando aplicável.
- [x] Planejar transferência preservadora por sobreposição de largura/camadas, com checkpoint fonte obrigatório e aplicação bloqueada.
- [ ] Testes comparativos.
- [x] Gate comparativo exige perda menor e acurácia não regressiva; métricas ficam em versão de suíte auditável.
- [ ] Checkpoints automáticos e rollback.
- [x] Snapshots de checkpoint antes da evolução e restauração reversível por caminho explícito, sem sobrescrita.

## Critério de avanço
Nenhuma fase que envolva treinamento ou auto-modificação deve ser considerada concluída sem testes automatizados, métricas registradas e caminho de reversão.

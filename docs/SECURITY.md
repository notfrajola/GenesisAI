# Modelo de segurança

## Objetivo
Operação local e offline, com superfície de ataque mínima.

## Regras obrigatórias
- Backend vinculado a `127.0.0.1`.
- Nenhum endpoint de proxy, navegação ou busca externa.
- Nenhum shell, subprocesso ou execução de código exposto ao modelo.
- Nenhuma atualização automática ou download de modelos.
- Nenhuma telemetria externa.
- Checkpoints protegidos contra exclusão por Genesis ou Moral.
- Mudanças de arquitetura limitadas a estruturas neurais e dados autorizados.
- Logs locais para operações administrativas.

## Isolamento de rede
O código não consegue garantir sozinho isolamento absoluto. Para modo offline estrito:
1. Desconectar Ethernet e Wi-Fi ou desativar os adaptadores.
2. Configurar firewall para bloquear conexões de saída dos processos do projeto.
3. Manter a API vinculada somente a loopback.
4. Não instalar dependências durante a sessão offline.
5. Revisar dependências e seus requisitos antes de desconectar.

## Dados
Mensagens e checkpoints podem conter dados pessoais. O armazenamento deverá ficar em diretório local com permissões restritas e política de backup definida pelo usuário.

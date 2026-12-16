# AgroRAG — Web V1

Interface estática em português servida pela mesma aplicação FastAPI instrumentada,
na porta 8000. Não exige Node, npm, LangGraph, CORS ou outro container. Não altera a
configuração congelada, o Core Engine, a API /v1/query, nem os experimentos.
O HTML/CSS/JS fica em src/agrorag/web/static; a instalação local editável via uv
enxerga esses arquivos diretamente.

## Verificar

```bash
uv run ruff check --fix src/agrorag/web tests/test_web.py
uv run ruff format src/agrorag/web tests/test_web.py
uv run ruff check . && uv run mypy src && uv run pytest -v
```

## Executar localmente

Desligue apenas o processo Uvicorn antigo (Ctrl+C no terminal correspondente).
Mantenha Qdrant, Prometheus, Tempo e Grafana ativos.
Na sessão de terminal com a chave da OpenAI configurada:

```bash
export AGRO_RUNTIME_ROOT="$HOME/.local/share/agrorag/runtime-v1"
export AGRO_QDRANT_URL="http://127.0.0.1:6333"
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="http://127.0.0.1:4318/v1/traces"
uv run uvicorn agrorag.web.app:create_web_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Visite http://localhost:8000/. /docs, /ready, /v1/config, /metrics e /v1/query
continuam disponíveis. A página inicial só consulta /ready e /v1/config, sem abrir
requisições de geração. Os exemplos preenchem a pergunta, sem enviá-la.

## Comportamento

- Envia cada pergunta isoladamente a POST /v1/query; sem histórico enviado ao LLM.
- Histórico de até 20 consultas na memória da aba, sem localStorage ou cookies.
- Apresenta o resultado retornado pelo motor; não renderiza HTML ou Markdown vindo do LLM.
- O painel de evidências separa chunks recuperados dos citados, exibe citações literais,
  documento, páginas e identificador de chunk. Não há acesso ao PDF original nesta versão.
- Exibe abstenção e erros explicitamente, sem mostrar claims de resposta inválida.
- Métricas e traces permanecem na infraestrutura existente. Detalhes diagnósticos exibem
  o identificador retornado pelo Core Engine, que não é o ID de trace hexadecimal do Tempo.
- Não envia chave ao browser; não usa serviços externos, web fonts ou analytics.
- O servidor continua sendo apenas local: sem autenticação para exposição pública.
- Não há streaming; um pedido em execução aguarda o retorno síncrono.

## Limites de validação

Os testes de contrato HTTP foram executados offline com runtime simulado.
A sintaxe JavaScript foi verificada; a renderização e os cliques no navegador
não foram testados na máquina de preparação por ausência do binário Chromium.
Teste manualmente no Fedora antes de publicar. Não é uma build de produção
em wheel; para deploy empacotado, inclua e verifique os assets estáticos.

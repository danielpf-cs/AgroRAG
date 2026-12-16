# AgroRAG

Português · [English](README.md)

Assistente de pesquisa com IA para nutrição e manejo de pastagens de bovinos de corte no Brasil. Faça uma pergunta técnica e receba uma resposta com trechos e referências de páginas dos documentos consultados.

Quando não encontra evidências suficientes, o AgroRAG pode se abster em vez de inventar uma resposta.

## Como funciona

```mermaid
flowchart LR
    A[Pergunta] --> B[Embeddings OpenAI]
    A --> C[BM25]
    B --> D[Qdrant]
    D --> E[RRF ponderado]
    C --> E
    E --> F[Top 5 chunks]
    F --> G[LLM]
    G --> H[Validação de citações]
    H --> I[Resposta ou abstenção]
```

A pipeline de documentos extrai textos e tabelas de PDFs, divide o conteúdo em chunks e cria os índices de busca (635 chunks na V1). A configuração escolhida combina **30% de busca vetorial + 70% de busca por palavras-chave** com RRF ponderado.

## Resultados

![Comparação de retrieval no DEV e resultados do TEST reservado](docs/assets/results-pt.png)

- **90% de aprovação estrita:** 16 respostas aprovadas e 2 abstenções corretas em 20 perguntas do TEST.
- **94,4% de recall de evidências@5:** recuperação das evidências anotadas nas 18 perguntas respondíveis do TEST.
- **19,9 ms** de latência média de recuperação no TEST local em memória.
- **157 testes automatizados de software** aprovados localmente.

Comparamos estratégias de chunking, buscas vetorial e lexical, RRF ponderado, MMR e reranking no DEV (40 perguntas). A versão escolhida não usa MMR nem reranking: nenhum deles aumentou o recall de evidências nas configurações testadas (algumas variantes de MMR empataram com o baseline). O TEST foi avaliado com uma única configuração congelada e um LLM Judge. A amostra pequena é uma limitação, não uma garantia de precisão em uso real.

## Tecnologias

**RAG:** Docling · Python · BM25 · Qdrant · OpenAI  
**Aplicação:** FastAPI · HTML/CSS/JavaScript · integração opcional com LangGraph  
**Avaliação e monitoramento:** MLflow · OpenTelemetry · Prometheus · Tempo · Grafana

## Executar localmente

Requer Python, uv, chave da OpenAI, dados de runtime exportados e coleção Qdrant preenchida. Apenas clonar o repositório não disponibiliza os dados nem cria o índice.

```bash
uv sync
# Container Qdrant local já existente
podman start agrorag-qdrant

export AGRO_RUNTIME_ROOT="$HOME/.local/share/agrorag/runtime-v1"
export AGRO_QDRANT_URL="http://127.0.0.1:6333"
read -rs -p "OpenAI API key: " OPENAI_API_KEY; echo
export OPENAI_API_KEY

uv run python -m agrorag.cli --root "$AGRO_RUNTIME_ROOT" --check
uv run uvicorn agrorag.web.app:create_web_app --factory --host 127.0.0.1 --port 8000
```

Abra a [interface web](http://localhost:8000) ou a [documentação da API](http://localhost:8000/docs). Para o monitoramento opcional, execute `bash infra/observability/start.sh` e configure `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:4318/v1/traces` antes de iniciar a API.

```bash
uv run pytest -q
```

O AgroRAG é um protótipo local de pesquisa e não substitui orientação técnica ou veterinária individualizada.

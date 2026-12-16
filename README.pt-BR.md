# AgroRAG

Português · [English](README.md)

Assistente de pesquisa com IA para nutrição e manejo de pastagens de bovinos de corte no Brasil. Faça uma pergunta técnica e receba uma resposta com trechos e referências de páginas dos documentos consultados.

Quando não encontra evidências suficientes, o AgroRAG pode se abster em vez de inventar uma resposta.

## Arquitetura

![Arquitetura do AgroRAG: processamento dos documentos, consulta e avaliação](docs/assets/architecture-pt.png)

A consulta usa o Core Engine para recuperar os cinco melhores trechos, gerar uma resposta com citações e validar a estrutura. Se a evidência não for suficiente, o modelo pode se abster. Citações inválidas são rejeitadas. O monitoramento registra latência, tokens, resultados e traces sem registrar automaticamente o texto das consultas.

## Experimentos

### 1. Processamento e recuperação

O acervo de PDFs foi convertido com Docling, preservando textos, tabelas, IDs de documentos e páginas. Foram implementadas três estratégias de chunking:

| Estratégia | Chunks |
|---|---:|
| Fixed | 369 |
| Hierarchical | 588 |
| Hybrid (escolhida) | 635 |

A versão híbrida selecionada usa até 512 tokens e sobreposição de 64. Os embeddings são gerados com `text-embedding-3-small` (1.536 dimensões); a busca combina similaridade cosseno e BM25.

### 2. Otimização do ranking

A avaliação foi feita no DEV (40 perguntas, 37 respondíveis). As métricas levam em conta a recuperação das evidências anotadas, e não apenas a presença de um documento relevante.

| Experimento | Configurações |
|---|---:|
| Weighted RRF: 11 pesos × 3 estratégias | 33 |
| MMR: 7 valores de λ × 2 pesos RRF | 14 |
| Cross-encoder: 3 profundidades × 2 pesos RRF | 6 |

Os sweeps de RRF e MMR reutilizaram candidatos previamente recuperados, sem novas chamadas à OpenAI ou ao Qdrant. O reranker `BAAI/bge-reranker-v2-m3` pontuou 2.000 pares únicos pergunta/trecho em uma Tesla T4.

| Configuração híbrida no DEV | Recall@5 | All evidence@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 (100% lexical) | 82,43% | 81,08% | 0,7523 |
| **RRF 30/70** | **83,78%** | **81,08%** | 0,7099 |
| RRF + MMR (λ = 0,8) | 81,08% | 78,38% | 0,7023 |
| RRF + reranker (top-20) | 81,08% | 78,38% | 0,7523 |

![Efeito dos valores de lambda no MMR](docs/assets/mmr-pt.png)

**Decisão:** priorizar cobertura de evidências e manter RRF 30/70. Algumas variantes do MMR empataram com o baseline; o cross-encoder melhorou MRR nessa configuração, mas reduziu recall e cobertura completa. Os dois ficaram desativados.

### 3. Geração e avaliação de respostas

O gerador `gpt-6-luna` responde exclusivamente a partir do contexto recuperado. As afirmações têm citações literais; o LLM Judge (`gpt-6.1-terra`) avalia correção, completude, fundamentação e abstenções.

No piloto de seis perguntas, top-5 passou em 5/6 e top-10 em 4/6, contando as abstenções corretas. O principal problema foi a abstenção evitável, mesmo com contexto suficiente. O prompt V2 passou a enfatizar a síntese de evidências complementares, mantendo as exigências de citações.

| Prompt V2 (40 perguntas DEV) | Top-5 | Top-10 |
|---|---:|---:|
| Validade estrutural | 97,5% | 92,5% |
| Abstenção | 15% | 15% |
| Tokens de entrada (total) | 94.858 | 173.322 |

Esses números medem estrutura e consumo, não qualidade semântica. A configuração congelada usa top-5. MLflow registra configurações, hashes dos dados, modelos e resultados para rastreabilidade.

## Resultado final — TEST

![Comparação no DEV e resultados no TEST](docs/assets/results-pt.png)

| Métrica | Resultado |
|---|---:|
| Aprovação estrita | **90% (18/20)** |
| Aprovação em perguntas respondíveis | 88,9% (16/18) |
| Abstenção correta nas não respondíveis | 100% (2/2) |
| Recall de evidências@5 | 94,44% |
| All evidence@5 | 94,44% |
| MRR@5 | 0,7083 |
| Validade estrutural | 95% |
| Latência média de retrieval | 19,94 ms |

O TEST foi reservado para a avaliação final de uma única configuração congelada. Dos dois casos que não passaram, um teve falha estrutural e outro falhou na qualidade da resposta. Foi registrado também um conflito entre referência e contexto.

**Limites:** o TEST tem só 20 perguntas e usa julgamento automático. A latência é apenas do retrieval com Qdrant local em memória, não da resposta completa. A validação de citações é estrutural, não prova de fundamentação semântica. A aplicação local passou em 157 testes automatizados de software, uma medida separada da qualidade do RAG.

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

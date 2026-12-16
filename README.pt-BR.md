# AgroRAG

Português · [English](README.md)

Assistente de pesquisa com IA para nutrição e manejo de pastagens de bovinos de corte no Brasil.

O AgroRAG responde a perguntas técnicas em português com base em documentos agropecuários. Em vez de depender apenas do conhecimento do modelo, ele busca evidências, cita as fontes e pode se abster quando os documentos não sustentam uma resposta.

## Como funciona

![Arquitetura do AgroRAG](docs/assets/architecture-pt.png)

- **Dados:** PDFs processados com Docling e organizados em 635 trechos pesquisáveis.
- **Recuperação:** busca vetorial com Qdrant e por palavras-chave com BM25.
- **Geração:** os cinco trechos mais relevantes são enviados ao modelo, que responde com citações.
- **Monitoramento:** latência, consumo de tokens e resultados das consultas acompanhados no Grafana.

## Experimentos

O objetivo principal foi encontrar a configuração de busca que melhor recuperasse as evidências necessárias para responder às perguntas.

| Experimento | O que foi testado |
|---|---|
| Chunking | Fixo, hierárquico e híbrido |
| Weighted RRF | 33 configurações |
| MMR | 14 configurações |
| Reranking | 6 configurações |
| Geração | Refinamento do prompt e top-5 vs. top-10 |

A configuração escolhida combina **30% de busca vetorial e 70% de busca por palavras-chave**. MMR e reranking ficaram de fora porque não aumentaram o recall de evidências nos testes realizados. O top-5 também consome menos contexto que o top-10.

## Resultados

![Experimentos de recuperação e resultados finais no TEST](docs/assets/results-pt.png)

| TEST final (20 perguntas) | Resultado |
|---|---:|
| Aprovação estrita | **90% (18/20)** |
| Recall de evidências@5 | **94,44%** |
| Validade estrutural | 95% |
| Abstenções corretas | 2/2 |

O benchmark utiliza 40 perguntas DEV para os experimentos e 20 perguntas TEST reservadas para a avaliação final com um LLM Judge. A amostra pequena limita a generalização. A busca levou em média 19,9 ms no benchmark local em memória, sem contar a geração.

Veja os [detalhes dos experimentos](docs/experiments-pt.md) para mais métricas e decisões.

## Tecnologias

**Dados e IA:** Python · Docling · OpenAI · BM25 · Qdrant  
**Aplicação:** FastAPI · HTML/CSS/JavaScript  
**Avaliação e monitoramento:** MLflow · OpenTelemetry · Prometheus · Tempo · Grafana

## Executar localmente

Requer dados de runtime exportados, uma coleção Qdrant preenchida, uv e a chave da OpenAI configurada no ambiente.

```bash
uv sync --locked
podman start agrorag-qdrant
uv run python -m agrorag.cli --check --root "$HOME/.local/share/agrorag/runtime-v1"
uv run uvicorn agrorag.web.app:create_web_app --factory --host 127.0.0.1 --port 8000
```

Abra a [interface web](http://localhost:8000) ou a [documentação da API](http://localhost:8000/docs).

- [Configuração do runtime e exportação dos dados](CORE_RUNTIME.md)
- [Configuração do monitoramento](OBSERVABILITY.md)

Protótipo de pesquisa para fins informativos, não substitui orientação veterinária individual.

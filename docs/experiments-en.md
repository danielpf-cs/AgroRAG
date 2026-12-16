# AgroRAG — Experiment details

[Back to README](../README.md)

## Experiments

### 1. Document processing and retrieval

PDFs were processed with Docling, retaining text, tables, document IDs and page references. Three chunking strategies were implemented:

| Strategy | Chunks |
|---|---:|
| Fixed | 369 |
| Hierarchical | 588 |
| Hybrid (selected) | 635 |

The selected hybrid configuration uses up to 512 tokens and 64-token overlap. It uses `text-embedding-3-small` (1,536 dimensions), cosine similarity and BM25.

### 2. Ranking optimization

Experiments used DEV (40 questions, 37 answerable). Retrieval metrics measure annotated evidence, not merely whether a relevant document appears.

| Experiment | Configurations |
|---|---:|
| Weighted RRF: 11 weights × 3 strategies | 33 |
| MMR: 7 λ values × 2 RRF weights | 14 |
| Cross-encoder: 3 depths × 2 RRF weights | 6 |

RRF and MMR sweeps reused previously retrieved candidates, with no new OpenAI or Qdrant calls. The `BAAI/bge-reranker-v2-m3` cross-encoder scored 2,000 unique question/chunk pairs on a Tesla T4.

| Hybrid configuration on DEV | Recall@5 | All evidence@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 (100% keyword) | 82.43% | 81.08% | 0.7523 |
| **RRF 30/70** | **83.78%** | **81.08%** | 0.7099 |
| RRF + MMR (λ = 0.8) | 81.08% | 78.38% | 0.7023 |
| RRF + reranker (top-20) | 81.08% | 78.38% | 0.7523 |

![Effect of lambda on MMR](assets/mmr-en.png)

**Decision:** prioritize evidence coverage and keep RRF 30/70. Some MMR settings tied the baseline. The cross-encoder improved MRR in this setting but lowered recall and full evidence coverage. Both were disabled.

### 3. Generation and answer evaluation

The `gpt-6-luna` generator answers from retrieved context only. Claims carry literal citations; an LLM judge (`gpt-6.1-terra`) assesses correctness, completeness, grounding and abstention.

In a six-question pilot, top-5 passed 5/6 and top-10 passed 4/6, including correct abstentions. The main issue was avoidable abstention despite sufficient context. Prompt V2 emphasized combining complementary evidence while retaining citation requirements.

| Prompt V2 (40 DEV questions) | Top-5 | Top-10 |
|---|---:|---:|
| Structural validity | 97.5% | 92.5% |
| Abstention | 15% | 15% |
| Total input tokens | 94,858 | 173,322 |

These are structure and usage measurements, not semantic quality scores. The frozen configuration uses top-5. MLflow tracks configurations, dataset hashes, models and results for traceability.

## Final results — TEST

![DEV retrieval comparison and held-out TEST results](assets/results-en.png)

| Metric | Result |
|---|---:|
| Strict pass rate | **90% (18/20)** |
| Pass rate on answerable questions | 88.9% (16/18) |
| Correct abstention on unanswerable questions | 100% (2/2) |
| Evidence recall@5 | 94.44% |
| All evidence@5 | 94.44% |
| MRR@5 | 0.7083 |
| Structural validity | 95% |
| Mean retrieval latency | 19.94 ms |

TEST was held out for the final evaluation of a single frozen configuration. Of the two non-passing cases, one failed structural validation and one failed answer quality. One benchmark/context conflict was also recorded.

**Limitations:** TEST contains only 20 questions and uses automated judging. Latency measures retrieval with local in-memory Qdrant, not end-to-end response time. Citation validation is structural, not proof of semantic grounding. The local application passed 157 automated software tests, a separate measure from RAG quality.


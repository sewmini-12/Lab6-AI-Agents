# From Naive RAG to Intelligent University Knowledge Retrieval

## Objective and methodology
Dense retrieval can miss exact module codes and academic terms. This extension
combines lexical BM25 and dense vector search, fuses their ranks with reciprocal
rank fusion (RRF, constant 60), then reranks up to 20 candidates with a cross-encoder.
The baseline uses only dense top-5 search. Both use identical 600-character chunks
with 100-character overlap, Qwen3 0.6B embeddings and Llama 3.2 3B generation.

## Proposed architecture
```mermaid
flowchart TD
    A[Multiple PDFs] --> B[Extract text and page metadata]
    B --> C[600-character chunks / 100 overlap]
    C --> D[Qwen embeddings / Chroma]
    C --> E[BM25 lexical index]
    Q[User question] --> D
    Q --> E
    D --> F[Reciprocal rank fusion]
    E --> F
    F --> G[Cross-encoder reranking / top 5]
    G --> H[Llama 3.2 / evidence-only prompt]
    H --> I[Answer plus source pages]
    D --> J[Baseline top 5]
    J --> H
```

## Evaluation dataset and measures
`make_demo.py` creates eight clearly fictional university PDFs and ten questions
with reference answers and supporting filenames. One question requires two
documents; one has no answer. These are teaching fixtures, not real university
policies or evidence of general retrieval performance.

Document Recall@5 = number of relevant source documents retrieved / number of
relevant documents. MRR@5 averages the reciprocal rank of the first relevant
chunk within the five returned chunks. Repeated source chunks do not increase
recall. Unanswerable questions are excluded from these two retrieval metrics.
The script measures retrieval-only and end-to-end latency after warm-up.
Its single-pass latency measurement is noisy; repeat runs for robust timing.

For answer correctness, score each generated answer 1 if fully supported and
correct, 0.5 if partially correct, or 0 if wrong/unsupported. Score the unknown
question's abstention separately as 1 or 0. Use identical rules and preferably
a reviewer unaware of the retrieval method. Average scores by method after
filling the CSV. This manual assessment is deliberately not replaced by a
misleading keyword-match accuracy score.

## Findings and limitations
Actual Ollama experiments have not been executed in the preparation environment.
No numerical gains or answer-quality improvements are claimed. Run `evaluate.py`
and discuss the resulting CSV/JSON before submitting empirical conclusions.
With such short documents, both methods may perform similarly. A larger held-out
set of real, permission-cleared handbooks is necessary for meaningful comparison.
Reranking adds model memory and inference latency. English-trained reranking may
not generalize to Sinhala/Tamil. Context instructions reduce but cannot guarantee
protection against prompt injection or hallucinations. Citations must be checked.
No OCR, authentication, durable conversation storage or production security is
implemented. The UI is a local learning prototype.

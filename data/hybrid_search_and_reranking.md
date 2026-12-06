# Hybrid Search and Reranking in RAG

## Why Vector Search Alone Can Miss Exact Matches
Dense vector embeddings excel at capturing semantic similarity and paraphrases, but they can occasionally rank conceptually related passages above a chunk that contains an **exact keyword, acronym, or function name**.
- **Lexical search (BM25):** Scores chunks based on exact term frequency and inverse document frequency. Fast and precise for exact terms, error codes, and proper nouns.
- **Dense semantic search:** Compares embedding vectors using cosine similarity or dot product to match meaning even when wording differs.

## Hybrid Retrieval and Rank Fusion
**Hybrid search** combines both lexical (BM25) and dense vector retrieval on the same query:
- Each retriever produces a ranked list of candidate chunks.
- A merging method such as **Reciprocal Rank Fusion (RRF)** combines the rankings without needing raw scores from different scales to match directly.
- This gives better recall across both exact-term lookups and conceptual questions.

## Two-Stage Retrieval with Reranking
In larger or noisier document collections, a two-stage pipeline improves precision:
1. **First stage (fast retrieval):** Quickly fetch a broader pool of candidate chunks (for example, top 15–30) using lightweight bi-encoder embeddings.
2. **Second stage (reranker):** A **cross-encoder reranker** reads the user query and each candidate chunk together, scoring relevance much more accurately than separate embeddings.
3. **Final selection:** Only the highest-scoring top $k$ chunks (for example, top 3–5) are passed into the LLM prompt.

## Practical Trade-offs for Local Projects
Adding BM25 or a reranker increases retrieval precision on large corpora, though for small local note collections (dozens of clean Markdown files), simple dense retrieval with well-structured chunks already delivers fast, low-overhead results without extra model downloads.
# Query Transformations and RAG Evaluation

## Improving Weak User Queries
Users rarely write queries that match the exact phrasing stored inside documents. Query transformation techniques rewrite or expand the user's input before searching the vector database:
- **Query rewriting:** Uses a lightweight prompt to turn a vague or conversational follow-up into a standalone, search-friendly question.
- **Multi-query retrieval:** Generates 2–3 alternative phrasings of the same question, retrieves chunks for each, and deduplicates the combined results to improve recall.
- **HyDE (Hypothetical Document Embeddings):** Prompts the LLM to draft a short hypothetical answer first, then embeds that draft to search for real chunks with similar structure and vocabulary.

## Evaluating a RAG Pipeline Separately
Debugging RAG works best when **retrieval** and **generation** are evaluated independently rather than guessing which step failed:
- **Retrieval metrics:**
  - **Recall@k:** Whether the ground-truth relevant chunk appears anywhere inside the top $k$ retrieved results.
  - **Precision@k / MRR (Mean Reciprocal Rank):** How many retrieved chunks are actually relevant, and how close to rank #1 the best match appears.
- **Generation metrics (the "RAG Triad"):**
  - **Context relevance:** Are the retrieved chunks genuinely useful for answering the question?
  - **Faithfulness (groundedness):** Is every claim in the generated answer supported by the retrieved context without hallucination?
  - **Answer relevance:** Does the final output directly and clearly answer what the user asked?

## Building a Simple Golden Test Set
Even a small set of 10–20 realistic test questions paired with the expected source files lets you verify immediately whether changing chunk size, overlap, $k$, or the local LLM improved or hurt system quality.
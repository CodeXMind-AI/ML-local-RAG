# Retrieval-Augmented Generation (RAG) and Vector Search

## Overview
Retrieval-Augmented Generation (RAG) combines information retrieval from an external knowledge base with text generation from a Large Language Model (LLM). Instead of relying solely on parameters memorized during training, the system retrieves relevant document passages for a user query and supplies them as context so the model can produce grounded answers.

## Document Chunking and Overlap
Raw notes and documents are split into smaller chunks before embedding so retrieval pinpoints relevant passages without exceeding embedding model token limits or bloating LLM context windows.

- **Chunk size trade-offs:** Very small chunks improve search precision on short facts but can lose surrounding definitions or conditions. Very large chunks preserve broader context but can dilute relevance and increase prompt latency.
- **Chunk overlap:** Repeating a small boundary window between adjacent chunks helps prevent definitions or multi-sentence explanations from getting cut cleanly in half across chunk splits.
- **Structure awareness:** Splitting along clean Markdown headings, sections, and paragraphs preserves semantic coherence better than blind splits in the middle of code blocks, tables, or sentences.

## Dense Embeddings and Vector Databases
An embedding model converts text into dense numerical vectors that capture semantic meaning in vector space.

- **Query and document alignment:** Both stored chunks and incoming user questions are embedded into the same vector space so semantically related text sits close together even when exact keywords differ.
- **Similarity and distance metrics:** Vector databases compare query vectors against stored chunk vectors (using metrics such as cosine similarity or distance) to rank the closest matches.
- **Persistence and metadata:** Local vector stores persist embeddings, text chunks, and metadata (such as source filename and chunk index) on disk so queries can retrieve relevant context quickly without re-indexing everything on every run.

## Top-K Retrieval and Grounded Generation
Retrieving the right context is only half of the pipeline; generation must use that context accurately.

- **Top-k selection:** Retrieving too few chunks risks missing needed facts, while retrieving too many noisy or irrelevant chunks can distract the model or increase hallucinations and latency.
- **Grounded prompting:** Constraining the model to answer using the retrieved context—and explicitly stating when information is missing rather than guessing—improves reliability.
- **Faithfulness vs. relevance:** Faithfulness measures whether the answer sticks to the retrieved context, whereas context and answer relevance measure whether the retrieved passages and final response actually address the user's question.
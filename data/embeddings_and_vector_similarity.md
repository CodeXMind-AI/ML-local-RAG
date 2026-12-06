# Embeddings and Vector Similarity

## What Embeddings Are
An **embedding** is a dense numerical vector (a list of floating-point numbers, such as 384 or 768 dimensions) that represents data—like a sentence, paragraph, code snippet, or image—in a continuous vector space.

Good embedding models place items with similar **semantic meaning** closer together in vector space than unrelated items, even when they do not share the exact same keywords. For example, *"how do we stop a model from memorizing training data?"* and *"overfitting prevention techniques"* can sit close together because their underlying meaning overlaps.

## Why Dense Vectors Beat Keyword Matching Alone
- **Lexical / keyword search (like BM25):** Matches exact words or stems. Great for exact terms, error codes, or specific names, but misses synonyms or paraphrased questions.
- **Dense semantic search:** Captures meaning and context, allowing a user's question to match relevant notes phrased differently.
- **Practical trade-off:** Embedding models add compute cost and depend on the domain their training data covers—a general sentence embedding model may behave differently on specialized code, math, or niche jargon than everyday technical prose.

## Similarity Metrics in Vector Space
Once texts are converted into vectors $u$ and $v$, vector databases compare how close they are:
- **Cosine similarity:** Measures the cosine of the angle between two vectors, focusing on **direction** (orientation) rather than vector magnitude. Often used when normalized embeddings represent semantic direction.
- **Euclidean distance ($L_2$):** Measures straight-line geometric distance between two points in vector space.
- **Dot product:** Computes $\sum_i u_i v_i$. Equivalent to cosine similarity when vectors are unit-normalized, and also reflects magnitude when unnormalized.

## Hardware and Deployment Considerations
Running embedding models on **CPU** (such as lightweight sentence-transformer models) is often a smart practical choice on laptops with limited GPU VRAM: it leaves GPU memory free for language model inference while still running fast enough for small-to-medium local document collections.
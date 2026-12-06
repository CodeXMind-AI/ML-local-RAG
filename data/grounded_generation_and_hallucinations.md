# Grounded Generation and Hallucinations

## What Hallucination Means in RAG
In a Retrieval-Augmented Generation (RAG) system, a **hallucination** occurs when the language model states facts, claims, or details that are **not supported by the retrieved context** (or invents information when the context does not contain the answer).

Even with retrieved chunks provided, a model can still hallucinate if:
- The retrieved chunks do not actually answer the question, so the model falls back on prior parametric memory or guesses.
- The prompt is vague about sticking strictly to the provided context.
- A smaller model tries to fill in missing steps smoothly rather than admitting the context is incomplete.

## Prompt Grounding and Clean Output Design
- **Context-first prompting:** Explicitly feeding the retrieved chunks to the LLM and instructing it to answer using those chunks helps keep responses factual and tied to your knowledge base.
- **Handling missing information:** Defining clear behavior when context lacks the answer reduces fabricated claims.
- **Clean presentation:** Stripping internal debug logs, chunk IDs, similarity scores, or raw metadata from final user output makes CLI tools and apps much easier to read and use.

## Model Size Trade-offs on Consumer Hardware
- **Smaller models (such as 3B parameters):** Require less memory, initialize more reliably on tight VRAM budgets (like 4 GB GPUs), and generate answers quickly. They work very well when retrieval already surfaces clear, relevant passages.
- **Larger models (such as 7B+ parameters):** Bring stronger reasoning and multi-step synthesis when more memory is available, though they demand more VRAM/RAM and can be slower or fail to load on constrained hardware.

## Honest Engineering Evaluation
A strong RAG project doesn't claim perfection—it tests real questions, checks whether answers match the source notes, and documents trade-offs like latency, memory footprint, and retrieval limits clearly.
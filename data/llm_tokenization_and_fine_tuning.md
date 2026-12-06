# LLM Tokenization, Fine-Tuning, and Quantization

## Tokenization and Context Windows
Large Language Models do not read raw characters or full words directly—they process sequences of **tokens** (subword units learned by algorithms like Byte-Pair Encoding / BPE or SentencePiece).
- Common words often map to a single token, while rare words, numbers, or code symbols split into multiple tokens.
- Every model has a maximum **context window** (measured in tokens) covering both the input prompt (instructions + retrieved RAG chunks + user question) and the generated output.

## Fine-Tuning vs. RAG
Both techniques adapt an LLM to specialized tasks, but they solve different problems:
- **RAG (Retrieval-Augmented Generation):** Keeps the model weights frozen and injects relevant external documents into the prompt at query time. Best when knowledge changes frequently, comes from private notes, or needs traceable grounding without retraining.
- **Fine-tuning (SFT / LoRA):** Updates model parameters on curated input-output examples to teach a specific response style, reasoning format, or domain behavior. Parameter-efficient methods like **LoRA (Low-Rank Adaptation)** train small adapter matrices instead of all model weights, making customization possible on consumer GPUs.
- **Using both together:** A model fine-tuned to follow strict formatting or citation rules can also be paired with RAG to ground its answers in up-to-date local documents.

## Quantization for Local Inference
Full-precision models (FP16 or FP32) require large amounts of GPU VRAM. **Quantization** reduces weight precision (for example, to 4-bit integers like Q4_K_M) with minimal loss in output quality.
- A 3B parameter model quantized to 4-bit takes roughly ~1.9–2.2 GB of memory, fitting comfortably inside a 4 GB VRAM GPU alongside runtime overhead.
- A 7B parameter model quantized to 4-bit typically requires ~4.5–5 GB, which can exceed 4 GB VRAM and trigger CPU offloading or CUDA memory errors.
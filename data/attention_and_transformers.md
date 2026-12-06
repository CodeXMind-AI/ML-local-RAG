# Attention Is All You Need — Transformer Notes 

## Core Idea
Transformers replace recurrence (RNNs/LSTMs) with self-attention mechanisms, allowing all tokens in a sequence to interact directly and be processed in parallel during training.

## Scaled Dot-Product Attention
- Inputs are projected into Queries (Q), Keys (K), and Values (V).
- Attention scores are computed via Q · K^T, scaled by 1 / sqrt(d_k) to prevent large dot products from pushing softmax into regions with tiny gradients, then passed through softmax and multiplied by V.

## Multi-Head Attention
- Runs multiple attention heads in parallel with lower-dimensional projections so the model can attend to different representation subspaces (such as syntax and long-range dependencies) simultaneously.

## Positional Encoding & Architecture
- Because self-attention is permutation-invariant, positional encodings add token position information.
- Standard Transformer blocks combine Multi-Head Attention, a feed-forward network (FFN), residual connections, and layer normalization.
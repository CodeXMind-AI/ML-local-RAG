# Transformer Architecture and Self-Attention Mechanics

## Scaled Dot-Product Attention
Given input token representations $X \in \mathbb{R}^{n \times d_{\text{model}}}$, linear projections create **Queries ($Q$)**, **Keys ($K$)**, and **Values ($V$)**:
$$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$
Attention computes relevance weights between every pair of tokens:
$$\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{Q K^\top}{\sqrt{d_k}} \right) V$$
- **Why divide by $\sqrt{d_k}$?** When $d_k$ is large, dot products $q \cdot k$ grow large in magnitude (variance scales with $d_k$), pushing softmax into regions with tiny gradients. Scaling by $\sqrt{d_k}$ restores unit variance and keeps gradients healthy.
- **Causal masking:** In autoregressive decoder Transformers, a lower-triangular mask sets future positions ($j > i$) to $-\infty$ before softmax so token $i$ cannot attend to future tokens.

## Multi-Head Attention (MHA)
Instead of a single attention map, Multi-Head Attention projects $Q, K, V$ into $h$ lower-dimensional subspaces ($d_k = d_{\text{model}} / h$) in parallel:
$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O$$
Different heads specialize in distinct relationships—such as local syntactic dependencies, coreference, or long-range semantic links—while keeping total compute comparable to single-head attention.

## Positional Representations
Self-attention is inherently **permutation-equivariant**—without position signals, shuffling tokens produces shuffled outputs with no sense of order:
- **Sinusoidal / Learned Absolute Embeddings:** Add position vectors directly to token embeddings at the input.
- **RoPE (Rotary Position Embeddings):** Rotates $Q$ and $K$ vectors by position-dependent angles so their dot product naturally encodes **relative token distance** $(m - n)$, generalizing better across sequence lengths.

## Transformer Block Structure: Pre-LN vs. Post-LN
Each Transformer layer combines Multi-Head Attention with a position-wise **Feed-Forward Network (FFN)** (often using GELU or SwiGLU gating):
- **Post-LN:** $x_{l+1} = \text{LayerNorm}(x_l + \text{Sublayer}(x_l))$—requires careful learning rate warmup because gradients pass through LayerNorm along the main path.
- **Pre-LN:** $x_{l+1} = x_l + \text{Sublayer}(\text{LayerNorm}(x_l))$—keeps the residual stream completely clean from input to output, making deep Transformers much easier to stabilize.
# State Space Models, Linear Attention, and Mixture of Experts

## Scaling Beyond Quadratic Self-Attention
Standard Transformer self-attention computes pairwise interactions across all $n$ tokens, incurring $\mathcal{O}(n^2)$ time and memory complexity during training and growing KV-cache memory linearly with sequence length during inference.

## Structured State Space Models (SSMs and Mamba)
State Space Models map a 1D input sequence $x(t)$ to output $y(t)$ through a continuous latent state $h(t) \in \mathbb{R}^N$:
$$h'(t) = A h(t) + B x(t), \quad y(t) = C h(t)$$
Discretized with step size $\Delta$ into recurrence $h_t = \bar{A} h_{t-1} + \bar{B} x_t$:
- **Dual computation modes:** SSMs can be computed as a global **1D convolution** in parallel during training, and as a constant-memory $\mathcal{O}(1)$-per-step **recurrence** during autoregressive inference—giving $\mathcal{O}(n)$ sequence scaling.
- **Selective SSMs (Mamba):** Classical LTI state spaces use fixed $(A, B, C)$ matrices independent of input content, limiting content-based filtering. Selective SSMs make $(\Delta, B, C)$ input-dependent functions of $x_t$, allowing the model to selectively retain key tokens in state $h_t$ and forget irrelevant tokens.

## Sparse Mixture of Experts (MoE)
Dense neural networks activate every parameter for every input token, coupling model capacity directly to per-token FLOPs. **Sparse Mixture of Experts** decouples total parameter count from active inference compute:
- **Gating Router and Experts:** A dense FFN layer is replaced by $E$ parallel expert FFNs $\{E_1, \dots, E_E\}$ and a lightweight router network $G(x) = \text{TopK}(\text{softmax}(x W_g), k)$ that routes each token only to the top $k$ experts (commonly $k = 1$ or $k = 2$):
  $$y = \sum_{i \in \text{TopK}} G(x)_i \, E_i(x)$$
- **Load Balancing and Auxiliary Loss:** Without regularization, routers tend to send most tokens to a few favored experts (**routing collapse**), leaving other experts untrained. An auxiliary **load-balancing loss** penalizes uneven token distribution across experts so capacity is utilized evenly.
# Deep Network Optimization: Initialization, Normalization, and Residual Connections

## Why Naive Deep Networks Fail to Train
Stacking dozens of plain layers causes two compounding issues:
1. **Signal degradation:** Forward activations either shrink toward zero or blow up exponentially across layers.
2. **Gradient degradation:** During backpropagation, multiplying Jacobians across $L$ layers causes gradients to vanish exponentially (freezing early layers) or explode.

## Principled Weight Initialization
Weight variance must match layer width so activation variance stays roughly constant across depth:
- **Xavier / Glorot Initialization:** Sets $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$, derived for symmetric linear/tanh activations.
- **He / Kaiming Initialization:** Sets $\text{Var}(W) = \frac{2}{n_{\text{in}}}$, accounting for ReLU zeroing out half of the pre-activations on average.

## Normalization Layers
Normalization stabilizes internal activation distributions and smooths the optimization landscape:
- **Batch Normalization (BatchNorm):** Normalizes each feature channel across the **mini-batch** ($N, H, W$), then applies learnable scale $\gamma$ and shift $\beta$. Works well in CNNs with moderate/large batch sizes, but degrades when batch sizes are tiny and requires running statistics at inference.
- **Layer Normalization (LayerNorm):** Normalizes across all features **within each individual token or sample**, completely independent of batch size and identical between training and inference. Standard in Transformers.
- **RMSNorm (Root Mean Square Normalization):** Simplifies LayerNorm by normalizing only by the root-mean-square magnitude without subtracting the mean, lowering compute overhead in modern LLMs.

## Residual Connections (ResNets)
Introduced to solve the **degradation problem** (where deeper plain networks achieve higher training error than shallower ones), a residual block learns a residual mapping $F(x)$ added directly to the identity shortcut:
$$y = F(x) + x$$
- During backpropagation, the gradient flows directly through the identity path:
  $$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \left( \frac{\partial F(x)}{\partial x} + I \right)$$
  Even if $\frac{\partial F}{\partial x}$ becomes very small, the $+ I$ term preserves an unobstructed gradient highway all the way back to early layers.
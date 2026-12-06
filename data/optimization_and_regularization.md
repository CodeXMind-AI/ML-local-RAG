# Optimization and Regularization

## How Gradient-Based Optimization Works
Training neural networks and many differentiable models involves minimizing a loss function $\mathcal{L}(\theta)$ with respect to parameters $\theta$.

- **Gradient descent:** Moves parameters in the opposite direction of the gradient $\nabla_\theta \mathcal{L}$:
  $$\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$$
  where $\eta$ is the **learning rate**.
- **Full-batch vs. mini-batch vs. stochastic:** Full-batch uses the entire dataset per update (slow and memory-heavy for large datasets); stochastic uses one sample at a time (very noisy); **mini-batch** uses small batches (for example, 16, 32, or 64 examples) to balance hardware throughput, memory limits, and gradient noise.

## Learning Rate and Common Optimizers
- **Learning rate ($\eta$):** Arguably the most sensitive training hyperparameter. Too high causes loss to oscillate or diverge; too low makes progress painfully slow or gets stuck in poor plateaus. Learning rate schedules (such as warmup and decay) often help stabilize convergence.
- **Momentum:** Accumulates a moving average of past gradients to smooth out oscillations along steep directions and build speed along consistent directions.
- **Adam:** Combines momentum (first moment estimate of gradients) with adaptive per-parameter scaling based on squared gradients (second moment estimate). Widely used as a strong default optimizer in deep learning, though weight decay is typically decoupled (**AdamW**) in modern training.

## Regularization Techniques
Regularization reduces overfitting so models generalize better:
- **Weight decay (L2 regularization):** Adds a penalty proportional to squared weight magnitudes ($\lambda \|\theta\|_2^2$), encouraging smaller, smoother weights rather than extreme values.
- **Dropout:** Randomly sets a fraction of activations to zero during training passes, preventing co-adaptation so neurons cannot rely on a single partner.
- **Early stopping:** Monitors validation loss during training and stops (or keeps the best checkpoint) once validation performance stops improving while training loss keeps dropping.
- **Data augmentation:** Creates realistic variations of training inputs (such as crops, flips, or phrasing variations where valid) to expand effective data diversity without collecting brand-new samples.
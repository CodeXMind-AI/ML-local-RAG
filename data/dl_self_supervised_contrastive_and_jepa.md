# Self-Supervised Learning: Contrastive, Masked, and Predictive Architectures

## Core Principle of Self-Supervised Learning (SSL)
Self-supervised learning learns general-purpose representations from unlabeled data by constructing **pretext tasks** where parts of the input predict other parts or transformed views of the same input, eliminating human annotation bottlenecks.

## Joint-Embedding Contrastive Learning
Given an input $x$, two stochastic augmentations (views) $x_1, x_2$ are passed through an encoder $f_\theta$ and projection head $g_\phi$ to produce embeddings $z_1, z_2$:
- **InfoNCE Loss:** Pulls positive pairs $(z_i, z_i^+)$ together while pushing negative pairs $(z_i, z_j^-)$ apart in hyperspherical embedding space:
  $$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(z_i, z_i^+) / \tau)}{\exp(\text{sim}(z_i, z_i^+) / \tau) + \sum_{k} \exp(\text{sim}(z_i, z_k^-) / \tau)}$$
  where $\tau$ is a temperature hyperparameter controlling penalty sharpness on hard negatives.
- **Preventing Dimensional Collapse:** Without negative pairs or structural asymmetry, encoders can trivially output a constant vector for all inputs (**representation collapse**). Non-contrastive methods prevent collapse using asymmetric predictor heads and stop-gradients (SimSiam, BYOL), self-distillation with centering/sharpening (DINO), or explicit variance-invariance-covariance regularization (VICReg).

## Masked Modeling vs. Joint-Embedding Predictive Architectures (JEPA)
- **Masked Autoencoders / Masked Language Models (MAE, BERT):** Reconstruct masked pixels or tokens directly in **input space**. Reconstructing raw pixels forces the model to spend capacity on unpredictable high-frequency noise details.
- **JEPA (Joint-Embedding Predictive Architecture):** Masks target blocks in an input and predicts the **abstract latent representation** of the masked target block from the context block's representation using an EMA target encoder—focusing capacity on semantic structure while ignoring unpredictable low-level noise.
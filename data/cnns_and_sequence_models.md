# Convolutional and Sequence Neural Networks

## Why Specialized Architectures Exist
Standard fully connected (feedforward) layers treat every input feature independently through a dense weight matrix. While flexible, dense layers do not naturally exploit **spatial structure** in images or **sequential order** in time series and text without huge parameter counts.

## Convolutional Neural Networks (CNNs)
CNNs are designed primarily for grid-like data such as 2D images:
- **Convolutional layers & filters (kernels):** Small learnable filters slide across the input to detect local patterns—early layers often pick up edges or simple textures, while deeper layers combine them into parts and objects.
- **Parameter sharing & local receptive fields:** Because the same filter is applied across spatial positions and only looks at a local patch at a time, CNNs use far fewer parameters than fully connected layers on images and gain translation-friendly behavior.
- **Pooling layers:** Downsample feature maps (such as max pooling or average pooling) to reduce spatial resolution, lower computation, and summarize local activations.

## Sequence Models: RNNs, LSTMs, and Attention
Sequential data—like sentences, audio, or sensor readings—depends on order and context across time steps:
- **Recurrent Neural Networks (RNNs):** Process sequences step by step while passing a **hidden state** forward as a form of short-term memory. However, standard RNNs struggle with long-range dependencies because gradients can vanish or explode across many time steps.
- **LSTMs and GRUs:** Gated recurrent architectures (Long Short-Term Memory and Gated Recurrent Units) add gating mechanisms to control what information to keep, update, or forget, improving retention over longer sequences than basic RNNs.
- **Self-Attention and Transformers:** Instead of stepping strictly one token at a time through a single recurrent state, self-attention lets tokens directly weigh relationships with other relevant tokens across the sequence, enabling parallelization and strong long-range context modeling.

## Choosing the Right Architecture
- **Tabular data:** Gradient-boosted trees or simple MLPs are often strong starting points.
- **Images:** CNNs (and vision backbones) remain foundational and compute-efficient.
- **Text and sequence tasks:** Transformer / attention-based architectures dominate modern NLP, while sequence models help build intuition for why order and context matter.

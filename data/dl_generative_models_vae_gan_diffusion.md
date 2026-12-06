# Deep Generative Models: Autoencoders, VAEs, GANs, and Diffusion

## Latent Representations and Autoencoders
A standard **Autoencoder** compresses input $x$ into a lower-dimensional latent code $z = f_{\text{enc}}(x)$ and reconstructs $\hat{x} = g_{\text{dec}}(z)$ by minimizing reconstruction error $\|x - \hat{x}\|^2$. However, standard autoencoders can leave gaps in latent space, making random latent sampling produce unrealistic outputs.

## Variational Autoencoders (VAEs)
VAEs turn latent encoding into probabilistic inference by mapping each input $x$ to a **Gaussian distribution** $\mathcal{N}(\mu(x), \sigma^2(x))$ rather than a single point:
- **Reparameterization trick:** Samples $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$ so gradients can backpropagate smoothly through stochastic sampling.
- **ELBO (Evidence Lower Bound) Objective:**
  $$\mathcal{L}_{\text{VAE}} = \mathbb{E}_{q(z|x)}[\log p(x \mid z)] - D_{\text{KL}}\big(q(z \mid x) \,\|\, \mathcal{N}(0, I)\big)$$
  Balances accurate reconstruction with a KL penalty that keeps the latent space smooth, continuous, and structured around a standard normal prior.

## Generative Adversarial Networks (GANs)
GANs train two networks in a minimax game:
- **Generator ($G$):** Maps random noise $z \sim p(z)$ to synthetic samples $G(z)$ trying to match real data.
- **Discriminator ($D$):** Classifies whether a sample came from the real dataset or from $G(z)$.
$$\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))]$$
- GANs produce sharp images quickly in a single forward pass, but suffer from **training instability**, vanishing generator gradients when $D$ becomes too strong, and **mode collapse** (where $G$ generates only a few narrow sample types).

## Diffusion Models
Diffusion models generate high-fidelity data through two Markov processes:
1. **Forward process:** Gradually adds small amounts of Gaussian noise over $T$ steps until data $x_0$ becomes pure isotropic noise $x_T \sim \mathcal{N}(0, I)$.
2. **Reverse denoising process:** A neural network (commonly a U-Net or Diffusion Transformer) learns to predict the added noise $\epsilon_\theta(x_t, t)$ at each timestep $t$ by minimizing:
   $$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon}\left[ \|\epsilon - \epsilon_\theta(\sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon, \, t)\|^2 \right]$$
Diffusion models avoid adversarial instability and cover diverse data modes reliably, at the trade-off of requiring multiple iterative denoising steps during generation.
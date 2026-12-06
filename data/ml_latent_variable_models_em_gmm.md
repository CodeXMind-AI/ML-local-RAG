# Latent Variable Models, Gaussian Mixture Models, and the EM Algorithm

## Latent Variables and Marginal Likelihood
Many real-world distributions are easier to model by introducing unobserved (**latent**) discrete or continuous variables $z$ alongside observed variables $x$:
$$p(x \mid \theta) = \sum_{z} p(x, z \mid \theta) \quad \text{or} \quad \int p(x, z \mid \theta)\, dz$$
Directly maximizing the log-likelihood $\log p(X \mid \theta) = \sum_{i=1}^N \log \sum_{z_i} p(x_i, z_i \mid \theta)$ is intractable in closed form because the logarithm sits **outside** the summation over latent states.

## Gaussian Mixture Models (GMMs)
A GMM models complex continuous densities as a weighted sum of $K$ multivariate Gaussian components:
$$p(x \mid \theta) = \sum_{k=1}^K \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k), \quad \text{with } \pi_k \ge 0, \; \sum_{k=1}^K \pi_k = 1$$
Unlike hard **K-Means** (which assigns each point strictly to one spherical cluster), a GMM performs **soft probabilistic clustering**, modeling elliptical cluster shapes via full covariance matrices $\Sigma_k$ and computing posterior cluster responsibilities $\gamma(z_{ik}) = P(z_i = k \mid x_i)$.

## The Expectation–Maximization (EM) Algorithm
EM iteratively maximizes a tight lower bound (ELBO) on the incomplete-data log-likelihood by alternating between two steps until convergence:
1. **E-Step (Expectation):** Holding current parameters $\theta^{(t)}$ fixed, compute the posterior distribution over latent variables $q(z_i) = P(z_i \mid x_i, \theta^{(t)})$ (for GMMs, the cluster responsibilities $\gamma(z_{ik})$) and form the expected complete-data log-likelihood:
   $$Q(\theta \mid \theta^{(t)}) = \mathbb{E}_{Z \mid X, \theta^{(t)}}[\log P(X, Z \mid \theta)]$$
2. **M-Step (Maximization):** Update parameters by maximizing the expected complete-data log-likelihood, where the logarithm now sits **inside** the sum:
   $$\theta^{(t+1)} = \arg\max_\theta Q(\theta \mid \theta^{(t)})$$

## Convergence Properties and Singularities
- Every EM iteration is mathematically guaranteed never to decrease the observed data log-likelihood: $\log p(X \mid \theta^{(t+1)}) \ge \log p(X \mid \theta^{(t)})$.
- Because mixture likelihoods are non-convex, EM converges to a **local optimum** dependent on initialization (commonly seeded with K-Means++).
- In unconstrained maximum-likelihood GMMs, if a single Gaussian component collapses onto one data point with $\Sigma_k \to 0$, its density spikes to $+\infty$ (**covariance singularity**), prevented in practice by covariance regularization or Bayesian priors.
# Probabilistic Machine Learning, MLE, MAP, and Naive Bayes

## Generative vs. Discriminative Classifiers
- **Discriminative models** (logistic regression, SVMs, standard neural classifiers) directly model the conditional boundary $P(y \mid x)$ or a decision function $f(x)$.
- **Generative models** (Naive Bayes, Gaussian Discriminant Analysis) model the joint distribution $P(x, y) = P(x \mid y)P(y)$, learning how each class generates features and applying **Bayes' Theorem** at inference:
  $$P(y \mid x) = \frac{P(x \mid y) P(y)}{P(x)}$$

## Parameter Estimation: MLE vs. MAP
- **Maximum Likelihood Estimation (MLE):** Chooses parameters $\theta$ that maximize the probability of observing the training data:
  $$\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^N \log P(x_i, y_i \mid \theta)$$
  On small datasets, MLE can overfit extreme sample counts (for example, assigning zero probability to an unseen feature).
- **Maximum A Posteriori (MAP):** Incorporates a prior distribution $P(\theta)$ over parameters:
  $$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \left[ \sum_{i=1}^N \log P(x_i, y_i \mid \theta) + \log P(\theta) \right]$$
  - A **Gaussian prior** on weights mathematically corresponds to **$L_2$ (Ridge) regularization**.
  - A **Laplace prior** on weights mathematically corresponds to **$L_1$ (Lasso) regularization**.

## Naive Bayes Classifiers
Naive Bayes applies Bayes' Theorem with the **conditional independence assumption**: given the class label $y$, all input features $x_1, \dots, x_d$ are assumed independent:
$$P(x_1, \dots, x_d \mid y) = \prod_{j=1}^d P(x_j \mid y)$$
- **Variants:**
  - **Gaussian Naive Bayes:** Assumes continuous features follow class-specific normal distributions $\mathcal{N}(\mu_{y,j}, \sigma_{y,j}^2)$.
  - **Multinomial / Bernoulli Naive Bayes:** Models discrete word counts or binary feature presence, widely used as fast text baselines.
- **Laplace smoothing:** Adds a small pseudo-count $\alpha$ to frequency estimates so a single zero-probability feature does not wipe out the entire product.
- Even when feature independence is violated in reality, Naive Bayes often ranks class probabilities accurately and trains in a single linear pass over the data.
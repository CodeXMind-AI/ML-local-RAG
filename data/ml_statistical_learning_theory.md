# Statistical Learning Theory and Generalization Bounds

## Empirical Risk vs. Expected Risk
In supervised learning, data points $(x, y)$ are drawn i.i.d. from an unknown joint distribution $\mathcal{D}$. Given a hypothesis $h \in \mathcal{H}$ and loss function $\ell(h(x), y)$:
- **Expected (True) Risk:** $R(h) = \mathbb{E}_{(x, y) \sim \mathcal{D}}[\ell(h(x), y)]$ — the true generalization error across the entire data distribution.
- **Empirical Risk:** $\hat{R}_N(h) = \frac{1}{N} \sum_{i=1}^N \ell(h(x_i), y_i)$ — the average error measured on a finite training sample of size $N$.

**Empirical Risk Minimization (ERM)** selects $\hat{h} = \arg\min_{h \in \mathcal{H}} \hat{R}_N(h)$. Because $\hat{R}_N(h)$ is only a finite-sample estimate, ERM over an overly rich hypothesis class $\mathcal{H}$ risks fitting sample noise rather than minimizing $R(h)$.

## Decomposition of Generalization Error
The excess error of a learned hypothesis $\hat{h}$ relative to the Bayes-optimal predictor $h^*$ decomposes into three sources:
1. **Approximation Error:** $\inf_{h \in \mathcal{H}} R(h) - R(h^*)$ — error caused by restricting $\mathcal{H}$ so it cannot represent the true target function (structural bias).
2. **Estimation Error:** $R(\hat{h}_{\mathcal{H}}^*) - \inf_{h \in \mathcal{H}} R(h)$ — error caused by learning from finite samples $N$ instead of the infinite distribution (variance).
3. **Optimization Error:** $R(\hat{h}) - R(\hat{h}_{\mathcal{H}}^*)$ — error caused when an optimizer stops short of the true empirical minimizer.

## VC Dimension and Rademacher Complexity
- **Shattering and VC Dimension:** A hypothesis class $\mathcal{H}$ *shatters* a set of $m$ points if it can realize all $2^m$ binary labelings of those points. The **Vapnik–Chervonenkis (VC) dimension** $\text{VC}(\mathcal{H})$ is the largest integer $m$ such that there exists at least one set of $m$ points shattered by $\mathcal{H}$. For a linear classifier in $\mathbb{R}^d$ with bias, $\text{VC}(\mathcal{H}) = d + 1$.
- **Generalization bound via VC dimension:** With probability at least $1 - \delta$, for all $h \in \mathcal{H}$:
  $$R(h) \le \hat{R}_N(h) + \mathcal{O}\left(\sqrt{\frac{\text{VC}(\mathcal{H}) \log(N / \text{VC}(\mathcal{H})) + \log(1/\delta)}{N}}\right)$$
- **Rademacher Complexity:** Unlike VC dimension (which is worst-case over distributions), Rademacher complexity measures how well $\mathcal{H}$ can correlate with random $\pm 1$ noise labels on the *actual* data distribution, giving tighter, data-dependent generalization bounds.

## Modern Deep Learning and Double Descent
Classical bias-variance theory predicts a U-shaped test error curve as model capacity grows. In overparameterized deep neural networks (where parameters exceed sample count $N$), test error often exhibits **double descent**: error rises near the **interpolation threshold** (where the model barely fits training data with zero error) and then decreases again as parameter count grows further, driven by the **implicit bias** of gradient descent toward minimum-norm, smooth interpolating solutions.
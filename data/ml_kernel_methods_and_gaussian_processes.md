# Kernel Methods, RKHS, and Gaussian Processes

## Feature Maps and Positive Definite Kernels
Linear algorithms rely on data only through inner products $\langle x, x' \rangle$. A **kernel function** $K: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ computes an inner product in a potentially infinite-dimensional Reproducing Kernel Hilbert Space (**RKHS**) $\mathcal{H}_K$ without explicitly forming the feature map $\phi(x)$:
$$K(x, x') = \langle \phi(x), \phi(x') \rangle_{\mathcal{H}_K}$$
By **Mercer's Theorem**, a symmetric function $K(x, x')$ is a valid positive definite kernel iff for every finite set of inputs $\{x_1, \dots, x_N\}$, the **Gram matrix** $G_{ij} = K(x_i, x_j)$ is positive semidefinite ($G \succeq 0$).

## Common Kernels and Inductive Biases
- **Linear Kernel:** $K(x, x') = x^\top x'$ — models linear hyperplanes in input space.
- **Polynomial Kernel:** $K(x, x') = (x^\top x' + c)^d$ — implicitly captures all feature interaction monomials up to degree $d$.
- **Radial Basis Function (RBF / Gaussian) Kernel:** $K(x, x') = \exp\left(-\frac{\|x - x'\|_2^2}{2\ell^2}\right)$ — corresponds to an infinite-dimensional feature space; the **length-scale** $\ell$ controls smoothness (small $\ell$ yields sharp, local variations; large $\ell$ yields smooth global functions).

## The Representer Theorem
For regularized empirical risk minimization over an RKHS:
$$\min_{f \in \mathcal{H}_K} \sum_{i=1}^N \ell(y_i, f(x_i)) + \lambda \|f\|_{\mathcal{H}_K}^2$$
the **Representer Theorem** proves that any minimizer admits a finite representation purely as a linear combination of kernel evaluations centered at the training points:
$$f^*(x) = \sum_{i=1}^N \alpha_i K(x_i, x)$$
This reduces an infinite-dimensional functional optimization problem into a finite $N$-dimensional optimization over coefficients $\alpha \in \mathbb{R}^N$.

## Gaussian Processes (GPs)
A **Gaussian Process** places a non-parametric Bayesian prior directly over functions, $f(x) \sim \mathcal{GP}(m(x), K(x, x'))$, defined so that any finite collection of function values $[f(x_1), \dots, f(x_N)]^\top$ follows a multivariate Gaussian distribution.
- Given noisy observations $y = f(X) + \epsilon$ with $\epsilon \sim \mathcal{N}(0, \sigma_n^2 I)$, conditioning on training data yields an exact closed-form Gaussian posterior predictive distribution at test points $X_*$:
  $$\mu_* = K(X_*, X)\big[K(X, X) + \sigma_n^2 I\big]^{-1} y$$
  $$\Sigma_* = K(X_*, X_*) - K(X_*, X)\big[K(X, X) + \sigma_n^2 I\big]^{-1} K(X, X_*)$$
- Unlike standard point-estimate models, GPs provide calibrated **epistemic uncertainty** estimates that widen naturally in regions far from training data, at the cost of $\mathcal{O}(N^3)$ matrix inversion complexity.
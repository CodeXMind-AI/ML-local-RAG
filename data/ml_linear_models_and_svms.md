# Linear Models, Logistic Regression, and Support Vector Machines

## Linear Regression and Least Squares
Linear regression models a continuous target $y$ as an affine combination of input features $x \in \mathbb{R}^d$:
$$\hat{y} = w^\top x + b$$
Training minimizes the **Mean Squared Error (MSE)** objective:
$$\mathcal{L}(w, b) = \frac{1}{N} \sum_{i=1}^N (y_i - (w^\top x_i + b))^2$$
- **Closed-form solution (Normal Equation):** $w = (X^\top X)^{-1} X^\top y$ finds the exact global minimum when $X^\top X$ is invertible and $d$ is small enough to invert cleanly.
- **Gradient descent:** Preferred when feature dimensionality $d$ or sample count $N$ is large.
- **Regularized linear models:**
  - **Ridge ($L_2$):** Adds $\lambda \|w\|_2^2$, shrinking weights smoothly toward zero and stabilizing correlated (collinear) features.
  - **Lasso ($L_1$):** Adds $\lambda \|w\|_1$, driving weak feature weights to exact zero for automatic feature selection.
  - **Elastic Net:** Combines both $L_1$ and $L_2$ penalties when features are both high-dimensional and correlated.

## Logistic Regression and Probabilistic Classification
Despite its name, **logistic regression** is a binary linear classifier. It passes a linear score $z = w^\top x + b$ through the **sigmoid** function to model class probability:
$$P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$
- **Log-Loss (Binary Cross-Entropy):** Derived from **Maximum Likelihood Estimation (MLE)** under a Bernoulli distribution:
  $$\mathcal{L}(w, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \right]$$
- Because binary cross-entropy is **convex** with respect to $(w, b)$, gradient-based optimization converges to a global minimum without local-minima traps.
- **Multiclass extension (Softmax Regression):** Uses class weight vectors $w_k$ and outputs $P(y = k \mid x) = \frac{e^{z_k}}{\sum_j e^{z_j}}$ trained with categorical cross-entropy.

## Support Vector Machines (SVMs) and Kernels
An SVM finds the separating hyperplane $w^\top x + b = 0$ that **maximizes the geometric margin** $\frac{2}{\|w\|_2}$ between classes.
- **Hard vs. soft margin:** Real datasets are rarely perfectly linearly separable. Soft-margin SVMs introduce slack variables $\xi_i \ge 0$ and a penalty hyperparameter $C$ using **hinge loss**:
  $$\mathcal{L} = \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^N \max(0, 1 - y_i(w^\top x_i + b))$$
  Larger $C$ penalizes margin violations more strictly (lower bias, higher variance); smaller $C$ allows a wider margin with more tolerance for noisy points.
- **Support vectors:** Only training points lying on or inside the margin boundary determine the final hyperplane; distant points have zero influence.
- **The Kernel Trick:** Replaces dot products $x_i^\top x_j$ with a kernel function $K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$—such as **RBF (Gaussian)** or **Polynomial** kernels—allowing SVMs to learn non-linear decision boundaries in high-dimensional feature spaces without explicitly computing $\phi(x)$.
# Convex Optimization, Lagrange Duality, and KKT Conditions

## Convex Sets and Convex Functions
Optimization problems in classical ML (linear/ridge regression, logistic regression, SVMs) are formulated as convex programs where every local minimum is guaranteed to be a **global minimum**:
- **Convex set $C$:** For any $x, y \in C$ and $\theta \in [0, 1]$, the line segment $\theta x + (1 - \theta) y \in C$.
- **Convex function $f$:** Defined on a convex domain such that:
  $$f(\theta x + (1 - \theta) y) \le \theta f(x) + (1 - \theta) f(y)$$
- **First-order condition:** If $f$ is differentiable, $f$ is convex iff $f(y) \ge f(x) + \nabla f(x)^\top (y - x)$ (the first-order Taylor approximation is a global underestimator).
- **Second-order condition:** If $f$ is twice differentiable, $f$ is convex iff its **Hessian matrix** $\nabla^2 f(x) \succeq 0$ (positive semidefinite) everywhere. If $\nabla^2 f(x) \succeq \mu I$ with $\mu > 0$, $f$ is **$\mu$-strongly convex**, guaranteeing a unique global minimizer and linear (exponential) convergence for gradient descent.

## Constrained Optimization and Lagrange Duality
Consider minimizing $f(x)$ subject to inequality constraints $g_i(x) \le 0$ and equality constraints $h_j(x) = 0$. The **Lagrangian** incorporates constraints using multipliers $\alpha_i \ge 0$ and $\nu_j \in \mathbb{R}$:
$$\mathcal{L}(x, \alpha, \nu) = f(x) + \sum_i \alpha_i g_i(x) + \sum_j \nu_j h_j(x)$$
- **Lagrange Dual Function:** $g(\alpha, \nu) = \inf_x \mathcal{L}(x, \alpha, \nu)$, which is always concave even when $f$ is non-convex, and provides a lower bound $g(\alpha, \nu) \le p^*$ on the primal optimal value $p^*$.
- **Strong Duality and Slater's Condition:** When the primal problem is convex and strictly feasible (Slater's condition holds), the duality gap vanishes ($d^* = p^*$), allowing an SVM to be solved in its dual formulation purely via inner products $x_i^\top x_j$.

## Karush–Kuhn–Tucker (KKT) Conditions
When strong duality holds, optimal primal variables $x^*$ and dual variables $(\alpha^*, \nu^*)$ satisfy:
1. **Stationarity:** $\nabla_x \mathcal{L}(x^*, \alpha^*, \nu^*) = 0$
2. **Primal feasibility:** $g_i(x^*) \le 0$ and $h_j(x^*) = 0$
3. **Dual feasibility:** $\alpha_i^* \ge 0$
4. **Complementary slackness:** $\alpha_i^* g_i(x^*) = 0$ for all $i$.

Complementary slackness explains **sparsity in SVMs**: whenever a training point lies strictly outside the margin ($g_i(x^*) < 0$), its dual multiplier $\alpha_i^*$ must be exactly $0$; only points on the margin boundary ($g_i(x^*) = 0$) can have $\alpha_i^* > 0$ and act as **support vectors**.
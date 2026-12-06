# Information Theory in ML, Decision Trees, and Ensembles

## Entropy, Cross-Entropy, and KL Divergence
Information theory provides the mathematical foundation for tree splitting rules and neural network loss functions:
- **Shannon Entropy ($H(P)$):** Measures average uncertainty or disorder in a probability distribution $P$:
  $$H(P) = -\sum_k P(k) \log_2 P(k)$$
  Entropy is $0$ when an outcome is certain and maximized when all classes are equally likely.
- **Cross-Entropy ($H(P, Q)$):** Measures the expected number of bits needed to encode events from true distribution $P$ using predicted distribution $Q$:
  $$H(P, Q) = -\sum_k P(k) \log Q(k)$$
- **Kullback-Leibler (KL) Divergence:** Measures how one probability distribution $Q$ diverges from a reference distribution $P$:
  $$D_{\text{KL}}(P \,\|\, Q) = \sum_k P(k) \log \frac{P(k)}{Q(k)} = H(P, Q) - H(P)$$
  Since $H(P)$ is fixed with respect to model parameters, minimizing cross-entropy loss directly minimizes KL divergence between the true label distribution and the model's predictions.

## Decision Tree Splitting Mechanics
Decision trees recursively partition feature space into axis-aligned rectangles:
- **Information Gain (ID3 / C4.5):** Measures reduction in entropy before and after splitting dataset $S$ on feature threshold $t$:
  $$\text{IG}(S, t) = H(S) - \left( \frac{|S_L|}{|S|} H(S_L) + \frac{|S_R|}{|S|} H(S_R) \right)$$
- **Gini Impurity (CART):** $G(S) = 1 - \sum_k p_k^2$, measuring the probability of misclassifying a randomly chosen label if assigned according to node class frequencies.
- **Pre-pruning vs. Post-pruning:** Unconstrained trees grow until leaves are pure and severely overfit. Regularization controls tree depth (`max_depth`), minimum leaf samples (`min_samples_leaf`), or cost-complexity pruning ($\mathcal{L}(T) + \alpha |T|$).

## Gradient Boosted Decision Trees (GBDT)
Unlike **Random Forests** (which average deep, independent trees trained on bootstrap samples to cut variance), **Gradient Boosting** builds an additive ensemble $F_M(x) = \sum_{m=1}^M \nu \, h_m(x)$ sequentially:
- At step $m$, tree $h_m(x)$ is fit to the **negative gradient (pseudo-residuals)** of the loss function with respect to current predictions:
  $$r_{im} = -\left[ \frac{\partial \mathcal{L}(y_i, F(x_i))}{\partial F(x_i)} \right]_{F = F_{m-1}}$$
- Second-order boosters (such as XGBoost) use both first derivatives (gradients $g_i$) and second derivatives (Hessians $h_i$) via Taylor expansion to compute optimal leaf weights and split gains analytically.
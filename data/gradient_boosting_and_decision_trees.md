# Decision Trees and Gradient Boosting

## How Decision Trees Work
A **decision tree** splits data step by step using simple feature threshold rules (for example, $\text{feature}_1 > 0.5$) to partition the input space into regions with purer target values.
- **Splitting criteria:** Classification trees typically pick splits that maximize information gain or minimize **Gini impurity / entropy**, while regression trees minimize variance (squared error) within child nodes.
- **Strengths:** Easy to interpret, handles mixed numerical and categorical features naturally, and captures non-linear interactions without manual feature scaling.
- **Weakness:** A single unconstrained tree easily **overfits** training data by memorizing tiny, noisy pockets of examples.

## Bagging vs. Boosting Ensembles
Combining multiple weak or base trees fixes single-tree instability in two classic ways:
- **Bagging (e.g., Random Forests):** Trains many deep trees independently on random bootstrap samples of the data and random subsets of features, then averages their predictions (or takes a majority vote). Primarily reduces **variance** (overfitting).
- **Boosting (e.g., Gradient Boosted Decision Trees):** Trains shallow trees **sequentially**, where each new tree focuses on correcting the residual errors (gradients) made by the ensemble so far. Primarily reduces **bias** while building strong predictive accuracy.

## Why Gradient Boosting Dominates Tabular Data
Modern gradient boosting libraries (such as XGBoost, LightGBM, and CatBoost) remain the go-to choice for structured tabular datasets because they combine strong accuracy, fast training on CPU, built-in regularization (tree depth limits, learning rate shrinkage, subsampling), and natural handling of missing values.
# Supervised and Unsupervised Machine Learning

## Core Distinction
Machine learning systems learn patterns from data rather than relying solely on hard-coded rules:
- **Supervised learning:** Trains on labeled examples $(x, y)$ where the desired output $y$ is known. The goal is to learn a mapping from inputs to outputs that generalizes to unseen examples.
- **Unsupervised learning:** Works on unlabeled data $x$ to discover hidden structure, groupings, lower-dimensional representations, or anomalies without a target label.

## Common Supervised Tasks and Models
- **Regression:** Predicts a continuous numerical value (for example, predicting energy demand or house prices). Linear regression models a linear relationship between features and target, while regularized variants (Ridge/L2, Lasso/L1) help control weight size and feature sparsity.
- **Classification:** Predicts a discrete class or probability distribution (for example, spam filtering or intent routing). Common approaches include logistic regression, decision trees, random forests, gradient-boosted trees, and support vector machines.
- **Tree-based models vs. linear models:** Decision trees and ensembles capture non-linear feature interactions and thresholds naturally on tabular data, whereas linear models are fast, interpretable, and strong baselines when relationships are roughly linear or high-dimensional with proper scaling.

## Common Unsupervised Tasks and Models
- **Clustering:** Groups similar data points together so items in the same cluster are more alike than items in other clusters (for example, k-means or hierarchical clustering). Choosing the number of clusters depends on domain goals and cluster separation rather than a single magic formula.
- **Dimensionality reduction:** Compresses high-dimensional feature spaces into fewer dimensions while preserving key structure (for example, Principal Component Analysis / PCA). Useful for visualization, reducing noise, and speeding up downstream models.
- **Anomaly detection:** Identifies rare or unusual observations that deviate strongly from normal patterns, often used in fraud screening, system monitoring, or data cleaning.

## Practical Engineering Takeaways
- **Data quality beats model complexity:** Noisy labels, data leakage, or unrepresentative samples will hurt a complex model just as much as a simple one.
- **Start with a simple baseline:** A clean linear model or simple tree baseline gives a fast benchmark to verify your data pipeline and evaluation metrics before moving to heavier models.
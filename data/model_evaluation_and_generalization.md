# Model Evaluation and Generalization

## Why Generalization Matters
A model's real job is not memorizing the training set—it is performing reliably on **new, unseen data** from the real world. Generalization is the gap between training behavior and real-world performance.

## Overfitting, Underfitting, and the Bias-Variance Tradeoff
- **Underfitting (high bias):** The model is too simple, under-trained, or missing informative features, so it performs poorly on both training and test data.
- **Overfitting (high variance):** The model fits training examples—including noise and quirks—too closely, scoring high on training data but dropping sharply on unseen data.
- **Bias-variance tradeoff:** Increasing model flexibility often lowers bias (less underfitting) but can raise variance (more overfitting). Finding the right balance depends on dataset size, noise level, and regularization.

## Train, Validation, and Test Splits
- **Training set:** Used to fit model parameters (weights, splits, coefficients).
- **Validation set:** Used to compare models, tune hyperparameters, and make design decisions without peeking at the final test set.
- **Test set:** Kept strictly separate until final evaluation to get an honest estimate of generalization.
- **Cross-validation:** Splits data into multiple folds (such as $k$-fold cross-validation) to use data efficiently and check stability across splits when datasets are small or medium-sized.
- **Data leakage:** Happens when information from the validation/test set or future outcomes leaks into training features or preprocessing (for example, fitting a scaler on all data before splitting). Leakage creates artificially high scores that fail in production.

## Key Evaluation Metrics
- **Regression metrics:**
  - **MAE (Mean Absolute Error):** Average absolute error in the original units; intuitive and less sensitive to extreme outliers than squared error.
  - **MSE / RMSE:** Penalizes larger errors more heavily because errors are squared before averaging.
- **Classification metrics:**
  - **Accuracy:** Fraction of all predictions that are correct. Can be misleading on imbalanced classes (for example, if 95% of items belong to Class A, predicting Class A every time gives 95% accuracy).
  - **Precision:** Among predicted positives, what fraction are actually positive ($\frac{TP}{TP + FP}$). Important when false positives are costly.
  - **Recall:** Among actual positives, what fraction did the model catch ($\frac{TP}{TP + FN}$). Important when missing a positive case (false negative) is costly.
  - **F1-score:** Harmonic mean of precision and recall, useful when balancing both under class imbalance.
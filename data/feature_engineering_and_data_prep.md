# Feature Engineering and Data Preprocessing

## Why Data Preparation Matters
Before any model learns a single weight or decision boundary, raw data must be cleaned and represented in a form the algorithm can use effectively. Better features often improve model accuracy more than switching to a larger model.

## Handling Missing Values and Outliers
- **Missing values:** Datasets frequently contain empty or corrupted entries. Common strategies include removing rows/columns when missingness is small and random, imputing numerical values with the median or mean (computed strictly on the training split), or adding an explicit missingness indicator flag when the absence itself carries signal.
- **Outliers:** Extreme values can distort means, standard deviations, and squared-error losses. Depending on whether an outlier is a measurement error or a genuine rare event, engineers may cap values (winsorizing), apply log transformations, or choose robust models like tree ensembles.

## Scaling and Encoding Features
- **Feature scaling:** Distance-based models (k-NN, SVMs) and gradient-based models (linear models, neural networks) converge much faster and fairer when numerical features share similar scales:
  - **Standardization (Z-score):** Centers features to mean $0$ and standard deviation $1$.
  - **Min-Max normalization:** Rescales values into a fixed range such as $[0, 1]$.
  - *Note:* Tree-based models (decision trees, random forests, gradient boosting) split on thresholds and are generally invariant to monotonic feature scaling.
- **Encoding categorical variables:**
  - **One-hot encoding:** Creates binary indicator columns for categories without imposing an artificial numerical order.
  - **Ordinal encoding:** Maps ordered categories (such as low, medium, high) to integers while preserving order.

## Feature Creation and Selection
- **Feature creation:** Combining domain knowledge with existing columns—such as ratios, differences, date/time components, or interaction terms—gives simpler models direct access to useful signals.
- **Preventing data leakage:** All preprocessing statistics (scalers, imputers, encoders) must be fit **only on the training set** and then applied to validation and test sets.
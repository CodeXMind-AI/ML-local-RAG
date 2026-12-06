# Neural Networks and Backpropagation

## 1. Core Idea of a Neural Network
A neural network learns patterns from data by passing information through layers of connected units (neurons):
- **Input layer:** Takes the raw or processed features ($x$) of a sample.
- **Hidden layers:** Transform those features step by step so the network can capture increasingly useful representations.
- **Output layer:** Produces the final prediction—such as a continuous number for regression, class scores/probabilities for classification, or a binary decision.

Inside a layer, each unit computes a weighted sum of its inputs plus a bias, then passes that result through an activation function:
$$z = Wx + b$$
$$a = \sigma(z)$$
where $W$ holds the weights, $b$ holds the biases, and $\sigma(\cdot)$ is an activation function.

## 2. Why Nonlinear Activations Are Necessary
If every layer in a network only applied a linear transformation ($W_2(W_1 x)$), stacking multiple layers would still collapse into a single linear operation ($W_{\text{eff}} x$). That would restrict the model to straight lines or flat decision boundaries.

Nonlinear activation functions let neural networks model curved, complex relationships in data:
- **ReLU ($\max(0, z)$):** Simple and fast; keeps positive signals flowing cleanly, though a neuron can stop updating ("dying ReLU") if its inputs keep pushing $z \le 0$.
- **Leaky ReLU / GELU:** Useful variations that avoid hard cutoffs—Leaky ReLU allows a small slope for negative values, and GELU provides smooth non-linearity widely used in modern architectures like Transformers.
- **Sigmoid / Tanh:** Squash values into $(0, 1)$ or $(-1, 1)$. They have clear bounds, but gradients become very small when values are far from zero, which can slow learning in deep layers.

## 3. Loss Functions and Measuring Error
Training starts with a **forward pass**: data goes from input to output to produce a prediction $\hat{y}$. A **loss function** $\mathcal{L}(\hat{y}, y)$ then measures how wrong that prediction is compared to the true target $y$:
- **Mean Squared Error (MSE):** Penalizes squared differences between predicted and actual continuous values; sensitive to large errors/outliers.
- **Cross-Entropy Loss:** Measures how well predicted class probabilities match the true class label in classification tasks.

## 4. Backpropagation and Gradient Descent
Once the loss is computed, the model needs to know how changing each weight or bias affects that error.

- **Backpropagation:** Uses the **chain rule of calculus** to propagate error signals backward from the output layer through earlier layers efficiently, reusing intermediate values rather than recomputing everything from scratch.
- **Gradients:** Tell us how sensitive the loss is to each parameter—both the direction to move to reduce loss and how steep the slope is.
- **Gradient Descent:** Updates each parameter in the direction opposite to its gradient:
  $$W \leftarrow W - \eta \nabla_W \mathcal{L}$$
  where $\eta$ (the **learning rate**) controls the step size. If $\eta$ is too small, training is slow; if too large, updates can overshoot and become unstable.
- **Mini-batches and Optimizers:** Instead of using the entire dataset for every single step, mini-batch training updates on small subsets for practical speed and noisy, helpful generalization. Optimizers like **Adam** adjust effective step sizes using running estimates of gradients and squared gradients.

## 5. Practical Training Pitfalls
- **Vanishing and exploding gradients:** Across many layers, multiplying small derivatives can shrink gradients toward zero (slowing early layers), while multiplying large ones can cause unstable jumps. Good weight initialization, normalization layers (such as LayerNorm or BatchNorm), residual connections, and gradient clipping help stabilize training.
- **Overfitting vs. underfitting:** Underfitting means the model is too simple or under-trained to capture the underlying pattern; overfitting means it memorizes training details and noise instead of generalizing to new data. Regularization methods like weight decay, dropout, and early stopping help prevent overfitting.
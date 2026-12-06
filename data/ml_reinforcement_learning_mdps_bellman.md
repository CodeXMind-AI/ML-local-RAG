# Reinforcement Learning: MDPs, Bellman Equations, and Policy Gradients

## Markov Decision Processes (MDPs)
Reinforcement learning formalizes sequential decision-making as an MDP tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:
- **States $\mathcal{S}$ and Actions $\mathcal{A}$:** Environment configurations and available agent choices.
- **Transition dynamics $P(s' \mid s, a)$:** Markovian state transition probabilities depending only on the current state and action.
- **Reward function $R(s, a, s')$ and Discount factor $\gamma \in [0, 1)$:** Scalar feedback signal and discounting of future rewards to ensure finite returns and prioritize nearer rewards.

The agent's objective is to find a policy $\pi(a \mid s)$ maximizing expected discounted return $G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}$.

## Value Functions and Bellman Equations
- **State-Value Function:** $V^\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$
- **Action-Value Function:** $Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a]$
- **Bellman Expectation Equation:** Decomposes value recursively into immediate reward plus discounted successor value:
  $$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\big[R(s, a, s') + \gamma V^\pi(s')\big]$$
- **Bellman Optimality Equation:** Characterizes the optimal value function $V^*(s) = \max_\pi V^\pi(s)$:
  $$Q^*(s, a) = \mathbb{E}_{s'}\big[R(s, a, s') + \gamma \max_{a'} Q^*(s', a')\big]$$

## Value-Based vs. Policy-Based Learning
- **Temporal-Difference (TD) and Q-Learning:** Estimates values by **bootstrapping** from current value estimates without knowing transition dynamics $P$. Off-policy **Q-Learning** updates toward the greedy target $r + \gamma \max_{a'} Q(s', a')$, while **Deep Q-Networks (DQN)** stabilize neural function approximation using **experience replay** and slowly updated **target networks**.
- **Policy Gradient Theorem (REINFORCE & Actor-Critic):** Parameterizes $\pi_\theta(a \mid s)$ directly and ascends the gradient of expected return:
  $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, A^\pi(s_t, a_t) \right]$$
  where the **Advantage function** $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ acts as a variance-reducing baseline measuring how much better action $a$ is compared to the average action in state $s$.
- **Proximal Policy Optimization (PPO):** Constrains policy updates via a clipped probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ so single gradient steps do not collapse policy performance.
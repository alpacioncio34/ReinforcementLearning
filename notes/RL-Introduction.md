# 1. Markov Decision Processes
A mathematical framework for making decisions under uncertainty. An agent chooses actions in an environment, and the results depend partly on its control and partly on chance. The aim is to maximize the expected return (the discounted sum of rewards).

## Agent and environment
Agent: what we control directly.

Environment: what we can't control directly, only influence through the agent's actions.

Loop: the agent sees a state, takes an action, and the environment gives back a reward and the next state.

### The interaction forms a trajectory:

s₀, a₀, r₀, s₁, a₁, r₁, s₂, a₂, r₂, …

## Markov property

The next state (and reward) depends only on the current state and action, not on the earlier history.

P(sₜ₊₁ | sₜ, aₜ) = P(sₜ₊₁ | s₀, a₀, …, sₜ, aₜ)

So the state must contain everything relevant for the decision.

## Policy (π)

The agent's rule for choosing actions: state → action. It's usually stochastic:

π(a | s) = probability of taking action a in state s

## Return (G)

The total discounted reward from time t onwards:

Gₜ = rₜ + γrₜ₊₁ + γ²rₜ₊₂ + γ³rₜ₊₃ + …

It can be computed backwards: Gₜ = rₜ + γGₜ₊₁

## Discount factor (γ)

0 ≤ γ ≤ 1. It sets how much the future matters.

γ near 0: short-sighted, only immediate rewards count.
γ near 1: far-sighted.
γ < 1 also keeps the sum finite in tasks that never end (with bounded rewards).

Example: rewards 1, 1, 1 with γ = 0.9 give G₀ = 1 + 0.9 + 0.81 = 2.71

# Goal

Find the policy π* that maximizes the expected return.

## Example: simple car
MDP element	| In the code
State	sensor distances
Actions	left, straight, right
Reward	returned by env.step()
Policy	the neural network
Return	the G loop, γ = 0.97

Note: three distances don't describe the car's position completely, so this state is only approximately Markov.


# 2. Grid example + Monte Carlo

A grid where the agent must learn the path to the target.

. . . G      G = target
. # . .      # = wall
S . . .      S = start

- Key concepts
- Exploration/exploitation tradeoff
- Temporal difference
- Credit assignment problem
- World models
- Sample efficiency
- Defining the problem
- State: (x, y) coordinates
- Actions: move in one of four directions (0/1/2/3)
- Reward: 0 on reaching the target, -1 otherwise, so shorter paths are better

## World models

A world model is the agent's knowledge of how the environment responds to its actions:

p(s', r | s, a)

This is the probability of reaching state s' with reward r, after taking action a in state s. Methods that learn without it are called model-free.

## Value functions

They estimate the expected return when following policy π.

- State value: V(s) = E[G | s], how good it is to be in s
- Action value: Q(s, a) = E[G | s, a], how good it is to take a in s

### Improving the policy
1. Policy gradient without a value function
2. Policy gradient with a value function as baseline (reduces variance)
3. Action-value (Q) function only: pick the action with the highest Q

The second is often very effective, but the best choice depends on the problem. We focus on the third.

## Evaluation

Good evaluation leads to good improvement. Q starts out inaccurate, so we improve it over time.

Monte Carlo: play a whole episode, compute each return G, then update:

Q(s, a) ← Q(s, a) + α [G − Q(s, a)]

α is the learning rate.

Trajectory example (γ = 1): three moves reach the target, with rewards -1, -1, 0. The returns are G₀ = -2, G₁ = -1, G₂ = 0.

## Exploration vs. exploitation

With ε-greedy, the agent takes a random action with probability ε, and otherwise the action with the highest Q. ε usually decreases over time.

Policy gradient methods don't need ε, because they already sample from π(a | s).

Limitations of Monte Carlo: it must wait for the episode to end, and returns have high variance. Temporal difference addresses this.

# 3. Temporal difference



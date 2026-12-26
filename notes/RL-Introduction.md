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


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
The example will be a grid where you need to learn the path to the end

**TODO: ADD IMAGE AND FORMULAS**

## Key concepts
- Exploration/exploitation tradeoff
- temporal difference
- the credit assignment problem
- world models
- sample efficiency

## Define the problem
We need to define:

1. State: x,y coords

2. Action: Move in each one of the possible directions: 0/1/2/3

3. Reward: 0 if target cell, -1 otherwise:  We want to reach the target as fast as possible

## World models
We as humans, understand the grid and how moving through it affects the agent and the reward, if the agent also understands this, then we say it has a **world model**.

**math formula: p(s',|s,a) TODO: explain**

### Value functions

**TODO**

### Improving policy
Once we have our value functions, we can improve our policy, there are 3 main methods.

1. Policy gradient method: Not using a value function baseline

2. Policy gradient method with value function: Accounts for variance

3. Just use action-value (Q) function

The second one tends to be the most powerfull out of the 3.

## Evaluation
How to develop good value functions. good evaluation -> good improvement.

'We will be focusing on the action-value function method for improving policy'.

The point for evaluations is that we do not start with a good formed action-value function, we must develop one and improve it overtime

**TODO: Explain trajectory example**

## Exploration vs exloitation
In our example, it is maintained by the variable epsilon (pick randomly epsilon % of the time, it gradually decreases overtime).

When at the beggining our policy and value functions are random, we have a lot of exploration, but if we only focused on making the reward the smallest possible we would end up with an action with a 100% probability, that is 
why we add that randomness in order to explore new probabilities.

This does not affect policy gradient methods, since they natively adjust probabilities, there is some randomness. (Monter carlo: repeated randomness).

Now we are going to look at the limitations this method has, and how can we improve it.

# 3. Temporal difference



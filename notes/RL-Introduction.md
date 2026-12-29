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
Temporal difference (TD) learning updates its estimates after every step, using its own guess about what comes next, instead of waiting for the episode to end.

Monte Carlo waits for the real return G. TD replaces it with an estimate: the reward just received plus the value of the next state.

V(s) ← V(s) + α [ r + γV(s') − V(s) ]

r + γV(s') is the TD target.
The bracket is the TD error: how surprised you were.

Using your own estimate to update another estimate is called bootstrapping. It usually has less variance than Monte Carlo, but more bias.

## Credit assignment problem
Figuring out the impact of an individual action, within a sequenceof many actions

### The three methods

All of them learn Q(s, a) with the same update:

Q(s, a) ← Q(s, a) + α [ target − Q(s, a) ]

They differ only in the target, meaning how they value the next state s':

Method	Target	In words	Type
SARSA	r + γ Q(s', a')	the action you will actually take	on-policy
Expected SARSA	r + γ Σ π(a'|s') Q(s', a')	the average over your policy	usually on-policy
Q-learning	r + γ max Q(s', a')	the best action	off-policy

SARSA is named after what it uses: s, a, r, s', a'.

On-policy means learning the value of the policy you're following, exploration included. Off-policy means learning about one policy (the greedy one) while behaving with another (ε-greedy).

Same step, three results

Take Q(s, a) = 0, r = −1, α = 0.5, γ = 1 and ε = 0.2. In s', there are two actions: Q(right) = −2 and Q(left) = −4.

Method	Value used for s'	Target	New Q(s, a)
SARSA (it happens to explore left)	−4	−5	−2.5
Expected SARSA	0.9(−2) + 0.1(−4) = −2.2	−3.2	−1.6
Q-learning	−2	−3	−1.5

Monte carlo and these 3 methods differ in the sample efficiency (number of samples needed to become good at a task).

#### Order in efficiency (Not guaranteed)

1. Q- Learning (takes advantage of TD and off-policy learning)
2. Expected SARSA
3. SARSA
4. Monte carlo (It does not take advantage of temporal difference)

### Q-Learning
Develop a function Q to approximate Q* by updating:

Q(st,at) -> rt + γ max Q(st+1, a)

Equation that describes what Q* is actually supposed to be:

Q*(st,at) = E[rt + γ max Q(st+1, a)]

Remember, enviroment is random (many possible next states/rewards): No access to the world model.

Even though we do not have access to the world model, the samples we collect will average out according to it.

#### Bellman equation
the value of an action = the reward now + the discounted value of the best you can do next.

##### Bellman optimally equation
Q*(sₜ, aₜ) = E[ rₜ + γ maxₐ Q*(sₜ₊₁, a) ]

- Q*: the true action values if you act optimally
- rₜ: the reward now
- γ maxₐ Q*(sₜ₊₁, a): the best you can get from the next state
- E: an average, because the environment is random

It's recursive: you don't need the whole future, only one step plus the value of where you land. Q-learning repeatedly nudges Q towards this equation.

# 4. Deep Q Networks
Now that we have understood the fundamentals, its time to skip the simple examples and plug in neural networks, that will help us to achieve success in much more complex scenarios.

Main benefits:

- Discrete states -> Contiuous states

- Discrete actions -> Continuous actions

NN can allow for an infinite continuous range of states and actions

Deep Q Networks (DQN), only allows us for continuous states, not actions.

#### Why?
Because we are focusing on 3.Action-value function only policy improvement, if we wanted to have both we would need to use policy gradient methods.

## DQN
Here we swap out the table for a neural network, that takes in states and actions and outputs and evaluation, then modifies the network using backpropagation and gradient descent

### Small twist
You take an input s (state) and evaluate for all actions simultaneously.

'see rocker_landing for example of DQN'.

# 5. Policy gradients

So far (Q-learning, DQN) we learned values and derived the policy from them. Now we learn the policy itself, π_θ(a|s), a network with parameters θ that outputs a probability distribution over actions. Actions that did better become more likely, and worse ones less likely. This also handles continuous actions, for example by outputting the mean and standard deviation of a Gaussian.

## The objective

Value methods move an estimate towards a target. A policy has no target action, so we define a performance objective and maximise it with gradient ascent:

J(θ) = E[ G₀ ], following π_θ

## Policy gradient theorem

∇J(θ) ∝ E[ ∇ log π_θ(a|s) · Q^π(s, a) ]

Direction that makes the action more likely × how good the action was. We don't need to differentiate the environment, so no world model is needed.

- REINFORCE: use the return Gₜ in place of Q (my car).
- Baseline: replace Q with the advantage A = Q − V, "how much better than usual". This reduces variance.
- Actor-critic: the actor is the policy, and the critic learns V.
- Generalized advantage estimation (GAE)

TD error: δₜ = rₜ + γV(sₜ₊₁) − V(sₜ)

Aₜ = δₜ + (γλ) δₜ₊₁ + (γλ)² δₜ₊₂ + …

λ = 0: one-step TD (low variance, more bias)
λ = 1: Monte Carlo return minus V (high variance, less bias)
## TRPO and PPO

They are still policy gradient methods, but optimise a modified (surrogate) objective to avoid updates that change the policy too much:

- TRPO: limits the change with a KL-divergence constraint.
- PPO: clips the probability ratio between the new and old policy. It's simpler.

Both are commonly used with GAE.





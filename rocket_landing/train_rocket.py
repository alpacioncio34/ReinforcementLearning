from collections import defaultdict
import gymnasium as gym
import numpy as np
from tqdm import tqdm

LEARNING_RATE = 0.1
EPISODES = 1000

class RocketAgent:
    def __init__(self,
                env: gym.Env,
                lr: float,
                initial_epsilon:float,
                epsilon_decay:float,
                final_epsilon:float,
                discount_factor:float = 0.8):
        
        """Initialize a Q-Learning agent.

        Args:
            env: The training environment
            learning_rate: How quickly to update Q-values (0-1)
            initial_epsilon: Starting exploration rate (usually 1.0)
            epsilon_decay: How much to reduce epsilon each episode
            final_epsilon: Minimum exploration rate (usually 0.1)
            discount_factor: How much to value future rewards (0-1)
        """
        self.env = env


        # Q-table: maps (state, action) to expected reward
        # defaultdict automatically creates entries with zeros for new states
        self.q_values = defaultdict(lambda: np.zeros(env.action_space.n))

        self.lr = lr
        self.discount_factor = discount_factor  # How much we care about future rewards

        # Exploration parameters
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        # Track learning progress
        self.training_error = []

    def get_action(self, obs: tuple[int,int,bool]) -> int:
        """Choose an action using epsilon-greedy strategy.

        Returns:
            action: 0 (stand) or 1 (hit)
        """
        # With probability epsilon: explore (random action)
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        # With probability (1-epsilon): exploit (best known action)
        else:
            return int(np.argmax(self.q_values[obs]))

    def update(self,
               obs: tuple[int,int,bool],
               action:int,
               reward: int,
               terminated:bool,
               next_obs: tuple[int,int,bool]):
        """Update Q-value based on experience.

        This is the heart of Q-learning: learn from (state, action, reward, next_state)
        """
        # What's the best we could do from the next state?
        # (Zero if episode terminated - no future rewards possible)
        future_q_value = (not terminated) * np.max(self.q_values[next_obs])

        # What should the Q-value be? (Bellman equation)
        target = reward + self.discount_factor*future_q_value

        # How wrong was our current estimate
        temporal_difference = target - self.q_values[obs][action]

        # Update our estimate in the direction of the error
        # LR controls how big the steps are
        self.q_values[obs][action] = (
            self.q_values[obs][action] + self.lr*temporal_difference
        )

        # Track learning progress
        self.training_error.append(temporal_difference)

    def decay_epsilon(self):
        '''Reduce exploration rate after each episode'''
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)

class Trainer:
    def __init__(self):
        pass

    def train_agent():
        '''Parameters of this function are stored as HYPERPARAMETERS'''
        lr = LEARNING_RATE
        n_episodes = EPISODES
        start_epsilon = 1.0  # Start with 100% random actions
        epsilon_decay = start_epsilon/ (n_episodes / 2) # Reduce exploration over time
        final_epsilon = 0.1 # Always keep some exploration

        # Create agent and enviroment
        env = gym.make("LunarLander-v3", render_mode="human")

        agent = RocketAgent(
            env=env,
            lr = lr,
            initial_epsilon=start_epsilon,
            epsilon_decay=epsilon_decay,
            final_epsilon=final_epsilon,
            discount_factor=0.8
        )

        for episode in tqdm(range(n_episodes)):

            obs,info = env.reset()
            done  = False
            while not done:
                # Agent chooses action
                action = agent.get_action(obs)

                # Take action and observe result
                next_obs, reward, terminated, truncated, info = env.step(action)

                # Learn from this experience
                agent.update(obs,action,reward,terminated,next_obs)

                # Move to next state
                done = terminated or truncated
                obs = next_obs

            # Reduce exploration rate
            agent.decay_epsilon()


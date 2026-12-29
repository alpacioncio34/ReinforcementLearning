from collections import defaultdict
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

LEARNING_RATE = 0.001
EPISODES = 2000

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


        # DQN: One output per action
        self.q_net = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 4))
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr)
    
        self.lr = lr
        self.discount_factor = discount_factor  # How much we care about future rewards

        # Exploration parameters
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        # Track learning progress
        self.training_error = []

    def get_action(self, obs: tuple[float,float,float,float,int,float,bool,bool]) -> int:
        """Choose an action using epsilon-greedy strategy.

        Returns:
            action: 0 (stand) or 1 (hit)
        """
        # With probability epsilon: explore (random action)
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        # With probability (1-epsilon): exploit (best known action)
        else:
            with torch.no_grad():
                return self.q_net(torch.from_numpy(obs)).argmax().item()

    def update(self,
               obs: tuple[float,float,float,float,int,float,bool,bool],
               action:int,
               reward: int,
               terminated:bool,
               next_obs: tuple[float,float,float,float,int,float,bool,bool]):
        """Update Q-value based on experience.

        This is the heart of Q-learning: learn from (state, action, reward, next_state)
        """
        # What's the best we could do from the next state?
        # (Zero if episode terminated - no future rewards possible)
        with torch.no_grad():
            future = 0.0 if terminated else self.q_net(torch.from_numpy(next_obs)).max().item()

        target = torch.tensor(reward + self.discount_factor * future, dtype=torch.float32)
        q_pred = self.q_net(torch.from_numpy(obs))[action]
        td_error = target - q_pred

        self.optimizer.zero_grad()
        (td_error ** 2).backward()
        self.optimizer.step()

        self.training_error.append(td_error.item())

    def decay_epsilon(self):
        '''Reduce exploration rate after each episode'''
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)

class Trainer:
    def __init__(self):
        pass

    def train_agent(self):
        '''Parameters of this function are stored as HYPERPARAMETERS'''
        lr = LEARNING_RATE
        n_episodes = EPISODES
        start_epsilon = 1.0  # Start with 100% random actions
        epsilon_decay = start_epsilon/ (n_episodes / 2) # Reduce exploration over time
        final_epsilon = 0.1 # Always keep some exploration

        # Create agent and enviroment
        env = gym.make("LunarLander-v3")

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

                vy = next_obs[3]
                in_air = not(next_obs[6] or next_obs[7])

                train_reward = reward
                if in_air and vy < -0.05:
                    train_reward -=10

                # Learn from this experience
                agent.update(obs,action,train_reward,terminated,next_obs)

                # Move to next state
                done = terminated or truncated
                obs = next_obs

            # Reduce exploration rate
            agent.decay_epsilon()

        env.close()

        self.play_first()

        self.play_last(agent)

    def play_first(self):
        # Initialise the environment
        env = gym.make("LunarLander-v3", render_mode="human")

        # Reset the environment to generate the first observation
        observation, info = env.reset(seed=42)
        for _ in range(500):
            # this is where you would insert your policy
            action = env.action_space.sample()

            # step (transition) through the environment with the action
            # receiving the next observation, reward and if the episode has terminated or truncated
            observation, reward, terminated, truncated, info = env.step(action)

            # If the episode has ended then we can reset to start a new episode
            if terminated or truncated:
                observation, info = env.reset()

        env.close()

    def play_last(self,agent):
        # Initialise the environment
        env = gym.make("LunarLander-v3", render_mode="human")

        # Reset the environment to generate the first observation
        observation, info = env.reset(seed=42)
        for _ in range(1000):
            # this is where you would insert your policy
            action = agent.get_action(observation)

            # step (transition) through the environment with the action
            # receiving the next observation, reward and if the episode has terminated or truncated
            observation, reward, terminated, truncated, info = env.step(action)

            # If the episode has ended then we can reset to start a new episode
            if terminated or truncated:
                observation, info = env.reset()

        env.close()

if __name__ == "__main__":
    trainer = Trainer()

    trainer.train_agent()


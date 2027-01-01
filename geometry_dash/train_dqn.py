"""Train a Deep Q Network to play Geometry Dash from the perception state.

    python train_dqn.py            train, or continue the last training
    python train_dqn.py --play     play with the trained model, without learning

The game cannot wait, so the network only learns between attempts, while the
level restarts. Ctrl+C saves the model and stops.
"""
import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gd_env import HOLD, RELEASE, STATE_SIZE, GeometryDashEnv

EPISODES = 3000
LEARNING_RATE = 5e-4
DISCOUNT_FACTOR = 0.98  # at 30 steps per second, it looks about 2 seconds ahead
BATCH_SIZE = 128
MEMORY_SIZE = 100_000
LEARNING_STARTS = 1000  # steps in memory before learning
MAX_UPDATES = 200  # after one attempt, so that the next one is not missed
TARGET_SYNC = 500  # updates between copies to the target network
INITIAL_EPSILON, FINAL_EPSILON = 1.0, 0.02
EPSILON_STEPS = 40_000  # steps to go from the initial to the final epsilon
RANDOM_HOLD = 0.1  # holding half of the time would be jumping non-stop
SAVE_EVERY = 10  # episodes

MODEL_FILE = Path(__file__).with_name("model.pt")
LOG_FILE = Path(__file__).with_name("training.csv")


class Memory:
    """The last transitions, in a circular buffer."""

    def __init__(self, size):
        self.states = np.zeros((size, STATE_SIZE), np.float32)
        self.next_states = np.zeros((size, STATE_SIZE), np.float32)
        self.actions = np.zeros(size, np.int64)
        self.rewards = np.zeros(size, np.float32)
        self.terminated = np.zeros(size, np.float32)
        self.size, self.count = size, 0

    def add(self, state, action, reward, terminated, next_state):
        index = self.count % self.size
        self.states[index], self.next_states[index] = state, next_state
        self.actions[index], self.rewards[index] = action, reward
        self.terminated[index] = terminated
        self.count += 1

    def sample(self, amount):
        chosen = np.random.randint(0, min(self.count, self.size), amount)
        return [torch.from_numpy(values[chosen]) for values in (
            self.states, self.actions, self.rewards, self.terminated, self.next_states)]


class DQNAgent:
    def __init__(self):
        self.q_net = nn.Sequential(
            nn.Linear(STATE_SIZE, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 2))
        self.target_net = copy.deepcopy(self.q_net)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), LEARNING_RATE)
        self.memory = Memory(MEMORY_SIZE)
        self.steps = self.updates = self.episodes = 0

    @property
    def epsilon(self):
        done = min(1, self.steps / EPSILON_STEPS)
        return INITIAL_EPSILON + done * (FINAL_EPSILON - INITIAL_EPSILON)

    def get_action(self, state, explore=True):
        if explore and np.random.random() < self.epsilon:
            return HOLD if np.random.random() < RANDOM_HOLD else RELEASE
        with torch.no_grad():
            return self.q_net(torch.from_numpy(state)).argmax().item()

    def update(self):
        """Learn from a random batch of the memory (Double DQN)."""
        states, actions, rewards, terminated, next_states = self.memory.sample(BATCH_SIZE)
        with torch.no_grad():
            best = self.q_net(next_states).argmax(1, keepdim=True)
            future = self.target_net(next_states).gather(1, best).squeeze(1)
            targets = rewards + DISCOUNT_FACTOR * future * (1 - terminated)
        values = self.q_net(states).gather(1, actions[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10)
        self.optimizer.step()
        self.updates += 1
        if self.updates % TARGET_SYNC == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return loss.item()

    def save(self, path=MODEL_FILE):
        """The memory is not saved: it fills again in a few minutes."""
        temporary = path.with_suffix(".tmp")
        torch.save({"q_net": self.q_net.state_dict(),
                    "target_net": self.target_net.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "steps": self.steps, "updates": self.updates,
                    "episodes": self.episodes}, temporary)
        temporary.replace(path)

    def load(self, path=MODEL_FILE):
        saved = torch.load(path, weights_only=True)
        self.q_net.load_state_dict(saved["q_net"])
        self.target_net.load_state_dict(saved["target_net"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.steps, self.updates = saved["steps"], saved["updates"]
        self.episodes = saved["episodes"]


def run_episode(env, agent, learn=True):
    """Play one attempt and return (steps, total reward, info)."""
    state, info = env.reset()
    steps, total, done = 0, 0.0, False
    while not done:
        action = agent.get_action(state, explore=learn)
        next_state, reward, terminated, truncated, info = env.step(action)
        if learn:
            agent.memory.add(state, action, reward, terminated, next_state)
            agent.steps += 1
        state = next_state
        steps, total = steps + 1, total + reward
        done = terminated or truncated
    return steps, total, info


def train(env, agent, episodes=EPISODES, model_file=MODEL_FILE, log_file=LOG_FILE):
    new_log = not log_file.exists()
    with log_file.open("a", newline="") as file:
        log = csv.writer(file)
        if new_log:
            log.writerow(["episode", "steps", "reward", "progress", "reason",
                          "epsilon", "loss"])
        try:
            while agent.episodes < episodes:
                steps, total, info = run_episode(env, agent)
                agent.episodes += 1
                losses = []
                if agent.memory.count >= LEARNING_STARTS:
                    losses = [agent.update() for _ in range(min(steps, MAX_UPDATES))]
                loss = np.mean(losses) if losses else float("nan")
                log.writerow([agent.episodes, steps, f"{total:.2f}",
                              f"{info['progress']:.3f}", info["reason"],
                              f"{agent.epsilon:.3f}", f"{loss:.5f}"])
                file.flush()
                print(f"{agent.episodes:5d}  {steps:4d} steps  {info['progress']:4.0%}  "
                      f"{info['reason']}  epsilon {agent.epsilon:.2f}  loss {loss:.4f}")
                if agent.episodes % SAVE_EVERY == 0:
                    agent.save(model_file)
        except KeyboardInterrupt:
            print("Stopped.")
        finally:
            env.keys.release()
            agent.save(model_file)


def main():
    parser = argparse.ArgumentParser(description="Train a DQN to play Geometry Dash.")
    parser.add_argument("--play", action="store_true", help="play without learning")
    args = parser.parse_args()
    torch.set_num_threads(2)  # leave the rest of the processor to the game

    agent = DQNAgent()
    if MODEL_FILE.exists():
        agent.load()
        print(f"Loaded {MODEL_FILE.name}: {agent.episodes} episodes.")
    elif args.play:
        parser.error("there is no trained model yet")

    env = GeometryDashEnv()
    try:
        if args.play:
            while True:
                steps, _, info = run_episode(env, agent, learn=False)
                print(f"{info['reason']} at {info['progress']:.0%}")
        else:
            train(env, agent)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()

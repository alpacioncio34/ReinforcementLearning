"""Geometry Dash as a Gymnasium environment: state, actions and reward.

Run it directly to check everything live before training. It plays three
attempts with a simple rule (jump if something is close), and it also counts
how many key presses made the cube jump. Do not train if they do not work:

    python gd_env.py
"""
from collections import deque
import time

import cv2
import gymnasium as gym
import numpy as np

from perception import BLOCK, HAZARD, SOLID, Perception

DECISION_RATE = 30  # actions per second
RELEASE, HOLD = 0, 1

OBSTACLES = 8  # how many obstacles are in the state
PLAYER_VALUES = 4  # height over the ground, vertical speed, on a surface, holding
OBSTACLE_VALUES = 6  # exists, kind, dx, dy, width, height
STATE_SIZE = PLAYER_VALUES + OBSTACLES * OBSTACLE_VALUES

ALIVE_REWARD = 1 / DECISION_RATE  # one point per second
DEATH_REWARD = -1.0
COMPLETE_REWARD = 1.0

SPEED = 10.4  # blocks per second, normal speed
SPEED_FRAMES = 2  # the speed is the average of these, one alone is noisy
LOST_FRAMES = 3  # frames without the player that mean a death
JUMP_FRAMES = 5  # a key press has to lift the cube before this
MODE_FRAMES = 45  # after a death the cube is back before; if not, it is another mode
MOVING_PIXELS = 0.001  # part of the image that changes when the level moves
GAME_CLASS = "steam_app_322170"  # window class that Proton gives to the game


class Keys:
    """Hold or release the jump key, only if the game has the focus."""

    def __init__(self):
        from pynput.keyboard import Controller, Key
        from Xlib.display import Display

        self.keyboard, self.key = Controller(), Key.space
        self.display = Display()
        self.active_window = self.display.intern_atom("_NET_ACTIVE_WINDOW")
        self.held = False

    def game_focused(self):
        from Xlib.error import XError

        try:
            active = self.display.screen().root.get_full_property(self.active_window, 0)
            if not active or not active.value[0]:
                return False
            window = self.display.create_resource_object("window", active.value[0])
            names = window.get_wm_class() or ()
        except XError:  # the window was closed meanwhile
            return False
        return any(GAME_CLASS in name.lower() or "geometrydash" in name.lower()
                   for name in names)

    def set(self, hold):
        """Return False if the key cannot be sent because of the focus."""
        if not self.game_focused():
            self.release()
            return False
        if hold != self.held:
            (self.keyboard.press if hold else self.keyboard.release)(self.key)
            self.held = hold
        return True

    def release(self):
        if self.held:
            self.keyboard.release(self.key)
            self.held = False


class Tracker:
    """Turn consecutive scenes into the state of the RL model."""

    def __init__(self):
        self.time = self.scene = None
        self.rises = deque(maxlen=SPEED_FRAMES)  # (blocks, seconds)
        self.speed = 0.0  # vertical, in blocks per second
        self.on_surface = False

    def update(self, now, scene):
        if self.scene is not None and now > self.time:
            elapsed = now - self.time
            self.rises.append((self.measure_rise(scene, elapsed), elapsed))
            blocks, seconds = np.sum(self.rises, axis=0)
            self.speed = float(blocks / seconds)
        under = [scene.ground] + [
            -obstacle.dy for obstacle in scene.obstacles
            if obstacle.kind == SOLID and obstacle.dx < 0.5
            and obstacle.dx + obstacle.width > -0.5]
        self.on_surface = any(abs(gap) < 0.15 for gap in under) and abs(self.speed) < 4
        self.time, self.scene = now, scene

    def measure_rise(self, scene, elapsed):
        """Return how much the player went up since the last scene.

        The camera also moves, so it is measured against the obstacles seen in
        both frames. If there are none, against the screen.
        """
        rises = []
        for old in self.scene.obstacles:
            for new in scene.obstacles:
                if new.kind == old.kind and abs(old.dy - new.dy) < 1.5 \
                        and abs(old.height - new.height) < 0.2 + abs(old.dy - new.dy) \
                        and abs(old.dx - SPEED * elapsed - new.dx) < 0.25:
                    rises.append(old.dy - new.dy)
        if rises:
            return float(np.median(rises))
        return (self.scene.player[1] - scene.player[1]) / BLOCK

    def state(self, holding):
        state = np.zeros(STATE_SIZE, np.float32)
        state[:PLAYER_VALUES] = (
            self.scene.ground / 10, self.speed / 20, self.on_surface, holding)
        ahead = [obstacle for obstacle in self.scene.obstacles
                 if obstacle.dx + obstacle.width > -0.5]
        for index, obstacle in enumerate(ahead[:OBSTACLES]):
            start = PLAYER_VALUES + index * OBSTACLE_VALUES
            state[start:start + OBSTACLE_VALUES] = (
                1, 1 if obstacle.kind == HAZARD else -1, obstacle.dx / 10,
                obstacle.dy / 5, obstacle.width / 5, obstacle.height / 5)
        return np.clip(state, -2, 2)


def live_source():
    """Yield (time, frame) from the screen, at the decision rate."""
    from geometry_video import live_frames

    for frame in live_frames(DECISION_RATE):
        yield time.monotonic(), frame


class GeometryDashEnv(gym.Env):
    """One episode is one attempt. The game restarts the level by itself."""
    metadata = {"render_modes": []}

    def __init__(self, template=None, source=None, keys=None):
        """source and keys replace the screen and the keyboard in the tests."""
        if template is None:
            from geometry_video import TEMPLATE_FILE, load_template

            template = load_template()
            if template is None:
                raise FileNotFoundError(
                    f"{TEMPLATE_FILE} does not exist: see 'How to run it' in REPORT.md")
        self.observation_space = gym.spaces.Box(-2, 2, (STATE_SIZE,), np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.perception = Perception(template)
        self.keys = keys or Keys()
        self.source = source or live_source()
        self.tracker = Tracker()
        self.image = None  # last reduced frame, to know if the level moves
        self.progress = 0.0

    def next_scene(self):
        """Return (time, scene, moving); the scene is None if nothing changed."""
        item = next(self.source, None)
        if item is None:
            raise RuntimeError("The screen capture has ended.")
        now, frame = item
        if frame is None:
            return now, None, False
        scene = self.perception(frame)
        moving = self.image is not None and is_moving(self.image, scene.image)
        self.image = scene.image
        return now, scene, moving

    def reset(self, *, seed=None, options=None):
        """Wait until the cube is playing and the game can receive the key."""
        super().reset(seed=seed)
        self.keys.release()
        self.tracker = Tracker()
        ready, start, warned = 0, None, False
        while ready < 3:
            now, scene, moving = self.next_scene()
            start = now if start is None else start
            if scene is not None and scene.player and moving and self.keys.set(False):
                self.tracker.update(now, scene)
                ready += 1
            else:
                ready = 0
                self.tracker = Tracker()
            if not warned and now - start > 5:
                print("Waiting for a cube level: open it in fullscreen, with the "
                      "progress bar on and the game focused.")
                warned = True
        self.progress = self.tracker.scene.progress
        return self.tracker.state(False), {"progress": self.progress}

    def step(self, action):
        focused = self.keys.set(bool(action))
        reason = None if focused else "focus lost"
        lost = still = 0
        while True:  # usually one frame; more if the player is not seen
            now, scene, moving = self.next_scene()
            if scene is not None and scene.player:
                if scene.progress < self.progress - 0.03 or (
                        lost >= LOST_FRAMES and scene.progress < self.progress):
                    reason = "death"  # this is already another attempt
                else:
                    self.tracker.update(now, scene)
                    self.progress = max(self.progress, scene.progress)
                break
            lost += 1
            still = 0 if moving else still + 1
            if lost < LOST_FRAMES:
                continue
            self.keys.release()
            if self.progress > 0.97:
                reason = "complete"
            elif scene is not None and not scene.in_game:
                reason = "not in game"
            elif still >= LOST_FRAMES:
                reason = "death"
            elif lost >= MODE_FRAMES:
                reason = "not a cube"
            if reason:
                break

        rewards = {"death": DEATH_REWARD, "complete": COMPLETE_REWARD}
        reward = rewards.get(reason, ALIVE_REWARD)
        terminated = reason in rewards
        truncated = reason is not None and not terminated
        if reason:
            self.keys.release()
        info = {"progress": self.progress, "reason": reason, "time": now}
        return self.tracker.state(bool(action)), reward, terminated, truncated, info

    def close(self):
        self.keys.release()
        if hasattr(self.source, "close"):
            self.source.close()


def is_moving(before, after):
    """Tell if the level scrolled, looking only far ahead of the player."""
    if before.shape != after.shape:
        return True
    part = np.s_[BLOCK:, before.shape[1] // 2:]
    change = cv2.absdiff(before[part], after[part]).max(axis=2)
    return float((change > 12).mean()) > MOVING_PIXELS


def simple_rule(state):
    """Jump if a spike or a wall is close. A baseline for the trained model."""
    if not state[2]:
        return RELEASE
    for start in range(PLAYER_VALUES, STATE_SIZE, OBSTACLE_VALUES):
        exists, kind, dx, dy, _, height = state[start:start + OBSTACLE_VALUES]
        dx, dy, height = dx * 10, dy * 5, height * 5
        if exists and 0.3 < dx < 1.6 and dy > 0.2 and dy - height < 0.9:
            return HOLD
    return RELEASE


def check_attempt(env, policy):
    """Play one attempt; return (info, times, key presses, jumps)."""
    state, info = env.reset()
    times, presses, jumps, waiting, done = [], 0, 0, 0, False
    while not done:
        action = policy(state)
        if action == HOLD and state[2] and not waiting:
            presses, waiting = presses + 1, JUMP_FRAMES
        state, _, terminated, truncated, info = env.step(action)
        times.append(info["time"])
        done = terminated or truncated
        if waiting:
            jumped = not state[2] and env.tracker.speed > 4
            jumps += jumped
            waiting = 0 if jumped else waiting - 1
    return info, times, presses, jumps


def main():
    env = GeometryDashEnv()
    all_presses = all_jumps = 0
    try:
        for attempt in range(3):
            info, times, presses, jumps = check_attempt(env, simple_rule)
            all_presses, all_jumps = all_presses + presses, all_jumps + jumps
            gaps = np.diff(times) * 1000 if len(times) > 1 else np.zeros(1)
            print(f"Attempt {attempt + 1}: {info['reason']} at {info['progress']:.0%}, "
                  f"{len(times)} steps, {np.median(gaps):.0f} ms per step "
                  f"(worst {gaps.max():.0f}), jumps: {jumps} of {presses} key presses")
        if all_presses and not all_jumps:
            print("THE KEY DOES NOT REACH THE GAME: do not train yet. Accept the "
                  "permission dialog of the desktop, if there is one.")
        elif not all_presses:
            print("The key was never pressed, so it is not known if it works.")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()

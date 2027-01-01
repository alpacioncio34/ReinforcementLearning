"""Tests with a small drawn copy of the game. Run them with: pytest

It is drawn with the same rules the perception looks for, so these tests find
broken code, but they do not prove that the real game is seen correctly.
"""
import cv2
import numpy as np
import pytest

from gd_env import (DECISION_RATE, HOLD, RELEASE, SPEED, STATE_SIZE, GeometryDashEnv,
                    check_attempt, simple_rule)
from geometry_video import crop_player
from perception import HAZARD, SOLID, Perception

SIDE = 36  # pixels per block
WIDTH, HEIGHT = 683, 384
PLAYER_X = WIDTH / 2 - 2.5 * SIDE
GROUND = 290  # row
GRAVITY, JUMP = 94.0, 20.0  # a jump is about 2.1 blocks high and 4.4 long


def draw_cube(angle):
    cube = np.full((SIDE, SIDE, 3), (255, 125, 0), np.uint8)
    cv2.rectangle(cube, (0, 0), (SIDE - 1, SIDE - 1), (0, 0, 0), 2)
    cv2.rectangle(cube, (8, 8), (13, 15), (100, 255, 0), -1)
    cv2.rectangle(cube, (22, 8), (27, 15), (100, 255, 0), -1)
    cv2.rectangle(cube, (8, 22), (27, 27), (100, 255, 0), -1)
    turn = cv2.getRotationMatrix2D(((SIDE - 1) / 2,) * 2, angle, 1)
    mask = cv2.warpAffine(np.full((SIDE, SIDE), 255, np.uint8), turn, (SIDE, SIDE))
    return cv2.warpAffine(cube, turn, (SIDE, SIDE)), mask > 127


def draw_frame(x=0.0, y=0.0, objects=(), angle=0, progress=0.3, cube=True,
               background=(150, 30, 60), bar=True):
    """x: blocks travelled, y: height of the player, objects: (type, x, y)."""
    frame = np.full((HEIGHT, WIDTH, 3), background, np.uint8)
    for stripe in range(-1, 12):  # so that the level is seen moving
        left = int((stripe * 2 - x % 2) * SIDE)
        cv2.rectangle(frame, (left, 0), (left + 10, GROUND),
                      [min(255, value + 25) for value in background], -1)
    frame[GROUND:] = np.array(background) // 2
    cv2.line(frame, (0, GROUND), (WIDTH, GROUND), (255, 255, 255), 2)
    for kind, object_x, object_y in objects:
        left = round(PLAYER_X + (object_x - x) * SIDE)
        bottom = round(GROUND - object_y * SIDE)
        if left < -SIDE or left > WIDTH:
            continue
        if kind == "spike":
            points = np.array([[left + SIDE // 2, bottom - SIDE + 2], [left + 1, bottom],
                               [left + SIDE - 1, bottom]])
            cv2.fillPoly(frame, [points], (0, 0, 0))
            cv2.polylines(frame, [points], True, (255, 255, 255), 2)
        else:
            corners = (left, bottom - SIDE), (left + SIDE, bottom)
            cv2.rectangle(frame, *corners, (0, 0, 0), -1)
            cv2.rectangle(frame, *corners, (255, 255, 255), 2)
    if cube:
        image, mask = draw_cube(angle)
        top, left = round(GROUND - (y + 1) * SIDE), round(PLAYER_X - SIDE / 2)
        frame[top:top + SIDE, left:left + SIDE][mask] = image[mask]
    if bar:
        left, right = round(WIDTH / 2 - 3.45 * SIDE), round(WIDTH / 2 + 3.45 * SIDE)
        cv2.rectangle(frame, (left, 5), (right, 15), (60, 20, 30), -1)
        cv2.rectangle(frame, (left, 5), (left + round((right - left) * progress), 15),
                      (255, 125, 0), -1)
        cv2.rectangle(frame, (left, 4), (right, 16), (255, 255, 255), 2)
    return frame


@pytest.fixture
def template():
    return draw_cube(0)[0]


class FakeGame:
    """The screen and the keyboard at once: gives frames and receives the key."""

    def __init__(self, spikes, length=60):
        self.spikes, self.length = spikes, length
        self.now, self.hold, self.focused = 0.0, False, True
        self.restart()

    def restart(self):
        self.x = self.y = self.speed = 0.0
        self.dead = 0

    def set(self, hold):
        self.hold = hold and self.focused
        return self.focused

    def release(self):
        self.hold = False

    def __iter__(self):
        return self

    def __next__(self):
        self.now += 1 / DECISION_RATE
        if self.dead:
            self.dead -= 1
            if self.dead == 0:
                self.restart()
        else:
            for _ in range(8):
                self.move(1 / DECISION_RATE / 8)
        angle = 0 if self.y == 0 else -400 * self.x % 360
        return self.now, draw_frame(
            self.x, self.y, [("spike", spike - 0.5, 0) for spike in self.spikes], angle,
            min(1, self.x / self.length), cube=not self.dead)

    def move(self, elapsed):
        if self.y == 0 and self.hold:
            self.speed = JUMP
        self.x += SPEED * elapsed
        self.y += self.speed * elapsed
        self.speed -= GRAVITY * elapsed
        if self.y <= 0:
            self.y = self.speed = 0.0
        if not self.dead and any(
                abs(self.x - spike) < 0.6 and self.y < 0.7
                for spike in [*self.spikes, self.length]):  # a wall at the end
            self.dead = 20


def play(env, policy, limit=600):
    state, _ = env.reset()
    for step in range(1, limit + 1):
        state, reward, terminated, truncated, info = env.step(policy(state))
        assert env.observation_space.contains(state)
        if terminated or truncated:
            return step, reward, terminated, truncated, info
    return limit, reward, False, False, info


@pytest.mark.parametrize("angle", range(0, 360, 20))
def test_player_is_found_at_any_angle(template, angle):
    scene = Perception(template)(draw_frame(y=1.5, angle=angle))
    assert scene.player
    assert scene.ground == pytest.approx(1.5, abs=0.1)


@pytest.mark.parametrize("background", [(150, 30, 60), (0, 0, 190), (0, 170, 90),
                                        (160, 0, 200), (60, 20, 10)])
def test_obstacles_and_distances(template, background):
    frame = draw_frame(objects=[("spike", 3, 0), ("block", 6, 0)], background=background)
    obstacles = Perception(template)(frame).obstacles
    assert [obstacle.kind for obstacle in obstacles] == [HAZARD, SOLID]
    spike, block = obstacles
    assert (spike.dx, spike.dy) == pytest.approx((3, 1), abs=0.15)
    assert (block.dx, block.dy) == pytest.approx((6, 1), abs=0.15)
    assert (block.width, block.height) == pytest.approx((1, 1), abs=0.15)


def test_ground_lighter_than_the_sky(template):
    frame = draw_frame(y=1, background=(60, 20, 10))
    frame[GROUND + 2:] = (150, 80, 20)
    scene = Perception(template)(frame)
    assert scene.ground == pytest.approx(1, abs=0.1) and not scene.obstacles


@pytest.mark.parametrize("progress", [0, 0.1, 0.5, 0.9])
def test_progress(template, progress):
    scene = Perception(template)(draw_frame(progress=progress))
    assert scene.progress == pytest.approx(progress, abs=0.03)


def test_other_images_are_not_gameplay(template):
    noise = np.random.default_rng(0).integers(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
    for frame in (noise, np.zeros_like(noise), np.full_like(noise, 255),
                  draw_frame(bar=False)):
        scene = Perception(template)(frame)
        assert not scene.in_game and not scene.player


@pytest.mark.parametrize("error", [-8, 0, 8])
def test_template_crop_corrects_the_hand(template, error):
    crop = crop_player(draw_frame(), GROUND + error)
    assert crop.shape == template.shape
    assert np.abs(crop.astype(int) - template).mean() < 25
    assert Perception(crop)(draw_frame(y=1, angle=45)).player


def test_death_ends_the_episode_and_the_next_one_starts(template):
    game = FakeGame([10])
    env = GeometryDashEnv(template, game, game)
    for _ in range(3):
        step, reward, terminated, _, info = play(env, lambda state: RELEASE)
        assert terminated and info["reason"] == "death" and reward < 0
        assert step == pytest.approx(9.4 / SPEED * DECISION_RATE, abs=5)


def test_another_game_mode_is_not_a_death(template):
    game = FakeGame([])
    env = GeometryDashEnv(template, game, game)
    env.reset()
    frames = ((number / DECISION_RATE, draw_frame(number / 3, cube=False))
              for number in range(100))
    env.source = frames
    *_, terminated, truncated, info = env.step(RELEASE)
    assert truncated and not terminated and info["reason"] == "not a cube"


def test_state_is_enough_to_avoid_spikes(template):
    game = FakeGame([10, 18, 19, 27, 36])
    env = GeometryDashEnv(template, game, game)
    play_steps = round(44 / SPEED * DECISION_RATE)
    _, _, terminated, _, info = play(env, simple_rule, play_steps)
    assert not terminated, info


def test_speed_and_surface(template):
    game = FakeGame([])
    env = GeometryDashEnv(template, game, game)
    state, _ = env.reset()
    assert state[2] == 1
    for _ in range(3):
        state, *_ = env.step(HOLD)
    assert state[2] == 0 and env.tracker.speed == pytest.approx(
        game.speed + GRAVITY / DECISION_RATE, abs=2)  # the average of two frames


def test_losing_the_focus_ends_the_episode(template):
    game = FakeGame([])
    env = GeometryDashEnv(template, game, game)
    env.reset()
    game.focused = False
    *_, truncated, info = env.step(HOLD)
    assert truncated and info["reason"] == "focus lost" and not game.hold


def test_reset_waits_for_the_focus(template):
    game = FakeGame([])
    env = GeometryDashEnv(template, game, game)
    game.focused = False
    focus_time = 1.0

    def frames():
        for item in game:
            game.focused = item[0] >= focus_time
            yield item

    env.source = frames()
    env.reset()
    assert game.now >= focus_time


@pytest.mark.parametrize("works", [True, False])
def test_live_check_counts_the_jumps(template, works):
    game = FakeGame([10, 20], length=26)
    env = GeometryDashEnv(template, game, game)
    if not works:
        game.set = lambda hold: True  # the key is lost on the way
    _, _, presses, jumps = check_attempt(env, simple_rule)
    assert presses > 0 and jumps == (presses if works else 0)


def test_training_runs_and_continues(template, tmp_path):
    torch = pytest.importorskip("torch")
    import train_dqn

    train_dqn_starts, train_dqn.LEARNING_STARTS = train_dqn.LEARNING_STARTS, 50
    try:
        game = FakeGame([8], length=16)
        env, agent = GeometryDashEnv(template, game, game), train_dqn.DQNAgent()
        model, log = tmp_path / "model.pt", tmp_path / "log.csv"
        train_dqn.train(env, agent, 5, model, log)
    finally:
        train_dqn.LEARNING_STARTS = train_dqn_starts
    assert agent.updates > 0 and len(log.read_text().splitlines()) == 6
    again = train_dqn.DQNAgent()
    again.load(model)
    state = torch.zeros(1, STATE_SIZE)
    assert torch.equal(again.q_net(state), agent.q_net(state))

# Geometry Dash with RL
Geometry Dash is a very complex game that takes us humans thousands of hours to become good at, it has several gamemodes that make the phisics of your vehicle behave differently, with different response to the clicks.

1. Cube
2. Ship
3. Ball
4. Wave
5. Duals
6. Asymetric Duals (2 Different input channels)
7. Swing Copter
8. Robot
9. Spider

And all of this only taking into account the classical gamemode, not the platformer mode, that takes also directional arrow's inputs in order to control the mode correctly.

The approach I will use is narrowing the space to just regular classical gamemode, using a Deep Q Network to handle the state. At this point I do not know if I will use a separate network for each one of the gamemodes or if I will use one for them all.

Aside from that, the preprocessing and video handling is also a really hard part, there are two main approaches.

1. Creating a mod for geometry dash in C++ (geode-style) for obtaining the distances to the obstacles.

2. Processing one frame at a time at a fixed rate, then sending the input with pyinput.

For now, I will be going for the second option, not due to efficiency, but for learning reasons (and also to make the script apart from the game itself, so a mod does not have to be installed).

## Structure
First of all, before all the code, we must create a RL model (state,actions...).

1. Video capturing
2. Asserting GD gameplay (only processing geometry dash frames)
3. Video preprocessing
4. Perception (detecting cube, obstacles and distances)
5. Creating RL state
6. Policy: What the DQN returns from the state, sent with pynput

## 0. RL Model
Only the **cube** for now. One episode is one attempt, with 30 decisions per second.

**State**: 52 numbers, all of them scaled to be around -1 and 1. Distances are measured in blocks (the side of the cube), so the resolution of the screen does not matter.

| Values | Meaning |
| --- | --- |
| 4 | height over the lowest floor in the image, vertical speed, standing on something, holding the key |
| 8 x 6 | the next 8 obstacles: exists, spike or block, dx, dy, width, height |

Spikes and blocks are different kinds because a block can be landed on, and a spike cannot.

**Actions**: 0 = release, 1 = hold. Holding makes the cube jump again when it lands.

**Reward**: +1 per second alive, -1 for dying, +1 for completing the level.

**The end of an episode**: *death* and *complete* are real ends. Losing the focus, leaving the level or changing to another gamemode only cut the episode, without a penalty.

## 1. Video processing
In **geometry_video.py** we capture the video with the desktop portal (Wayland). Each frame is processed in memory with OpenCV. It also records clips, and it writes the file **template.png**, the picture of the player.

## 2. Asserting GD gameplay
A frame is gameplay if the **progress bar** is at the top, so it has to be turned on in the settings of the game. Apart from that, the key is only sent if the focused window is Geometry Dash.

## 3. Preprocessing
In **perception.py** the frame is reduced until a block is 32 pixels (the game is always 320 units high and a block is 30). Then there are two masks: white (outlines) and black (fillings).

## 4. Perception
- **Player**: the template is turned every 15 degrees and searched only in the column where the camera keeps the player.
- **Spikes**: the straight lines are deleted from the white mask, and the two slopes that are left are searched with a drawn triangle, in 4 directions.
- **Blocks**: every horizontal white line that is darker below is the top of a block. The next line under it is the bottom.
- **Ground**: the lowest long line of the image. If the real ground is out of the image, it can be a big platform, or the bottom of the image. Black areas on top of a line are pits with spikes.

I compared it with the real positions of the objects, which are in the files of the game (`Resources/levels/1.txt`), using a downloaded video of level 1 (not my own game) and only the cube parts, about 1700 frames in 10 parts. The thresholds were adjusted with the same video, so these numbers are optimistic:

- The player was found in every frame.
- Spikes: between 89% and 100% found in each part, except one where the only spikes were at the very top of the screen and were missed. The worst part has three spikes closer than usual, and the third one is placed about 0.3 blocks away.
- Tops of blocks: between 92% and 100% found in each part.
- False detections: 0% to 5% of the spikes, and 0% to 17% of the tops. The worst part for the tops (seconds 50 to 56) looks correct in the images, so it may be an error of the comparison, but that is not confirmed.
- It takes 15 ms per frame, and there are 33 ms available (measured without the game running).

It does not see: orbs, pads, portals, saws, and objects without the white outline. Levels with many decorations will not work.

**Not tested yet with the real game**: the live capture, the key, the real deaths (they were simulated by freezing the video) and the speed with the game open. Steps 1 to 3 of "How to run it" are for that.

## 5. RL state
**gd_env.py** has the environment (Gymnasium). The vertical speed is measured against the obstacles, because the camera also moves up and down.

## 6. Policy
**train_dqn.py** has a Double DQN with two hidden layers of 128. It only learns between attempts, while the level restarts, because the game does not wait. It saves **model.pt** and **training.csv**, and it continues from there the next time.

## How to run it
Settings of the game: fullscreen, progress bar on, auto-retry on. Use level 1 (Stereo Madness), normal mode. Its first 30% is a cube, and then there is a ship, which ends the episode.

```bash
cd geometry_dash
PY=~/venv-geometry/bin/python

# 1. Record about 30 seconds of level 1, with jumps and some deaths (Ctrl+C to stop)
$PY geometry_video.py --record clip.mp4

# 2. Open it. With the cube on the ground: space to pause, t, drag a box around it, Enter
$PY geometry_video.py clip.mp4

# 3. Check everything live with a simple rule. Give the focus to the game, and
#    accept the permission dialog if there is one. Do not train until it says
#    that the key presses made the cube jump, and that the deaths are "death"
$PY gd_env.py

# 4. Train (Ctrl+C saves and stops), and then play
$PY train_dqn.py
$PY train_dqn.py --play
```

If the cube changes its icon or its colours, the template has to be made again.

Tests: `$PY -m pytest test_geometry.py`

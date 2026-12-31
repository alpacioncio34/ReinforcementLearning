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




## 1. Video processing
In **geometry_video.py** we process the video, each frame is processed in memory with OpenCV, it writes a file **template.png**.


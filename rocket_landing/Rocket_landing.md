We use a Q-function-only approach: we learn Q* directly, using data collected by a different behaviour policy (off-policy), then act greedily: π*(s) = argmaxₐ Q*(s, a).

Code written according to the official Gymnasium Documentation. An agent is instantiated and trained.

## Model
We have a discrete action space

Actions:

0. Do nothing
1. Fire left engine
2. Fire main engine
3. Fire right engine

State:

The observation space is an 8-dimensional vector:

(x,y,vx,vy,angle,angular_velocity,left_ground,right_ground)

tuple[float,float,float,float,int,float,bool,bool]

### Rewards
After every step a reward is granted.

For each step, the reward:

    is increased/decreased the closer/further the lander is to the landing pad.

    is increased/decreased the slower/faster the lander is moving.

    is decreased the more the lander is tilted (angle not horizontal).

    is increased by 10 points for each leg that is in contact with the ground.

    is decreased by 0.03 points each frame a side engine is firing.

    is decreased by 0.3 points each frame the main engine is firing.

The episode receive an additional reward of -100 or +100 points for crashing or landing safely respectively.

An episode is considered a solution if it scores at least 200 points.
import torch
from torch import nn, optim
from car_env import Car, HALF_WIDTH, center
from play import main

EPISODES = 800
env =  Car()

torch.manual_seed(42)

net = nn.Sequential(
    nn.Linear(3,8), nn.ReLU(),
    nn.Linear(8,3), nn.Softmax(dim=0)
)
opt = optim.Adam(net.parameters(), 0.01)

def watch(net):
    def agent(state):
        with torch.no_grad():                    # only watching, no learning
            p = net(torch.tensor(state))
        return torch.multinomial(p, 1).item()
    main(agent)

print("BEFORE training: close the window to start")
watch(net)

for episode in range(EPISODES):
    state = env.reset()
    log_probs, rewards = [], []

    #1. Play until crash
    for t in range(400):
        x = torch.tensor(state)
        p = net(x)
        # TODO A: sample ONE action (.item() gives a plain int)
        act = torch.multinomial(p,1,True).item()
        # TODO B: call env.step, which returns state, reward, crashed
        state,reward,crashed = env.step(act)
        # TODO C: save the log prob of that action, and the reward
        log_probs.append(p[act].log())
        rewards.append(reward)
        # TODO D: stop if crashed
        if crashed == True:
            break
    
    #2.Scores
    returns, G = [], 0.0
    for r in reversed(rewards):
        # TODO E: update G (gamma = 0.97), put it at the FRONT of returns
        G = r + 0.97 * G
        returns.insert(0,G)
    
    returns = torch.tensor(returns)
    returns = (returns - returns.mean())/(returns.std() + 1e-6)


    # 3. UPDATE: once per episode
    # TODO F: loss from torch.stack(log_probs) and returns
    # then zero_grad, backward, step
    loss = -(torch.stack(log_probs) * returns).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    print(episode, len(rewards))

print("AFTER training")
watch(net)

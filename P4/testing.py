import numpy as np
import gymnasium as gym
import pygame
import torch                                               
import torch.nn as nn                                       
from training import DQNArch1, one_hot                      

def choose_action(state):                                   
    # epsilon‐greedy/exploration is not needed here — always pick the greedy action
    s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)      
    a_oh = one_hot(torch.arange(n_actions), n_actions)                
    s_rep = s.repeat(n_actions, 1)                                     
    with torch.no_grad():                                              
        q_vals = policy_net(s_rep, a_oh)                              
    return int(q_vals.argmax().item())                                 


OFFLINE_WEIGHTS = 'DQN_offline_true.pth'
ONLINE_WEIGHTS  = 'DQN_offline_false.pth'
MODEL_PATH = ONLINE_WEIGHTS      


# The following line initializes the Mountain Car environment with render_mode set to 'human'.
env = gym.make('MountainCar-v0', render_mode='human')        
state_dim  = env.observation_space.shape[0]                   
n_actions  = env.action_space.n                               


# Now that we know dims, build & load policy_net
policy_net = DQNArch1(state_dim, n_actions)                  
policy_net.load_state_dict(torch.load(MODEL_PATH))       
policy_net.eval()                                             


# The following line resets the environment,
state, _ = env.reset()                                    


end_episode = False
total_reward = 0
while not end_episode:
    # REMOVE the dummy pass
    # pass

    action = choose_action(state)                            

    # The following line takes that the picked action. After taking the action,
    # it gets next state, reward, terminated, truncated, and info.
    next_state, reward, terminated, truncated, info = env.step(action)  
    total_reward += reward                                   
    state = next_state                                       
    end_episode = terminated or truncated                    

print(f"Total reward this episode: {total_reward:.1f}")      

env.close()                                                 

pygame.display.quit()

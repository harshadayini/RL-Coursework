import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from CloudComputing import ServerAllocationEnv

# This function computes the moving average of rewards to help visualize training progress
def moving_avg(scores, win_size):
    if len(scores) < win_size:
        return np.cumsum(scores) / np.arange(1, len(scores) + 1)
    return np.array([np.mean(scores[max(0, i - win_size):i+1]) for i in range(len(scores))])

# This function processes the raw observation data and converts it to a feature vector.
# It maps job types (A, B, C) to one-hot vectors, extracts numeric features, and appends a bias term.
def process_state(data):
    data = np.array(data, dtype=object)  
    type_map = {'A': [1, 0, 0], 'B': [0, 1, 0], 'C': [0, 0, 1]}  
    one_hot = np.array([type_map[j] for j in data[:, 1]])  
    numeric_data = data[:, [0, 2, 3]].astype(float)  
    transformed_data = np.column_stack((numeric_data, one_hot, np.ones(len(data))))  
    return np.mean(transformed_data, axis=0).flatten()

# A simple scaler that keeps track of the mean and variance of the features.
# This helps in normalizing the input data for the neural network.
class DataScaler:
    def __init__(self, dim, eps=1e-8):
        self.count = 0
        self.mu = np.zeros(dim)
        self.var = np.zeros(dim)
        self.eps = eps

    def update(self, x):
        self.count += 1
        delta = x - self.mu
        self.mu += delta / self.count
        delta2 = x - self.mu
        self.var += delta * delta2

    def normalize(self, x):
        if self.count < 2:
            std_dev = np.sqrt(self.eps)
        else:
            std_dev = np.sqrt(self.var / (self.count - 1)) + self.eps
        return (x - self.mu) / std_dev

# A simple neural network based policy model.
# It takes in a feature vector, processes it with one hidden layer,
# and outputs a probability distribution over actions using softmax.
class Policy(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim):
        super(Policy, self).__init__()
        self.l1 = nn.Linear(in_dim, hid_dim)
        self.act = nn.ReLU()
        self.l2 = nn.Linear(hid_dim, out_dim)
        self.probs = nn.Softmax(dim=-1)
        
    def forward(self, x):
        x = self.l1(x)
        x = self.act(x)
        x = self.l2(x)
        return self.probs(x)

# Hyperparameters for training the policy gradient algorithm
num_iters = 1000         # Total training episodes
lr = 2e-3                # Learning rate for the optimizer
h_size = 16              # Size of the hidden layer in our network
rolling_win = 500        # Window size for moving average computation
b_alpha = 0.01           # Baseline update rate

# Create the environment and initialize model parameters
env = ServerAllocationEnv()
feat_size = 7            # Number of features (including bias) from process_state
actions = 8              # Total discrete actions (number of servers allocated)

agent = Policy(feat_size, h_size, actions)  # Initialize our policy network
optimizer = optim.Adam(agent.parameters(), lr=lr)  # Adam optimizer for gradient ascent

scaler = DataScaler(dim=feat_size)  # For normalizing the context features
b = 0.0                             # Initialize baseline value for variance reduction
reward_log = []                     # Keep track of all rewards for analysis later

# Main training loop: iterate over episodes
for it in range(num_iters):
    obs, _ = env.reset()            # Reset the environment at the start of each episode
    end_flag = False                # Flag to check if episode has ended
    
    while not end_flag:
        # Decaying epsilon for exploration; starts high then gradually decreases.
        epsilon =  max(0.01, 0.9 * (0.99 ** it))
        z = process_state(obs)      # Process the raw observation into a feature vector
        scaler.update(z)            # Update our running mean and variance
        norm_z = scaler.normalize(z)  # Normalize the feature vector
        state = torch.FloatTensor(norm_z).unsqueeze(0)  # Convert to tensor and add batch dimension
        
        act_probs = agent(state)    # Get action probabilities from our policy network
        dist = torch.distributions.Categorical(act_probs)  # Create a categorical distribution
        act_id = dist.sample()      # Sample an action from the distribution
        log_p = dist.log_prob(act_id)  # Compute log probability of the selected action
        
        # Using an epsilon-greedy approach for additional exploration
        if np.random.uniform() < epsilon:
            action = np.random.randint(1, actions + 1)  # Random action if exploring
        else:
            action = int(act_id.item()) + 1  # Otherwise, use the sampled action (actions start at 1)
        
        new_obs, rwd, _, end_flag, _ = env.step(action)  # Take the action in the environment
        
        reward_log.append(rwd)  # Log the received reward
        
        # Update baseline using a simple incremental update
        b = b + b_alpha * (rwd - b)
        
        # Compute the loss (REINFORCE loss) for this step
        loss = -log_p * (rwd - b)
        
        optimizer.zero_grad()  # Zero out gradients
        loss.backward()        # Backpropagate the loss
        optimizer.step()       # Update the network parameters
        
        obs = new_obs         # Update observation for the next step
        
    # End of episode: compute and print the moving average of rewards so far
    if len(reward_log) < rolling_win:
        avg_rwd = np.mean(reward_log)
    else:
        avg_rwd = np.mean(reward_log[-rolling_win:])
    print(f"Step {len(reward_log)}: Avg Reward = {avg_rwd:.2f}")


avg_rewards = moving_avg(reward_log, rolling_win)
plt.figure(figsize=(8, 5))
plt.plot(avg_rewards, label=f"Window Avg (win_size={rolling_win})", color='r')
plt.xlabel("Steps")
plt.ylabel("Reward")
plt.title("Window Avg Reward (Policy Gradient)")
plt.legend()
plt.show()

print("Final avg reward (:", np.average(reward_log[-100:]))

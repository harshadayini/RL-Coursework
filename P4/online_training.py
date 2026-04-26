import numpy as np
import pandas as pd
import gymnasium as gym

# ─────────── Added imports ───────────
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

#helpers

def one_hot(a, n):
    """Convert integer or batch of integers to one-hot vectors."""
    a = torch.as_tensor(a, dtype=torch.long)
    return torch.nn.functional.one_hot(a, num_classes=n).float()

def normalized_softmax(q, nu=1e-8):
    """
    PA-3 spec:
      q̄ = (q − min(q)) / (|max(q)| + |min(q)| + ν)
      π(a) ∝ exp(q̄(a))
    q is shape [B, nA] or [nA].
    """
    if q.dim()==1:
        q = q.unsqueeze(0)
    q_min = q.min(dim=-1, keepdim=True)[0]
    q_max = q.max(dim=-1, keepdim=True)[0]
    denom = (q_max.abs() + q_min.abs() + nu)
    q_bar = (q - q_min) / denom
    exp_q = (q_bar - q_bar.max(dim=-1, keepdim=True)[0]).exp()
    probs = exp_q / exp_q.sum(dim=-1, keepdim=True)
    return probs.squeeze(0) if probs.size(0)==1 else probs

# ─────────── Network Arch-1 ───────────
class DQNArch1(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        inp = state_dim + n_actions
        self.net = nn.Sequential(
            nn.Linear(inp, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, s, a_one_hot):
        # s: [B, state_dim], a_one_hot: [B, n_actions]
        x = torch.cat([s, a_one_hot], dim=-1)
        return self.net(x).squeeze(-1)  # → [B]

# ─────────── Replay Buffer ───────────
class ReplayBuffer:
    def __init__(self, capacity, state_dim):
        self.capacity = capacity
        self.state_dim = state_dim
        self.ptr = 0
        self.size = 0
        self.S  = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.A  = torch.zeros(capacity,       dtype=torch.long)
        self.R  = torch.zeros(capacity,       dtype=torch.float32)
        self.S2 = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.D  = torch.zeros(capacity,       dtype=torch.float32)
        
    def add(self, s, a, r, s2, done):
        self.S [self.ptr] = torch.as_tensor(s, dtype=torch.float32)
        self.A [self.ptr] = int(a)                           # <- cast to int
        self.R [self.ptr] = float(r)                         # <- cast to float
        self.S2[self.ptr] = torch.as_tensor(s2, dtype=torch.float32)
        self.D [self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        
    def sample(self, batch_size):
        idx = np.random.choice(self.size, batch_size, replace=False)
        return (self.S[idx], self.A[idx], self.R[idx],
                self.S2[idx], self.D[idx])
    

def load_offline_data(path, min_score):    
    state_data = []
    action_data = []
    reward_data = []
    next_state_data = []
    terminated_data = []
    
    dataset = pd.read_csv(path)
    dataset_group = dataset.groupby('Play #')
    for play_no, df in dataset_group:
        # Skip first row if it contains a dictionary format
        start_idx = 0
        if isinstance(df.iloc[0, 1], str) and '{}' in df.iloc[0, 1]:
            start_idx = 1
        
        df = df[start_idx:]
        
        # Parse state - handle both string representation and array format
        state = []
        for s in df.iloc[:, 1]:
            if isinstance(s, str):
                # Handle string format like "[-0.5944583, 0.0]"
                s = s.replace('[', '').replace(']', '').split()
                state.append([float(val.strip(',')) for val in s])
            else:
                # It's already an array format
                state.append(s)
        state = np.array(state)
        
        action = np.array(df.iloc[:, 2]).astype(int)
        reward = np.array(df.iloc[:, 3]).astype(np.float32)
        
        # Parse next_state with the same approach
        next_state = []
        for s in df.iloc[:, 4]:
            if isinstance(s, str):
                s = s.replace('[', '').replace(']', '').split()
                next_state.append([float(val.strip(',')) for val in s])
            else:
                next_state.append(s)
        next_state = np.array(next_state)
        
        terminated = np.array(df.iloc[:, 5]).astype(int)
        
        total_reward = np.sum(reward)
        if total_reward >= min_score:
            state_data.append(state)
            action_data.append(action)
            reward_data.append(reward)
            next_state_data.append(next_state)
            terminated_data.append(terminated)
    
    if not state_data:  # Check if any data was collected
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
            
    state_data = np.concatenate(state_data)
    action_data = np.concatenate(action_data)
    reward_data = np.concatenate(reward_data)
    next_state_data = np.concatenate(next_state_data)
    terminated_data = np.concatenate(terminated_data)
    
    return state_data, action_data, reward_data, next_state_data, terminated_data


def plot_reward(total_reward_per_episode, window_length):
    r = np.array(total_reward_per_episode, dtype=np.float32)
    ma = np.convolve(r, np.ones(window_length)/window_length, mode='valid')
    plt.figure(figsize=(9,4))
    plt.plot(r, label='Return/episode')
    plt.plot(np.arange(window_length-1, len(r)), ma,
             lw=2, label=f'{window_length}-ep moving avg')
    plt.xlabel('Episode'); plt.ylabel('Return')
    plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()


def DQN_training(env, offline_data, use_offline_data):
    """
    Deep Expected-SARSA with:
      • DQN Architecture-1
      • experience replay   • target network
      • ε-greedy where exploration ∝ SoftMax(Q) (PA-3 spec)
    """
    # hyper-parameters
    Nu, Nb, Nt  = 1, 128, 10
    gamma       = 0.99
    Nepisodes   = 1000
    lr          = 5e-4
    buf_cap     = 50_000
    eps_schedule= lambda ep: max(0.05, 0.9*(0.999**ep))

    state_dim  = env.observation_space.shape[0]
    n_actions  = env.action_space.n

    # networks + optimizer
    policy_net = DQNArch1(state_dim, n_actions)
    target_net = DQNArch1(state_dim, n_actions)

    # ←――――――――――――――――――――――――――
    # Warm-start from offline if we’re in pure-online mode:
    if not use_offline_data:
        policy_net.load_state_dict(torch.load('mountain_car_model_new.h5'))  # <<< ADDED
        print("[info] Warm-started policy_net from offline model.")      # <<< ADDED
    # now sync target ← policy
    target_net.load_state_dict(policy_net.state_dict())
    # ―――――――――――――――――――――――――――→

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    mse_loss  = nn.MSELoss()

    # replay
    buf = ReplayBuffer(buf_cap, state_dim)
    if use_offline_data and len(offline_data[0])>0:
        # copy offline_data arrays into buf
        S_off, A_off, R_off, S2_off, D_off = offline_data
        for s,a,r,s2,d in zip(S_off, A_off, R_off, S2_off, D_off):
            buf.add(s,a,r,s2,d)

    print(f"[info] Start training use_offline={use_offline_data}, preloaded buf={buf.size}")

    returns = []
    upd_ct = 0

    for ep in range(1, Nepisodes+1):
        s,_ = env.reset()
        done, ep_ret = False, 0.0
        eps = eps_schedule(ep-1)

        while not done:
            # choose action via ε-greedy+SoftMax
            s_t   = torch.tensor(s, dtype=torch.float32).unsqueeze(0)  # [1, Sdim]
            a_oh  = one_hot(torch.arange(n_actions), n_actions)      # [nA,nA]
            s_rep = s_t.repeat(n_actions,1)                          # [nA,Sdim]
            q_vals= policy_net(s_rep, a_oh).detach()                 # [nA]
            if np.random.rand() > eps:
                a = int(q_vals.argmax().item())
            else:
                probs = normalized_softmax(q_vals)
                a = int(torch.multinomial(probs, 1).item())

            s2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            buf.add(s,a,r,s2,done)

            # train
            if buf.size >= Nb and (upd_ct % Nu == 0):
                S_b, A_b, R_b, S2_b, D_b = buf.sample(Nb)

                # Expected-SARSA target
                S2_rep = S2_b.unsqueeze(1).repeat(1,n_actions,1).reshape(-1, state_dim)
                A2_oh  = one_hot(torch.arange(n_actions), n_actions).repeat(Nb,1)
                Q2     = target_net(S2_rep, A2_oh).reshape(Nb, n_actions)
                one_g  = torch.nn.functional.one_hot(Q2.argmax(dim=1), n_actions).float()
                soft   = normalized_softmax(Q2)
                pi_b   = (1-eps)*one_g + eps*soft
                q_exp  = (pi_b * Q2).sum(dim=1)                 # [Nb]

                y = R_b + gamma*q_exp*(1.0 - D_b)
                Xs = torch.cat([S_b, one_hot(A_b, n_actions)], dim=1)
                q_pred = policy_net(Xs[:,:state_dim], Xs[:,state_dim:])

                loss = mse_loss(q_pred, y.detach())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # sync target
                if (upd_ct//Nu) % Nt == 0:
                    target_net.load_state_dict(policy_net.state_dict())
            upd_ct += 1

            s = s2
            ep_ret += r

        returns.append(ep_ret)
        print(f"Ep {ep:3d}  Ret {ep_ret:6.1f}  ε={eps:.3f}  Buf {buf.size}")

        # early stopping
        if ep >= 100 and np.mean(returns[-100:]) >= -110:
            print("[✓] Converged; stopping early.")
            break

    # attach a .save() that Keras-style code can call
    policy_net.save = lambda path: torch.save(policy_net.state_dict(), path)
    return policy_net, returns


# Initiate the mountain car environment.
# NO RENDERING. It will slow the training process.
env = gym.make('MountainCar-v0')


# Load the offline data collected in step 3. Also, process the dataset.
path = '/Users/harshadayiniakula/Downloads/car_dataset.csv' # This should contain the path to the collected dataset.
min_score = -np.inf # The minimum total reward of an episode that should be used for training.
offline_data = load_offline_data(path, min_score)


# Train DQN model of Architecture type 1
use_offline_data = False # If True then the offline data will be used. Else, offline data will not be used.
final_model, total_reward_per_episode = DQN_training(env, offline_data, use_offline_data)


# Save the final model
final_model.save('mountain_car_model_online_new.h5') # This line is for Keras. Replace this appropriate code.


# Plot reward per episode and moving average reward
window_length = 50    # Window length for moving average reward.
plot_reward(total_reward_per_episode, window_length)


env.close()

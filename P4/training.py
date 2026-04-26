import numpy as np
import pandas as pd
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

def one_hot(a, n):
    #Convert integer or batch of integers to one-hot vectors.
    a = torch.as_tensor(a, dtype=torch.long)
    return torch.nn.functional.one_hot(a, num_classes=n).float()

def get_exploration_probs(q_values, nu=1e-8):
    
    # q_values: tensor of shape [nA]
    q_abs_sum = torch.sum(torch.abs(q_values)) + nu
    q_normalized = q_values / q_abs_sum
    exp_q = torch.exp(q_normalized)
    return exp_q / torch.sum(exp_q)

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
        x = torch.cat([s, a_one_hot], dim=-1)
        return self.net(x).squeeze(-1)  # → [B]

class ReplayBuffer:
    def __init__(self, capacity, state_dim):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.S  = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.A  = torch.zeros(capacity,       dtype=torch.long)
        self.R  = torch.zeros(capacity,       dtype=torch.float32)
        self.S2 = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.D  = torch.zeros(capacity,       dtype=torch.float32)
    def add(self, s, a, r, s2, done):
        self.S [self.ptr] = torch.as_tensor(s, dtype=torch.float32)
        self.A [self.ptr] = int(a)
        self.R [self.ptr] = float(r)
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






def plot_reward(returns, window_length):
    r = np.array(returns, dtype=np.float32)
    ma = np.convolve(r, np.ones(window_length)/window_length, mode='valid')
    plt.figure(figsize=(9,4))
    plt.plot(r, label='Return/episode')
    plt.plot(np.arange(window_length-1,len(r)), ma, lw=2, label=f'{window_length}-ep MA')
    plt.xlabel('Episode'); plt.ylabel('Return')
    plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()

def DQN_training(env, offline_data, use_offline_data, initial_model=None):
    # hyperparams
    Nu, Nb, Nt = 1, 128, 10
    gamma      = 0.99
    Nepisodes  = 500
    lr         = 5e-4
    buf_cap    = 50_000
    E          = 50
    eps_fn     = lambda ep: max(0.05, 0.9*(0.995**ep))

    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    # build nets
    policy_net = initial_model if initial_model is not None else DQNArch1(state_dim, n_actions)
    target_net = DQNArch1(state_dim, n_actions)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    mse_loss  = nn.MSELoss()

    # replay buffer
    buf = ReplayBuffer(buf_cap, state_dim)
    if use_offline_data and len(offline_data[0])>0:
        S_off, A_off, R_off, S2_off, D_off = offline_data
        for s,a,r,s2,d in zip(S_off, A_off, R_off, S2_off, D_off):
            buf.add(s,a,r,s2,d)

    returns, upd_ct = [], 0
    for ep in range(1, Nepisodes+1):
        s,_ = env.reset()
        done, ep_ret = False, 0.0
        eps = eps_fn(ep-1)

        while not done:
            # get Q for all actions
            s_t   = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            a_oh  = one_hot(torch.arange(n_actions), n_actions)
            s_rep = s_t.repeat(n_actions,1)
            q_vals= policy_net(s_rep, a_oh).detach()

            # ε-greedy with PA3 exploration
            if np.random.rand() > eps:
                a = int(q_vals.argmax().item())
            else:
                probs = get_exploration_probs(q_vals)
                a = int(torch.multinomial(probs,1).item())

            s2, r, term, trunc, _ = env.step(a)
            done = term or trunc

            if (not use_offline_data) or (ep > E):
                buf.add(s,a,r,s2,done)

            # training step
            if buf.size>=Nb and (upd_ct % Nu==0):
                S_b, A_b, R_b, S2_b, D_b = buf.sample(Nb)
                # build Expected-SARSA targets
                S2_rep = S2_b.unsqueeze(1).repeat(1,n_actions,1).reshape(-1,state_dim)
                A2_oh  = one_hot(torch.arange(n_actions), n_actions).repeat(Nb,1)
                Q2     = target_net(S2_rep, A2_oh).reshape(Nb, n_actions)
                one_g  = torch.nn.functional.one_hot(Q2.argmax(dim=1), n_actions).float()
                # exploration policy for each sample
                exp_probs = torch.stack([get_exploration_probs(Q2[i]) for i in range(Nb)], dim=0)
                pi_b = (1-eps)*one_g + eps*exp_probs
                q_exp = (pi_b * Q2).sum(dim=1)

                y      = R_b + gamma*q_exp*(1.0 - D_b)
                Xs     = torch.cat([S_b, one_hot(A_b, n_actions)], dim=1)
                q_pred = policy_net(Xs[:,:state_dim], Xs[:,state_dim:])
                loss   = mse_loss(q_pred, y.detach())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # sync target
                if (upd_ct//Nu) % Nt==0:
                    target_net.load_state_dict(policy_net.state_dict())
            upd_ct += 1

            s, ep_ret = s2, ep_ret + r

        returns.append(ep_ret)
        print(f"Ep {ep:3d}  Ret {ep_ret:6.1f}  ε={eps:.3f}  Buf {buf.size}")
        if ep>=100 and np.mean(returns[-100:])>=-110:
            print("[✓] Converged; stopping early.")
            break

    policy_net.save = lambda path: torch.save(policy_net.state_dict(), path)
    return policy_net, returns

if __name__ == "__main__":
    # Setup
    env       = gym.make('MountainCar-v0')
    path      = 'car_dataset.csv'
    min_score = -np.inf
    offline_data = load_offline_data(path, min_score)

    # Offline training 
    use_offline_data = True
    model_off, returns_off = DQN_training(env, offline_data, use_offline_data)
    model_off.save("DQN_offline_true.pth")
    plot_reward(returns_off, window_length=50)

    # Online fine-tuning (warm-start) 
    env_online = gym.make('MountainCar-v0')
    use_offline_data = False
    model_on, returns_on = DQN_training(
        env_online,
        offline_data,
        use_offline_data,
        initial_model=model_off
    )
    model_on.save("DQN_offline_false.pth")
    plot_reward(returns_on, window_length=50)

    env.close()
    env_online.close()

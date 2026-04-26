import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from CloudComputing import ServerAllocationEnv

# This function computes a moving average of the reward array,
# which helps smooth out the fluctuations for visualization.
def moving_average_fn(rew_array, win_sz):
    if len(rew_array) < win_sz:
        return np.cumsum(rew_array) / np.arange(1, len(rew_array) + 1)
    return np.array([np.mean(rew_array[max(0, i - win_sz):i+1]) for i in range(len(rew_array))])

# This function transforms the raw observation from the environment into
# an aggregated feature vector. It maps job types to numerical values,
# appends a bias term, and computes the average over all jobs.
def context_transform(obs_data):
    obs_data = np.array(obs_data)
    jobtype_map = {'A': 0, 'B': 1, 'C': 2}
    obs_data[:, 1] = np.vectorize(jobtype_map.get)(obs_data[:, 1])
    obs_data = obs_data.astype(float)
    obs_data_wbias = np.concatenate((obs_data, np.ones((obs_data.shape[0], 1))), axis=1)
    agg_z = np.mean(obs_data_wbias, axis=0).flatten()
    return agg_z

# This is our implementation of the LinUCB algorithm.
# It learns a parameter vector for each action using a confidence-bound approach.
def LinUCB_Alg(env):
    act_count = 8               # Number of possible actions (e.g., server allocations from 1 to 8)
    feat_count = 4              # Number of features (not counting the bias)
    param_arr = np.zeros((act_count, feat_count + 1))  # Parameter vector for each action, including bias
    mat_A = np.zeros((act_count, feat_count + 1, feat_count + 1))  # A matrix for each action, for the regression
    vec_b = np.zeros((act_count, feat_count + 1))  # b vector for each action
    explor_factor = 2.0         # Exploration factor that scales the uncertainty term
    max_eps = 1000              # Total number of episodes to run
    act_seq = []                # To keep track of the sequence of actions taken (for reference)
    rew_array = []              # To log the rewards obtained at each step

    for ep_id in range(max_eps):
        print(f"Running episode {ep_id + 1} of {max_eps}")
        obs_data, _ = env.reset()   # Reset environment at the beginning of each episode
        done_flag = False
        while not done_flag:
            agg_z = context_transform(obs_data)  # Get the aggregated feature vector for current observation
            score_list = []                       # Initialize a list to store scores for each action
            for a_idx in range(act_count):
                # Regularize matrix A to avoid singularities
                reg_mat = mat_A[a_idx] + 0.01 * np.eye(feat_count + 1)
                # Estimate reward based on current parameter
                exp_rew = np.dot(param_arr[a_idx], agg_z)
                # Compute uncertainty term for exploration
                uncert_term = explor_factor * np.sqrt(np.dot(agg_z, np.linalg.solve(reg_mat, agg_z)))
                # The total score is a sum of estimated reward and uncertainty bonus
                score_list.append(exp_rew + uncert_term)
            score_list = np.array(score_list)
            chosen_act = np.argmax(score_list) + 1
            act_seq.append(chosen_act)
            # Take the chosen action in the environment
            obs_next, rew_val, _, done_flag, _ = env.step(chosen_act)
            rew_array.append(rew_val)
            if not done_flag:
                # Update the matrices and vectors for the chosen action using the new observation
                z_holder = agg_z.reshape(-1, 1)
                mat_A[chosen_act - 1] += np.dot(z_holder, z_holder.T)
                vec_b[chosen_act - 1] += rew_val * agg_z
                reg_mat = mat_A[chosen_act - 1] + 0.01 * np.eye(feat_count + 1)
                param_arr[chosen_act - 1] = np.linalg.solve(reg_mat, vec_b[chosen_act - 1])
                obs_data = obs_next   # Update the observation for the next step
    return np.array(rew_array), param_arr
    np.save("theta_final.npy", param_arr)  # (This line is unreachable, so saving should be done outside if needed)

if __name__ == "__main__":
    env = ServerAllocationEnv()
    # Run the LinUCB algorithm to train the model and get rewards and learned parameters
    rew_array, param_arr = LinUCB_Alg(env)
    win_sz = 500
    # Compute the moving average of rewards for smoother visualization
    avg_vals = moving_average_fn(rew_array, win_sz)
    plt.figure(figsize=(8, 5))
    plt.plot(avg_vals, label=f"Receding Window Avg (window={win_sz})", color='r')
    plt.xlabel("Time Steps")
    plt.ylabel("Average Reward")
    plt.title("Receding Window Time Average of Rewards - LinUCB")
    plt.legend()
    plt.ylim([-50, -33])
    plt.show()
    print("Reward array:", rew_array)
    print("Average reward over last 100 time steps:", np.average(rew_array[-100:]))

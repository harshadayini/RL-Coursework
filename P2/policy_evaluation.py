import numpy as np
from Assignment2Tools import prob_vector_generator, markov_matrix_generator
import time

def policy_evaluation(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin):
    # Dimensions of the state space
    n_phi = len(Swind)
    n_z = len(Swind)
    n_b = B + 1
    n_cp = tau + 1  # cp = communication phase (0 = passive, 1..tau = active)

    V = np.zeros((n_phi, n_z, n_b, n_cp))
    greedy_policy = -np.ones((n_phi, n_z, n_b, n_cp), dtype=int)

    # Precompute greedy policy
    for i_phi in range(n_phi):
        for i_z in range(n_z):
            phi = Swind[i_phi]
            z = Swind[i_z]
            for i_b in range(n_b):
                for i_cp in range(n_cp):
                    if i_cp == 0 or i_b < eta:
                        greedy_policy[i_phi, i_z, i_b, i_cp] = -1
                    else:
                        r_none = - (phi - z) ** 2
                        best_reward = r_none
                        best_action = -1
                        for a in range(n_phi):
                            a_val = Swind[a]
                            r_transmit = - (lmbda * (phi - a_val) ** 2 + (1 - lmbda) * (phi - z) ** 2)
                            if r_transmit > best_reward:
                                best_reward = r_transmit
                                best_action = a
                        greedy_policy[i_phi, i_z, i_b, i_cp] = best_action

    iteration = 0
    d_arr = np.arange(Delta + 1)

    while True:
        delta_val = 0.0
        V_new = np.copy(V)

        for i_phi in range(n_phi):
            for i_z in range(n_z):
                for i_b in range(n_b):
                    for i_cp in range(n_cp):
                        phi = Swind[i_phi]
                        z = Swind[i_z]
                        a = greedy_policy[i_phi, i_z, i_b, i_cp]

                        if i_cp == 0:
                            immediate = - (phi - z) ** 2
                            p_phi = P[i_phi, :]
                            b_next = np.minimum(i_b + d_arr, B)
                            temp = np.zeros((Delta + 1, n_phi))
                            for idx, b_val in enumerate(b_next):
                                temp[idx, :] = gamma * V[:, i_z, b_val, tau] + (1 - gamma) * V[:, i_z, b_val, 0]
                            expected_next = np.dot(p_phi, np.sum(temp * alpha.reshape(-1, 1), axis=0))
                        else:
                            cp_next = i_cp - 1 if i_cp > 1 else 0
                            p_phi = P[i_phi, :]
                            if a == -1:
                                immediate = - (phi - z) ** 2
                                b_next = np.minimum(i_b + d_arr, B)
                                temp = np.zeros((Delta + 1, n_phi))
                                for idx, b_val in enumerate(b_next):
                                    temp[idx, :] = V[:, i_z, b_val, cp_next]
                                expected_next = np.dot(p_phi, np.sum(temp * alpha.reshape(-1, 1), axis=0))
                            else:
                                a_val = Swind[a]
                                immediate = - (lmbda * (phi - a_val) ** 2 + (1 - lmbda) * (phi - z) ** 2)
                                b_next = np.minimum(i_b - eta + d_arr, B)
                                i_z_new = np.where(np.isclose(Swind, a_val))[0][0]
                                temp = np.zeros((Delta + 1, n_phi))
                                for idx, b_val in enumerate(b_next):
                                    temp[idx, :] = lmbda * V[:, i_z_new, b_val, cp_next] + (1 - lmbda) * V[:, i_z, b_val, cp_next]
                                expected_next = np.dot(p_phi, np.sum(temp * alpha.reshape(-1, 1), axis=0))

                        V_new[i_phi, i_z, i_b, i_cp] = immediate + beta * expected_next
                        delta_val = max(delta_val, abs(V_new[i_phi, i_z, i_b, i_cp] - V[i_phi, i_z, i_b, i_cp]))

        V = V_new
        iteration += 1
        print(f"Policy Evaluation Iteration {iteration}, delta: {delta_val:.6f}")
        if iteration >= Kmin and delta_val < theta:
            break

    print("\nFinal Value Function for Greedy Policy:")
    print("Shape:", V.shape)
    print("Sample slice for battery level 0 and passive phase (cp = 0):")
    print(V[:, :, 0, 0])

    return V



# System parameters (set to default values)
Swind = np.linspace(0, 1, 21)                      # The set of all possible normalized wind speed.
mu_wind = 0.3                                      # Mean wind speed. You can vary this between 0.2 to 0.8.
z_wind = 0.5                                       # Z-factor of the wind speed. You can vary this between 0.25 to 0.75.
                                                   # Z-factor = Standard deviation divided by mean.
                                                   # Higher the Z-factor, the more is the fluctuation in wind speed.
stddev_wind = z_wind*np.sqrt(mu_wind*(1-mu_wind))  # Standard deviation of the wind speed.
retention_prob = 0.9                               # Retention probability is the probability that the wind speed in the current and the next time slot is the same.
                                                   # You can vary the retention probability between 0.05 to 0.95.
                                                   # Higher retention probability implies lower fluctuation in wind speed.
P = markov_matrix_generator(Swind, mu_wind, stddev_wind, retention_prob)  # Markovian probability matrix governing wind speed.

lmbda = 0.7  # Probability of successful transmission.

B = 10         # Maximum battery capacity.
eta = 2        # Battery power required for one transmission.
Delta = 3      # Maximum solar power in one time slot.
mu_delta = 2   # Mean of the solar power in one time slot.
z_delta = 0.5  # Z-factor of the slower power in one time slot. You can vary this between 0.25 to 0.75.                  
stddev_delta = z_delta*np.sqrt(Delta*(Delta-mu_delta))  # Standard deviation of the solar power in one time slot.
alpha = prob_vector_generator(np.arange(Delta+1), mu_delta, stddev_delta)  # Probability distribution of solar power in one time slot.

tau = 4       # Number of time slots in active phase.
gamma = 1/15  # Probability of getting chance to transmit. It can vary between 0.01 to 0.99.

beta = 0.95   # Discount factor.
theta = 0.01  # Convergence criteria: Maximum allowable change in value function to allow convergence.
Kmin = 10     # Convergence criteria: Minimum number of iterations to allow convergence.

start_time = time.time()
# Call policy evaluation function.
V = policy_evaluation(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
end_time = time.time()
time_taken = end_time - start_time
print(f"\nTime taken : {time_taken:.4f} seconds")

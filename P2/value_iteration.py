import numpy as np
from Assignment2Tools import prob_vector_generator, markov_matrix_generator
import time

def value_iteration(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin):
   
    n_phi = len(Swind)
    n_z = len(Swind)
    n_b = B + 1
    n_cp = tau + 1  # cp = 0, 1, ..., tau
    V = np.zeros((n_phi, n_z, n_b, n_cp))
    policy = -np.ones((n_phi, n_z, n_b, n_cp), dtype=int)
    
    d_arr = np.arange(Delta+1)  # Solar power outcomes
    iteration = 0

    while True:
        delta_max = 0.0
        V_new = np.copy(V)
        
        # Loop over all states: (phi, z, b, cp)
        for i_phi in range(n_phi):
            phi = Swind[i_phi]
            for i_z in range(n_z):
                z = Swind[i_z]
                for i_b in range(n_b):
                    for i_cp in range(n_cp):
                        # Passive phase: cp == 0 (only no transmission allowed)
                        if i_cp == 0:
                            r = - (phi - z)**2
                            expected_next = 0.0
                            for d in range(Delta+1):
                                b_next = min(i_b + d, B)
                                V_active = V[:, i_z, b_next, tau]
                                V_passive = V[:, i_z, b_next, 0]
                                expected_phi = gamma * np.dot(P[i_phi, :], V_active) + (1 - gamma) * np.dot(P[i_phi, :], V_passive)
                                expected_next += alpha[d] * expected_phi
                            Q_no = r + beta * expected_next
                            V_new[i_phi, i_z, i_b, i_cp] = Q_no
                            policy[i_phi, i_z, i_b, i_cp] = -1
                        
                        # Active phase: cp > 0
                        else:
                            cp_next = i_cp - 1 if i_cp > 1 else 0
                            action_values = []
                            actions = []
                            
                            # No transmission
                            r_no = - (phi - z)**2
                            expected_next_no = 0.0
                            for d in range(Delta+1):
                                b_next = min(i_b + d, B)
                                expected_phi = np.dot(P[i_phi, :], V[:, i_z, b_next, cp_next])
                                expected_next_no += alpha[d] * expected_phi
                            Q_no = r_no + beta * expected_next_no
                            action_values.append(Q_no)
                            actions.append(-1)
                            
                            # Transmission actions (only if battery allows)
                            if i_b >= eta:
                                for a in range(n_phi):
                                    a_val = Swind[a]
                                    r_trans = - ( lmbda * (phi - a_val)**2 + (1 - lmbda) * (phi - z)**2 )
                                    expected_next_trans = 0.0
                                    for d in range(Delta+1):
                                        b_next = min(i_b - eta + d, B)
                                        V_success = V[:, a, b_next, cp_next]
                                        V_failure = V[:, i_z, b_next, cp_next]
                                        expected_phi = lmbda * np.dot(P[i_phi, :], V_success) + (1 - lmbda) * np.dot(P[i_phi, :], V_failure)
                                        expected_next_trans += alpha[d] * expected_phi
                                    Q_trans = r_trans + beta * expected_next_trans
                                    action_values.append(Q_trans)
                                    actions.append(a)
                            
                            best_index = np.argmax(action_values)
                            V_new[i_phi, i_z, i_b, i_cp] = action_values[best_index]
                            policy[i_phi, i_z, i_b, i_cp] = actions[best_index]
                        
                        delta_max = max(delta_max, abs(V_new[i_phi, i_z, i_b, i_cp] - V[i_phi, i_z, i_b, i_cp]))
        
        iteration += 1
        V = V_new
        
        print(f"Iteration {iteration}, max delta = {delta_max:.6f}")
        
        if iteration >= Kmin and delta_max < theta:
            break

    return V, policy

# ------------------------------
# System parameters (set to default values)
Swind = np.linspace(0, 1, 21)                      # Set of normalized wind speeds.
mu_wind = 0.3                                      # Mean wind speed.
z_wind = 0.5                                       # Z-factor (controls std deviation).
stddev_wind = z_wind * np.sqrt(mu_wind * (1 - mu_wind))
retention_prob = 0.9                               # Retention probability.
P = markov_matrix_generator(Swind, mu_wind, stddev_wind, retention_prob)

lmbda = 0.7                                      # Probability of successful transmission.
B = 10                                           # Maximum battery capacity.
eta = 2                                          # Battery energy cost per transmission.
Delta = 3                                        # Maximum solar power available per time slot.
mu_delta = 2                                     # Mean solar power.
z_delta = 0.5                                    # Z-factor for solar power.
stddev_delta = z_delta * np.sqrt(Delta * (Delta - mu_delta))
alpha = prob_vector_generator(np.arange(Delta + 1), mu_delta, stddev_delta)

tau = 4                                          # Length of active phase (in time slots).
gamma = 1/15                                     # Probability of switching from passive to active.
beta = 0.95                                      # Discount factor.
theta = 0.01                                     # Convergence threshold.
Kmin = 10                                        # Minimum iterations before checking convergence.

# ------------------------------
# Call value iteration function.
start_time = time.time()
V_optimal_vi, policy_optimal_vi = value_iteration(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
end_time = time.time()

time_taken = end_time - start_time
print(f"\nTime taken : {time_taken:.4f} seconds")

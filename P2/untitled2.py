import numpy as np
from Assignment2Tools import prob_vector_generator, markov_matrix_generator

def compute_Q(i_phi, i_z, i_b, i_m, a, V, Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta):
    """
    Computes the Q-value for state s = (phi, z, b, m) with indices (i_phi, i_z, i_b, i_m)
    when taking action a.
    
    Action a = -1 means no transmission.
    Otherwise, a is an index into Swind corresponding to the transmitted value.
    
    Uses broadcasting to vectorize over the solar power outcomes (d in {0,...,Delta}) and the wind speed transitions.
    """
    phi = Swind[i_phi]
    z = Swind[i_z]
    m = i_m
    n_phi = len(Swind)
    d_arr = np.arange(Delta + 1)  # Possible solar power outcomes
    # Initialize Q_val:
    Q_val = 0.0

    if m == 0:
        # Passive phase: only "None" is allowed.
        immediate = - (phi - z)**2
        # Compute next battery levels for all delta outcomes.
        b_next = np.minimum(i_b + d_arr, B)  # shape: (Delta+1,)
        # For each delta outcome, compute the next-state value (for all wind speed outcomes):
        # V_active: if switching to active phase (m' = tau)
        # V_passive: if remaining passive (m' = 0)
        T = np.array([gamma * V[:, i_z, b_val, tau] + (1 - gamma) * V[:, i_z, b_val, 0] 
                      for b_val in b_next])  # shape: (Delta+1, n_phi)
        # p_phi: transition probabilities for next wind speed from current phi.
        p_phi = P[i_phi, :]  # shape: (n_phi,)
        # Weight T by the solar power distribution alpha and sum over delta outcomes:
        expected_next = np.dot(p_phi, np.sum(T * alpha.reshape(-1, 1), axis=0))
        Q_val = immediate + beta * expected_next

    else:
        # Active phase: first compute next phase index.
        m_next = m - 1 if m > 1 else 0
        if a == -1:
            # No transmission action.
            immediate = - (phi - z)**2
            b_next = np.minimum(i_b + d_arr, B)
            T = np.array([V[:, i_z, b_val, m_next] for b_val in b_next])  # shape: (Delta+1, n_phi)
            p_phi = P[i_phi, :]
            expected_next = np.dot(p_phi, np.sum(T * alpha.reshape(-1, 1), axis=0))
            Q_val = immediate + beta * expected_next
        else:
            # Transmission action.
            a_val = Swind[a]
            immediate = - ( lmbda * (phi - a_val)**2 + (1 - lmbda) * (phi - z)**2 )
            b_next = np.minimum(i_b - eta + d_arr, B)
            # Find index corresponding to a_val in Swind.
            i_z_new = np.where(np.isclose(Swind, a_val))[0][0]
            T = np.array([lmbda * V[:, i_z_new, b_val, m_next] + (1 - lmbda) * V[:, i_z, b_val, m_next]
                          for b_val in b_next])  # shape: (Delta+1, n_phi)
            p_phi = P[i_phi, :]
            expected_next = np.dot(p_phi, np.sum(T * alpha.reshape(-1, 1), axis=0))
            Q_val = immediate + beta * expected_next
    return Q_val

def policy_evaluation(V, policy, Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin):
    """
    Evaluates the given policy by iteratively updating the value function V for all states.
    Uses the compute_Q function (which is vectorized over delta outcomes via broadcasting).
    Outputs progress on each iteration.
    """
    n_phi = len(Swind)
    n_z = len(Swind)
    n_b = B + 1
    n_m = tau + 1

    iteration = 0
    while True:
        delta_val = 0.0
        V_new = np.copy(V)
        for i_phi in range(n_phi):
            for i_z in range(n_z):
                for i_b in range(n_b):
                    for i_m in range(n_m):
                        a = policy[i_phi, i_z, i_b, i_m]
                        Q_val = compute_Q(i_phi, i_z, i_b, i_m, a, V, Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta)
                        V_new[i_phi, i_z, i_b, i_m] = Q_val
                        delta_val = max(delta_val, abs(Q_val - V[i_phi, i_z, i_b, i_m]))
        V = V_new
        iteration += 1
        print(f"Policy Evaluation Iteration {iteration}, delta: {delta_val:.6f}")
        if iteration >= Kmin and delta_val < theta:
            break
    return V

def policy_iteration(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin):
    """
    Performs policy iteration to compute the optimal value function and policy.
    Returns:
      V_optimal: 4D array of shape (n_phi, n_z, B+1, tau+1) representing V*(phi,z,b,m)
      policy_optimal: 4D array of the same shape containing optimal actions.
                      The action is -1 for "None", or a nonnegative integer index for a transmit action.
    Uses broadcasting in the Q-value computation (via compute_Q) for speed.
    Also outputs progress messages during the iterations.
    """
    n_phi = len(Swind)
    n_z = len(Swind)
    n_b = B + 1
    n_m = tau + 1

    # Initialize value function to zeros.
    V = np.zeros((n_phi, n_z, n_b, n_m))
    # Initialize policy arbitrarily: choose "None" (i.e. -1) for all states.
    policy = -np.ones((n_phi, n_z, n_b, n_m), dtype=int)

    pi_iteration = 0
    policy_stable = False
    while not policy_stable:
        pi_iteration += 1
        print(f"\nPolicy Iteration {pi_iteration} Start")
        # 1. Policy Evaluation
        V = policy_evaluation(V, policy, Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
        policy_stable = True

        # 2. Policy Improvement
        changes = 0  # count the number of state policy changes
        for i_phi in range(n_phi):
            for i_z in range(n_z):
                for i_b in range(n_b):
                    for i_m in range(n_m):
                        old_action = policy[i_phi, i_z, i_b, i_m]
                        feasible_actions = []
                        if i_m == 0:
                            feasible_actions = [-1]
                        else:
                            if i_b < eta:
                                feasible_actions = [-1]
                            else:
                                feasible_actions = [-1] + list(range(n_phi))
                        Q_vals = []
                        for a in feasible_actions:
                            Q_val = compute_Q(i_phi, i_z, i_b, i_m, a, V, Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta)
                            Q_vals.append(Q_val)
                        best_action = feasible_actions[np.argmax(Q_vals)]
                        if best_action != old_action:
                            changes += 1
                            policy_stable = False
                            policy[i_phi, i_z, i_b, i_m] = best_action
        print(f"Policy Iteration {pi_iteration} completed, number of policy changes: {changes}")
    return V, policy

# ----------------------
# System parameters (default values)
Swind = np.linspace(0, 1, 21)  # Normalized wind speed values.
mu_wind = 0.3
z_wind = 0.5
stddev_wind = z_wind * np.sqrt(mu_wind * (1 - mu_wind))
retention_prob = 0.9
P = markov_matrix_generator(Swind, mu_wind, stddev_wind, retention_prob)

lmbda = 0.7  # Transmission success probability.
B = 10       # Maximum battery capacity.
eta = 2      # Battery required per transmission.
Delta = 3    # Maximum solar energy per time slot.
mu_delta = 2
z_delta = 0.5
stddev_delta = z_delta * np.sqrt(Delta * (Delta - mu_delta))
alpha = prob_vector_generator(np.arange(Delta + 1), mu_delta, stddev_delta)

tau = 4      # Active phase duration.
gamma = 1 / 15  # Probability of switching from passive to active.
beta = 0.95   # Discount factor.
theta = 0.01  # Convergence tolerance.
Kmin = 10    # Minimum iterations for policy evaluation.

# Call the policy iteration function.
V_optimal_pi, policy_optimal_pi = policy_iteration(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)

print("\nFinal Optimal Value Function Shape:", V_optimal_pi.shape)
print("Final Optimal Policy Shape:", policy_optimal_pi.shape)

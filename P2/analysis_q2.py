import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd

from Assignment2Tools import prob_vector_generator, markov_matrix_generator
from value_iteration import value_iteration
from policy_evaluation import policy_evaluation

# =============================================================================
# Setup: Fixed system parameters (these remain unchanged)
# =============================================================================
B = 10                 # Maximum battery capacity
tau = 4                # Active phase duration (number of time slots)
beta = 0.95            # Discount factor
theta = 0.01           # Convergence threshold for iterative algorithms
Kmin = 10              # Minimum iterations required for convergence
Swind = np.linspace(0, 1, 21)  # Discrete set of normalized wind speeds (0, 0.05, ..., 1)

# Fixed wind and transmission parameters (for both experiments)
mu_wind = 0.3          # Mean wind speed
retention_prob = 0.9   # Retention probability for wind speed Markov matrix
lmbda = 0.7            # Transmission success probability
eta = 2                # Battery energy needed per transmission
gamma = 1/15           # Probability of switching from passive to active phase

Delta = 3              # Maximum solar energy unit per time slot
z_delta = 0.5          # Z-factor for solar power

# =============================================================================
# Define the representative states for averaging over performance.
# =============================================================================
phi_set = [0.2, 0.5, 0.8]       # Current wind speeds
z_set = [0.2, 0.5, 0.8]         # Last successful transmission values
b_set = [3, 5, 10]              # Battery levels: low, moderate, full
m_set = [0, 2, 4]               # Phases: passive (0) and two active states

# Compute indices for phi and z values from the discrete state space Swind.
phi_idx_set = [np.where(np.isclose(Swind, p))[0][0] for p in phi_set]
z_idx_set = [np.where(np.isclose(Swind, z))[0][0] for z in z_set]

# =============================================================================
# Experiment 1: Vary Mean Solar Power (mu_delta)
# =============================================================================
# Vary mu_delta from 1.5 to 2.5 over six values.
mu_delta_values = np.linspace(1.5, 2.5, 6)

# Lists for storing average performance (over representative states)
avg_greedy_performance_mu = []   # Greedy policy performance
avg_optimal_performance_mu = []    # Optimal (Value Iteration) performance

# Generate wind-related parameters (fixed in this experiment)
stddev_wind = 0.5 * np.sqrt(mu_wind * (1 - mu_wind))
P = markov_matrix_generator(Swind, mu_wind, stddev_wind, retention_prob)

for mu_delta in mu_delta_values:
    # For each mean solar power, compute solar power distribution.
    stddev_delta = z_delta * np.sqrt(Delta * (Delta - mu_delta))
    alpha = prob_vector_generator(np.arange(Delta + 1), mu_delta, stddev_delta)
    
    # Compute value functions:
    V_greedy = policy_evaluation(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
    V_optimal, _ = value_iteration(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
    
    # Collect performance over all representative states
    greedy_vals = []
    optimal_vals = []
    for i_phi in phi_idx_set:
        for i_z in z_idx_set:
            for i_b in b_set:
                for i_m in m_set:
                    greedy_vals.append(V_greedy[i_phi, i_z, i_b, i_m])
                    optimal_vals.append(V_optimal[i_phi, i_z, i_b, i_m])
                    
    # Take the average performance for this mu_delta.
    avg_greedy = np.mean(greedy_vals)
    avg_optimal = np.mean(optimal_vals)
    
    avg_greedy_performance_mu.append(avg_greedy)
    avg_optimal_performance_mu.append(avg_optimal)

# Plot performance vs. mean solar power.
plt.figure()
plt.plot(mu_delta_values, avg_greedy_performance_mu, 'o-', label="Greedy Policy (Average)")
plt.plot(mu_delta_values, avg_optimal_performance_mu, 's-', label="Optimal Policy (Average)")
plt.xlabel("Mean Solar Power (mu_delta)")
plt.ylabel("Average Value (over representative states)")
plt.title("Performance vs. Mean Solar Power (Averaged over 81 states)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# Experiment 2: Vary Wind Speed Variability (via z_wind)
# =============================================================================
# Vary z_wind from 0.25 to 0.75 over six values.
z_wind_values = np.linspace(0.25, 0.75, 6)
mu_delta_fixed = 2  # Fixed mean solar power for this experiment.

avg_greedy_performance_wind = []   # Greedy performance (average)
avg_optimal_performance_wind = []    # Optimal performance (average)

for z_w in z_wind_values:
    stddev_wind = z_w * np.sqrt(mu_wind * (1 - mu_wind))
    P = markov_matrix_generator(Swind, mu_wind, stddev_wind, retention_prob)
    
    # Solar parameters remain constant for this experiment.
    stddev_delta = z_delta * np.sqrt(Delta * (Delta - mu_delta_fixed))
    alpha = prob_vector_generator(np.arange(Delta + 1), mu_delta_fixed, stddev_delta)
    
    V_greedy = policy_evaluation(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
    V_optimal, _ = value_iteration(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
    
    greedy_vals = []
    optimal_vals = []
    for i_phi in phi_idx_set:
        for i_z in z_idx_set:
            for i_b in b_set:
                for i_m in m_set:
                    greedy_vals.append(V_greedy[i_phi, i_z, i_b, i_m])
                    optimal_vals.append(V_optimal[i_phi, i_z, i_b, i_m])
                    
    avg_greedy = np.mean(greedy_vals)
    avg_optimal = np.mean(optimal_vals)
    
    avg_greedy_performance_wind.append(avg_greedy)
    avg_optimal_performance_wind.append(avg_optimal)

# Plot performance vs. wind speed variability.
plt.figure()
plt.plot(z_wind_values, avg_greedy_performance_wind, 'o-', label="Greedy Policy (Average)")
plt.plot(z_wind_values, avg_optimal_performance_wind, 's-', label="Optimal Policy (Average)")
plt.xlabel("Wind Speed Std. Dev. Factor (z_wind)")
plt.ylabel("Average Value (over representative states)")
plt.title("Performance vs. Wind Speed Variability (Averaged over 81 states)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# Explanation:
# -----------------------------------------------------------------------------
# By averaging over multiple representative states, we obtain a more robust evaluation 
# of policy performance. These graphs provide a clearer picture of how the policies behave:
#
# 1. **Performance vs. Mean Solar Power:** 
#    - This graph shows how increases in mean solar power (which helps recharge the battery)
#      affect the long-term reward. As solar power increases, we expect the optimal policy 
#      to better manage transmission decisions and reduce cumulative error, reflected in the 
#      average value becoming higher (less negative).
#
# 2. **Performance vs. Wind Speed Variability:** 
#    - This graph illustrates the effect of increasing wind speed randomness on estimation error.
#      Greater variability in wind speed (higher z_wind) generally leads to larger errors, thus
#      the average value becomes more negative. Comparing the two policies reveals how robust 
#      each is to environmental uncertainty.
#
# These plots support your comparative analysis, showing trends over a range of states rather than
# an isolated case. They help demonstrate that the optimal policy (computed via value iteration) 
# can adapt better to the underlying system dynamics compared to the greedy policy.
# =============================================================================

# Optionally, print summary tables:
df_mu = pd.DataFrame({
    "mu_delta": mu_delta_values,
    "Greedy Avg Value": avg_greedy_performance_mu,
    "Optimal Avg Value": avg_optimal_performance_mu
})
print("\nPerformance vs. Mean Solar Power (Averages):")
print(df_mu)

df_wind = pd.DataFrame({
    "z_wind": z_wind_values,
    "Greedy Avg Value": avg_greedy_performance_wind,
    "Optimal Avg Value": avg_optimal_performance_wind
})
print("\nPerformance vs. Wind Speed Variability (Averages):")
print(df_wind)

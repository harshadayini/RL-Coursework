import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd

from Assignment2Tools import prob_vector_generator, markov_matrix_generator
from policy_iteration import policy_iteration
from value_iteration import value_iteration  # You must have this implemented.

# Fixed parameters
B = 10
tau = 4
beta = 0.95
theta = 0.01
Kmin = 10
Swind = np.linspace(0, 1, 21)  # Wind speed space

# Parameter sets to test (you can adjust these)
parameter_sets = [
    {'mu_wind': 0.2, 'retention_prob': 0.95, 'lmbda': 0.6, 'eta': 1, 'mu_delta': 1.5, 'gamma': 1/10},
    {'mu_wind': 0.6, 'retention_prob': 0.4, 'lmbda': 0.9, 'eta': 3, 'mu_delta': 2.5, 'gamma': 1/25},
    {'mu_wind': 0.5, 'retention_prob': 0.7, 'lmbda': 0.5, 'eta': 2, 'mu_delta': 1.2, 'gamma': 1/30},
    {'mu_wind': 0.35, 'retention_prob': 0.6, 'lmbda': 0.85, 'eta': 3, 'mu_delta': 2.8, 'gamma': 1/18},
]


policy_times = []
value_times = []

for i, params in enumerate(parameter_sets):
    print(f"\n--- Running Experiment {i+1} ---")

    # Generate Wind Transition Matrix
    stddev_wind = 0.5 * np.sqrt(params['mu_wind'] * (1 - params['mu_wind']))
    P = markov_matrix_generator(Swind, params['mu_wind'], stddev_wind, params['retention_prob'])

    # Generate Solar Power Distribution
    Delta = 3
    z_delta = 0.5
    stddev_delta = z_delta * np.sqrt(Delta * (Delta - params['mu_delta']))
    alpha = prob_vector_generator(np.arange(Delta + 1), params['mu_delta'], stddev_delta)

    # Time Policy Iteration
    start = time.time()
    V_pi, pi_policy = policy_iteration(Swind, P, params['lmbda'], B, params['eta'], Delta,
                                       alpha, tau, params['gamma'], beta, theta, Kmin)
    policy_times.append(time.time() - start)

    # Time Value Iteration
    start = time.time()
    V_vi, vi_policy = value_iteration(Swind, P, params['lmbda'], B, params['eta'], Delta,
                                      alpha, tau, params['gamma'], beta, theta, Kmin)
    value_times.append(time.time() - start)

# --- Analysis and Plotting ---
avg_policy = np.mean(policy_times)
avg_value = np.mean(value_times)

# Print summary table
df = pd.DataFrame({
    "Run": [f"Run {i+1}" for i in range(4)],
    "Policy Iteration Time (s)": policy_times,
    "Value Iteration Time (s)": value_times
})
print("\nComputation Time Summary:")
print(df)
print(f"\nAverage Policy Iteration Time: {avg_policy:.4f} s")
print(f"Average Value Iteration Time:  {avg_value:.4f} s")

# Plotting
plt.plot(range(1, 5), policy_times, label='Policy Iteration', marker='o')
plt.plot(range(1, 5), value_times, label='Value Iteration', marker='o')
plt.xlabel("Run Number")
plt.ylabel("Time (s)")
plt.title("Policy vs Value Iteration Computation Time (parameter set 2")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

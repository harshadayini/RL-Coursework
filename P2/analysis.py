import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from Assignment2Tools import prob_vector_generator, markov_matrix_generator
from value_iteration import value_iteration

# ---------------------------
# System Parameters (Defaults)
# ---------------------------
B = 10                 # Maximum battery capacity
tau = 4                # Active phase duration (number of time slots)
beta = 0.95            # Discount factor
theta = 0.01           # Convergence threshold for iterative algorithms
Kmin = 10              # Minimum iterations before checking convergence
Swind = np.linspace(0, 1, 21)  # Discrete set of normalized wind speeds (0, 0.05, …, 1)

# Fixed parameters for wind and transmission
mu_wind = 0.3          # Mean wind speed
retention_prob = 0.9   # Retention probability for wind speed Markov matrix
eta = 2                # Battery energy needed per transmission
gamma = 1/15           # Probability of switching from passive to active phase

Delta = 3              # Maximum solar energy unit per time slot
z_delta = 0.5          # Z-factor for solar power

# Choose a fixed solar setting for this experiment
mu_delta = 2         # Fixed mean solar power for the analysis
stddev_wind = 0.5 * np.sqrt(mu_wind * (1 - mu_wind))
P = markov_matrix_generator(Swind, mu_wind, stddev_wind, retention_prob)
stddev_delta = z_delta * np.sqrt(Delta * (Delta - mu_delta))
alpha = prob_vector_generator(np.arange(Delta + 1), mu_delta, stddev_delta)

# ---------------------------
# Experiment Setup for Reason 2
# ---------------------------
# We want to see how the transmission action of the optimal policy changes as λ varies.
# According to Reason 2, if λ is lower, then the node (through optimization) should be more inclined
# to choose a "common" wind speed (i.e., one with higher frequency) rather than the instantaneous measurement.

# We will vary λ over a set of values.
lambda_values = [0.1, 0.3, 0.5, 0.7, 0.9]

# We choose a representative state for analysis:
# Let’s choose (φ, z) = (1.0, 0.2), with full battery (B) and at the end of the active phase (m = 1).
phi_val = 1.0
z_val = 0.2
# Get indices from Swind for φ and z.
i_phi = np.where(np.isclose(Swind, phi_val))[0][0]
i_z = np.where(np.isclose(Swind, z_val))[0][0]
b_val = B      # Full battery
m_val = 1      # Last active slot

# In our MDP, the "common" wind speed is not explicitly provided,
# but typically it would be near the mean of the wind distribution.
# For our discrete set, we can use the one with highest stationary probability.
# Here, we approximate it by choosing the value corresponding to a central index.
common_index = np.argmax(P[i_phi, :])  # using the current state's row probabilities
common_windspeed = Swind[common_index]
print(f"Common wind speed (most likely) is approximated as: {common_windspeed:.2f}")

# ---------------------------
# Run Value Iteration for Different λ Values and collect results
# ---------------------------
transmitted_values = []  # To store the transmitted wind speed for each λ
optimal_actions = []     # To store the action index
for lam in lambda_values:
    # For each λ, we use value iteration to compute the optimal policy.
    # We pass the current lam value in place of lmbda.
    V_optimal, policy_optimal = value_iteration(Swind, P, lam, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)
    
    # Retrieve the optimal action for our representative state.
    action = policy_optimal[i_phi, i_z, b_val, m_val]
    # If the action is -1, it means no transmission. Otherwise, it is an index into Swind.
    if action == -1:
        transmitted_speed = np.nan
    else:
        transmitted_speed = Swind[action]
    
    optimal_actions.append(action)
    transmitted_values.append(transmitted_speed)

# ---------------------------
# Generate Graph and Table
# ---------------------------
# Plot λ (transmission success probability) vs. the transmitted wind speed.
plt.figure()
plt.plot(lambda_values, transmitted_values, 's-', label="Transmitted Wind Speed")
plt.axhline(y=common_windspeed, color='r', linestyle='--', label="Common Wind Speed")
plt.xlabel("Transmission Success Probability (λ)")
plt.ylabel("Transmitted Wind Speed")
plt.title("Effect of λ on Optimal Transmission (State: φ=1.0, z=0.2, B=full, m=1)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Create a summary table.
df_results = pd.DataFrame({
    "λ": lambda_values,
    "Optimal Action Index": optimal_actions,
    "Transmitted Wind Speed": transmitted_values
})
print("\nOptimal Transmission as a Function of λ:")
print(df_results)

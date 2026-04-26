import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from Assignment2Tools import prob_vector_generator, markov_matrix_generator
from value_iteration import value_iteration

# ---------------------------
# System Parameters (Defaults)
# ---------------------------
B = 10                 # Maximum battery capacity
tau = 4                # Active phase duration (time slots)
beta = 0.95            # Discount factor
theta = 0.01           # Convergence threshold for iterative algorithms
Kmin = 10              # Minimum iterations before checking convergence
Swind = np.linspace(0, 1, 21)  # Discrete set of normalized wind speeds [0, 0.05, ... 1]

# Fixed parameters for wind and transmission
mu_wind = 0.3          # Mean wind speed
retention_prob = 0.9   # Retention probability for wind speed
lmbda = 0.7            # Transmission success probability
eta = 2                # Battery energy cost per transmission
gamma = 1/15           # Probability of switching from passive to active phase

Delta = 3              # Maximum solar energy per time slot
z_delta = 0.5          # Z-factor for solar power

# Generate wind transition matrix and solar power distribution (for a chosen solar mean)
mu_delta = 2         # For this analysis, keep solar mean fixed.
stddev_wind = 0.5 * np.sqrt(mu_wind * (1 - mu_wind))
P = markov_matrix_generator(Swind, mu_wind, stddev_wind, retention_prob)
stddev_delta = z_delta * np.sqrt(Delta * (Delta - mu_delta))
alpha = prob_vector_generator(np.arange(Delta + 1), mu_delta, stddev_delta)

# ---------------------------
# Compute Optimal Policy Using Value Iteration
# ---------------------------
print("Running value iteration to compute the optimal policy...")
V_optimal, policy_optimal = value_iteration(Swind, P, lmbda, B, eta, Delta, alpha, tau, gamma, beta, theta, Kmin)

# ---------------------------
# Determine the Most Common Wind Speed (for reference)
# ---------------------------
common_index = np.argmax(alpha)
common_windspeed = Swind[common_index]
print(f"Common wind speed (most likely) is: {common_windspeed:.2f}")

# ---------------------------
# Analysis for Reason 3: Transmission Behavior as Active Phase Ends
# ---------------------------
# Reason 3 suggests that when the active phase is nearly over,
# the optimal policy might favor transmitting the most common (aggregated) wind speed
# rather than the instantaneous sensor reading, even if the error (|φ - z|) is high.

# Select a few representative (φ, z) pairs (with b = full battery)
representative_pairs = [
    {"phi": 0.2, "z": 1.0},  # large error: sensor reading much lower than last transmitted
    {"phi": 1.0, "z": 0.2},  # large error: sensor reading much higher than last transmitted
    {"phi": 0.75, "z": 0.25} # moderate error
]

# For each representative pair, analyze the optimal action across active phase states (m = τ, τ-1, ..., 1)
results = []  # To collect table rows

for pair in representative_pairs:
    phi_val = pair["phi"]
    z_val = pair["z"]
    # Find indices in Swind for phi and z
    i_phi = np.where(np.isclose(Swind, phi_val))[0][0]
    i_z = np.where(np.isclose(Swind, z_val))[0][0]
    # Use full battery
    b_val = B
    
    phase_vals = []
    optimal_actions = []  # store the actual transmitted wind speed for m
    for m_val in range(tau, 0, -1):  # active phase: from τ down to 1
        action = policy_optimal[i_phi, i_z, b_val, m_val]
        # If action == -1, then no transmission is chosen.
        if action == -1:
            transmitted_value = np.nan  # mark as NaN since no transmission is applied
        else:
            transmitted_value = Swind[action]
        phase_vals.append(m_val)
        optimal_actions.append(transmitted_value)
        results.append({
            "phi": phi_val,
            "z": z_val,
            "m": m_val,
            "Optimal Action Index": action,
            "Transmitted Wind Speed": transmitted_value,
            "|phi - z|": abs(phi_val - z_val)
        })
    
    # Plot for this (phi, z) pair
    plt.figure()
    plt.plot(phase_vals, optimal_actions, 'o-', label="Optimal Transmitted Value")
    plt.axhline(y=common_windspeed, color='r', linestyle='--', label="Common Wind Speed")
    plt.xlabel("Remaining Active Phase (m)")
    plt.ylabel("Transmitted Wind Speed")
    plt.title(f"Optimal Action vs Active Phase for (phi, z) = ({phi_val}, {z_val})")
    plt.legend()
    plt.gca().invert_xaxis()  # Optional: so that m = τ is on the left (start) and m = 1 on the right (end)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ---------------------------
# Display the collected results as a DataFrame
# ---------------------------
df_results = pd.DataFrame(results)
print("\nOptimal Action Analysis for Different Active Phase States:")
print(df_results)

# run_value_function_sarsa.py

import numpy as np
from GymTraffic import GymTrafficEnv
from ValueFunctionSARSA import ValueFunctionSARSA

def main():
    env = GymTrafficEnv()
    beta = 0.997
    alpha = 0.1
    Nepisodes = 2000

    print(f"[START] Value-Function SARSA for {Nepisodes} episodes")
    policy = ValueFunctionSARSA(env, beta, Nepisodes, alpha)
    print("[DONE]  Training complete")

    np.save('policy3.npy', policy)
    print("[SAVED] policy3.npy")

if __name__ == "__main__":
    main()

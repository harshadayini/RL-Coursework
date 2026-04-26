import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from GymTraffic import GymTrafficEnv

def TestPolicy(env, policy):
    
    # Run one episode 
    state, _ = env.reset()
    terminated = False
    truncated = False

    r1_history = []
    r2_history = []
    actions = []
    t = 0

    while not (terminated or truncated):
        r1, r2, g, c = state
        # truncate queues >20 to 20 for indexing, as in training
        i1, i2 = min(r1, 20), min(r2, 20)

        # look up action from loaded policy
        a = int(policy[i1, i2, g, c])
        actions.append(a)

        # record queue lengths
        r1_history.append(r1)
        r2_history.append(r2)

        # step
        state, reward, terminated, truncated, _ = env.step(a)
        t += 1

    # Plot queue lengths 
    times = np.arange(t)
    plt.figure(figsize=(10,4))
    plt.plot(times, r1_history, label="Road 1 queue")
    plt.plot(times, r2_history, label="Road 2 queue")
    plt.xlabel("Time step")
    plt.ylabel("Queue length")
    plt.title("Queue lengths over one episode")
    plt.legend()
    plt.tight_layout()
    plt.show()

    #Compute and display statistics
    total_queues = np.array(r1_history) + np.array(r2_history)
    avg_total = total_queues.mean()
    print(f"Average total queue length over episode: {avg_total:.2f}")

    print("Actions taken (0=keep, 1=switch):")
    print(actions)


if __name__ == "__main__":
    env = GymTrafficEnv()
    
    #policy = np.load("policy1.npy")
    #policy = np.load("policy2.npy")
    policy = np.load("policy3.npy")

    TestPolicy(env, policy)
    env.close()

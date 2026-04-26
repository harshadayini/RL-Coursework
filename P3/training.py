# training.py

import numpy as np
import gymnasium as gym
from GymTraffic import GymTrafficEnv

# Shared hyperparams
Qmax         = 20       # truncate queues >20 for tabular methods
start_epsilon = 1.0
end_epsilon   = 0.05
decay_rate    = 0.995
nu            = 1e-3    # for softmax denominator

def get_epsilon(ep):
    return max(end_epsilon, start_epsilon * (decay_rate ** ep))

def SARSA(env, beta, Nepisodes, alpha):
    Q = np.zeros((Qmax+1, Qmax+1, 2, 11, 2))
    for ep in range(Nepisodes):
        if ep % 100 == 0:
            print(f"[SARSA] Episode {ep}/{Nepisodes}")
        eps = get_epsilon(ep)

        # 1) reset
        (r1, r2, g, c), _ = env.reset()
        r1, r2 = min(r1, Qmax), min(r2, Qmax)
        truncated = False

        # 2) choose initial action (with safety hold)
        if c < env.max_red:
            a = 0
        else:
            if np.random.rand() < eps:
                qv = Q[r1, r2, g, c, :]
                denom = nu + np.sum(np.abs(qv))
                w = np.exp(qv / denom)
                p = w / w.sum()
                a = np.random.choice([0, 1], p=p)
            else:
                a = int(np.argmax(Q[r1, r2, g, c, :]))

        # 3) TD loop
        while not truncated:
            (r1p, r2p, gp, cp), reward, _, truncated, _ = env.step(a)
            r1p, r2p = min(r1p, Qmax), min(r2p, Qmax)

            # next action
            if cp < env.max_red:
                a_p = 0
            else:
                if np.random.rand() < eps:
                    qv = Q[r1p, r2p, gp, cp, :]
                    denom = nu + np.sum(np.abs(qv))
                    w = np.exp(qv / denom)
                    p = w / w.sum()
                    a_p = np.random.choice([0, 1], p=p)
                else:
                    a_p = int(np.argmax(Q[r1p, r2p, gp, cp, :]))

            # update
            td_target = reward + beta * Q[r1p, r2p, gp, cp, a_p]
            Q[r1, r2, g, c, a] += alpha * (td_target - Q[r1, r2, g, c, a])

            # advance
            r1, r2, g, c, a = r1p, r2p, gp, cp, a_p

    # extract greedy policy with safety
    policy = np.zeros((Qmax+1, Qmax+1, 2, 11), dtype=int)
    for i1 in range(Qmax+1):
        for i2 in range(Qmax+1):
            for g in (0, 1):
                for c in range(11):
                    if c < env.max_red:
                        policy[i1, i2, g, c] = 0
                    else:
                        policy[i1, i2, g, c] = int(np.argmax(Q[i1, i2, g, c, :]))
    return policy

def ExpectedSARSA(env, beta, Nepisodes, alpha):
    Q = np.zeros((Qmax+1, Qmax+1, 2, 11, 2))
    for ep in range(Nepisodes):
        if ep % 100 == 0:
            print(f"[ExpSARSA] Episode {ep}/{Nepisodes}")
        eps = get_epsilon(ep)

        r1, r2, g, c = env.reset()[0]
        r1, r2 = min(r1, Qmax), min(r2, Qmax)
        truncated = False

        while not truncated:
            # choose action
            if c < env.max_red:
                a = 0
            else:
                if np.random.rand() < eps:
                    qv = Q[r1, r2, g, c, :]
                    denom = nu + np.sum(np.abs(qv))
                    w = np.exp(qv / denom)
                    p = w / w.sum()
                    a = np.random.choice([0, 1], p=p)
                else:
                    a = int(np.argmax(Q[r1, r2, g, c, :]))

            # step
            (r1p, r2p, gp, cp), reward, _, truncated, _ = env.step(a)
            r1p, r2p = min(r1p, Qmax), min(r2p, Qmax)

            # expected next-Q
            qv_next = Q[r1p, r2p, gp, cp, :]
            denom = nu + np.sum(np.abs(qv_next))
            w = np.exp(qv_next / denom)
            p = w / w.sum()
            exp_q = np.dot(p, qv_next)

            # update
            Q[r1, r2, g, c, a] += alpha * (reward + beta * exp_q - Q[r1, r2, g, c, a])

            r1, r2, g, c = r1p, r2p, gp, cp

    # extract policy
    policy = np.zeros((Qmax+1, Qmax+1, 2, 11), dtype=int)
    for i1 in range(Qmax+1):
        for i2 in range(Qmax+1):
            for g in (0,1):
                for c in range(11):
                    if c < env.max_red:
                        policy[i1,i2,g,c] = 0
                    else:
                        policy[i1,i2,g,c] = int(np.argmax(Q[i1,i2,g,c,:]))
    return policy

def ValueFunctionSARSA(env, beta, Nepisodes, alpha):
    V = np.zeros((Qmax+1, Qmax+1, 2, 11))
    for ep in range(Nepisodes):
        if ep % 100 == 0:
            print(f"[VF-SARSA] Episode {ep}/{Nepisodes}")
        eps = get_epsilon(ep)

        state, _ = env.reset()
        truncated = False

        while not truncated:
            r1, r2, g, c = state
            i1, i2 = min(r1, Qmax), min(r2, Qmax)

            # build one‐step lookahead Q from V
            Q = np.zeros(2)
            for a in (0,1):
                if a == 1 and c < env.max_red:
                    g_new, c_new = g, min(c+1, env.max_red)
                elif a == 1:
                    g_new, c_new = 1-g, 0
                else:
                    g_new, c_new = g, min(c+1, env.max_red)

                r_sa = -(r1 + r2)
                backup = 0.0
                for a1 in (0,1):
                    p_a1 = env.alpha[0] if a1 else 1-env.alpha[0]
                    for a2 in (0,1):
                        p_a2 = env.alpha[1] if a2 else 1-env.alpha[1]
                        if g_new==0:
                            p_d1 = env.green_depart
                            p_d2 = env.green_depart * (1 - c_new**2/100)
                        else:
                            p_d2 = env.green_depart
                            p_d1 = env.green_depart * (1 - c_new**2/100)
                        for d1 in (0,1):
                            p_d1_eff = p_d1 if d1 else 1-p_d1
                            for d2 in (0,1):
                                p_d2_eff = p_d2 if d2 else 1-p_d2
                                p_combo = p_a1*p_a2*p_d1_eff*p_d2_eff
                                r1p = np.clip(r1-d1+a1, 0, env.max_queue)
                                r2p = np.clip(r2-d2+a2, 0, env.max_queue)
                                backup += p_combo * V[min(r1p,Qmax), min(r2p,Qmax), g_new, c_new]
                Q[a] = r_sa + beta * backup

            # action selection
            if c < env.max_red:
                action = 0
            else:
                if np.random.rand() < eps:
                    denom = nu + np.sum(np.abs(Q))
                    w = np.exp(Q / denom)
                    p = w / w.sum()
                    action = np.random.choice([0,1], p=p)
                else:
                    action = int(np.argmax(Q))

            # step & update V
            next_state, reward, _, truncated, _ = env.step(action)
            r1p, r2p, gp, cp = next_state
            i1p, i2p = min(r1p,Qmax), min(r2p,Qmax)

            td_target = reward + beta * V[i1p, i2p, gp, cp]
            V[i1, i2, g, c] += alpha * (td_target - V[i1, i2, g, c])
            state = next_state

    # extract greedy policy
    policy = np.zeros((Qmax+1, Qmax+1, 2, 11), dtype=int)
    for i1 in range(Qmax+1):
        for i2 in range(Qmax+1):
            for g in (0,1):
                for c in range(11):
                    if c < env.max_red:
                        policy[i1,i2,g,c] = 0
                    else:
                        # rebuild Q one‐step lookahead (same as above)
                        Q = np.zeros(2)
                        for a in (0,1):
                            if a == 1 and c < env.max_red:
                                g_new, c_new = g, min(c+1, env.max_red)
                            elif a == 1:
                                g_new, c_new = 1-g, 0
                            else:
                                g_new, c_new = g, min(c+1, env.max_red)
                            r_sa = -(i1 + i2)
                            backup = 0.0
                            for a1 in (0,1):
                                p_a1 = env.alpha[0] if a1 else 1-env.alpha[0]
                                for a2 in (0,1):
                                    p_a2 = env.alpha[1] if a2 else 1-env.alpha[1]
                                    if g_new==0:
                                        p_d1 = env.green_depart
                                        p_d2 = env.green_depart * (1 - c_new**2/100)
                                    else:
                                        p_d2 = env.green_depart
                                        p_d1 = env.green_depart * (1 - c_new**2/100)
                                    for d1 in (0,1):
                                        p_d1_eff = p_d1 if d1 else 1-p_d1
                                        for d2 in (0,1):
                                            p_d2_eff = p_d2 if d2 else 1-p_d2
                                            p_combo = p_a1*p_a2*p_d1_eff*p_d2_eff
                                            r1pp = min(max(i1-d1+a1,0), Qmax)
                                            r2pp = min(max(i2-d2+a2,0), Qmax)
                                            backup += p_combo * V[r1pp, r2pp, g_new, c_new]
                            Q[a] = r_sa + beta * backup
                        policy[i1,i2,g,c] = int(np.argmax(Q))
    return policy

if __name__ == "__main__":
    env = GymTrafficEnv()

    Nepisodes, alpha, beta = 2000, 0.1, 0.997
    policy1 = SARSA(env, beta, Nepisodes, alpha)
    policy2 = ExpectedSARSA(env, beta, Nepisodes, alpha)
    policy3 = ValueFunctionSARSA(env, beta, Nepisodes, alpha)

    np.save("policy1.npy", policy1)
    np.save("policy2.npy", policy2)
    np.save("policy3.npy", policy3)

    env.close()

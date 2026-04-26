# training_with_convergence.py

import numpy as np
import gymnasium as gym
from GymTraffic import GymTrafficEnv

# Shared hyperparams
Qmax          = 20       # truncate queues >20 for tabular methods
start_epsilon = 1.0
end_epsilon   = 0.05
decay_rate    = 0.995
nu             = 1e-3    # for softmax denominator

def get_epsilon(ep):
    return max(end_epsilon, start_epsilon * (decay_rate ** ep))

def SARSA(env, beta, Nepisodes, alpha):
    Q = np.zeros((Qmax+1, Qmax+1, 2, 11, 2))
    for ep in range(1, Nepisodes+1):
        eps = get_epsilon(ep)
        (r1, r2, g, c), _ = env.reset()
        r1, r2 = min(r1, Qmax), min(r2, Qmax)
        truncated = False

        # choose initial action
        if c < env.max_red:
            a = 0
        else:
            if np.random.rand() < eps:
                qv = Q[r1, r2, g, c]
                denom = nu + np.sum(np.abs(qv))
                w = np.exp(qv / denom)
                p = w / w.sum()
                a = np.random.choice([0,1], p=p)
            else:
                a = int(np.argmax(Q[r1, r2, g, c]))

        total_updates = 0
        total_delta   = 0.0

        # TD loop
        while not truncated:
            (r1p, r2p, gp, cp), reward, _, truncated, _ = env.step(a)
            r1p, r2p = min(r1p, Qmax), min(r2p, Qmax)

            # next action
            if cp < env.max_red:
                a_p = 0
            else:
                if np.random.rand() < eps:
                    qv = Q[r1p, r2p, gp, cp]
                    denom = nu + np.sum(np.abs(qv))
                    w = np.exp(qv / denom)
                    p = w / w.sum()
                    a_p = np.random.choice([0,1], p=p)
                else:
                    a_p = int(np.argmax(Q[r1p, r2p, gp, cp]))

            # update
            old_q = Q[r1, r2, g, c, a]
            td_target = reward + beta * Q[r1p, r2p, gp, cp, a_p]
            delta = alpha * (td_target - old_q)
            Q[r1, r2, g, c, a] += delta

            total_updates += 1
            total_delta   += abs(delta)

            # advance
            r1, r2, g, c, a = r1p, r2p, gp, cp, a_p

        if ep % 100 == 0 or ep == Nepisodes:
            avg_update = total_delta / total_updates if total_updates>0 else 0.0
            print(f"[SARSA] Ep {ep}/{Nepisodes} – avg |ΔQ| = {avg_update:.5f}")

    # final summary
    print(f"[SARSA] Finished. mean Q-value = {Q.mean():.5f}, Q[0,0,0,0,0] = {Q[0,0,0,0,0]:.5f}")
    # extract greedy policy with safety
    policy = np.zeros((Qmax+1, Qmax+1, 2, 11), dtype=int)
    for i1 in range(Qmax+1):
        for i2 in range(Qmax+1):
            for g in (0,1):
                for c in range(11):
                    if c < env.max_red:
                        policy[i1,i2,g,c] = 0
                    else:
                        policy[i1,i2,g,c] = int(np.argmax(Q[i1,i2,g,c]))
    return policy

def ExpectedSARSA(env, beta, Nepisodes, alpha):
    Q = np.zeros((Qmax+1, Qmax+1, 2, 11, 2))
    for ep in range(1, Nepisodes+1):
        eps = get_epsilon(ep)
        r1, r2, g, c = env.reset()[0]
        r1, r2 = min(r1, Qmax), min(r2, Qmax)
        truncated = False

        total_updates = 0
        total_delta   = 0.0

        while not truncated:
            # choose action
            if c < env.max_red:
                a = 0
            else:
                if np.random.rand() < eps:
                    qv = Q[r1, r2, g, c]
                    denom = nu + np.sum(np.abs(qv))
                    w = np.exp(qv / denom)
                    p = w / w.sum()
                    a = np.random.choice([0,1], p=p)
                else:
                    a = int(np.argmax(Q[r1, r2, g, c]))

            (r1p, r2p, gp, cp), reward, _, truncated, _ = env.step(a)
            r1p, r2p = min(r1p, Qmax), min(r2p, Qmax)

            # compute expected next-Q
            qv_next = Q[r1p, r2p, gp, cp]
            denom   = nu + np.sum(np.abs(qv_next))
            w       = np.exp(qv_next/denom)
            p       = w / w.sum()
            exp_q   = np.dot(p, qv_next)

            # update
            old_q = Q[r1, r2, g, c, a]
            delta = alpha * (reward + beta * exp_q - old_q)
            Q[r1, r2, g, c, a] += delta

            total_updates += 1
            total_delta   += abs(delta)

            r1, r2, g, c = r1p, r2p, gp, cp

        if ep % 100 == 0 or ep == Nepisodes:
            avg_update = total_delta / total_updates if total_updates>0 else 0.0
            print(f"[ExpSARSA] Ep {ep}/{Nepisodes} – avg |ΔQ| = {avg_update:.5f}")

    print(f"[ExpSARSA] Finished. mean Q-value = {Q.mean():.5f}, Q[0,0,0,0,0] = {Q[0,0,0,0,0]:.5f}")
    policy = np.zeros((Qmax+1, Qmax+1, 2, 11), dtype=int)
    for i1 in range(Qmax+1):
        for i2 in range(Qmax+1):
            for g in (0,1):
                for c in range(11):
                    if c < env.max_red:
                        policy[i1,i2,g,c] = 0
                    else:
                        policy[i1,i2,g,c] = int(np.argmax(Q[i1,i2,g,c]))
    return policy

def ValueFunctionSARSA(env, beta, Nepisodes, alpha):
    V = np.zeros((Qmax+1, Qmax+1, 2, 11))
    for ep in range(1, Nepisodes+1):
        eps = get_epsilon(ep)
        state, _ = env.reset()
        truncated = False

        total_updates = 0
        total_delta   = 0.0

        while not truncated:
            r1, r2, g, c = state
            i1, i2 = min(r1, Qmax), min(r2, Qmax)

            # one-step lookahead
            Qvals = np.zeros(2)
            for a in (0,1):
                # compute next (g_new, c_new)
                if a==1 and c<env.max_red:
                    g_new, c_new = g, min(c+1, env.max_red)
                elif a==1:
                    g_new, c_new = 1-g, 0
                else:
                    g_new, c_new = g, min(c+1, env.max_red)

                r_sa = -(r1+r2)
                backup = 0.0
                # sum over a1,a2,d1,d2
                for a1 in (0,1):
                    p_a1 = env.alpha[0] if a1 else 1-env.alpha[0]
                    for a2 in (0,1):
                        p_a2 = env.alpha[1] if a2 else 1-env.alpha[1]
                        # departure probs
                        if g_new==0:
                            p_d1 = env.green_depart
                            p_d2 = env.green_depart*(1 - c_new**2/100)
                        else:
                            p_d2 = env.green_depart
                            p_d1 = env.green_depart*(1 - c_new**2/100)
                        for d1 in (0,1):
                            p_d1_eff = p_d1 if d1 else 1-p_d1
                            for d2 in (0,1):
                                p_d2_eff = p_d2 if d2 else 1-p_d2
                                p_combo = p_a1*p_a2*p_d1_eff*p_d2_eff
                                r1p = np.clip(r1-d1+a1,   0, Qmax)
                                r2p = np.clip(r2-d2+a2,   0, Qmax)
                                backup += p_combo * V[r1p, r2p, g_new, c_new]
                Qvals[a] = r_sa + beta * backup

            # select action
            if c < env.max_red:
                action = 0
            else:
                if np.random.rand() < eps:
                    denom = nu + np.sum(np.abs(Qvals))
                    w     = np.exp(Qvals/denom)
                    p     = w/w.sum()
                    action = np.random.choice([0,1], p=p)
                else:
                    action = int(np.argmax(Qvals))

            # step & update V
            next_state, reward, _, truncated, _ = env.step(action)
            r1p, r2p, gp, cp = next_state
            i1p, i2p = min(r1p, Qmax), min(r2p, Qmax)
            old_v = V[i1, i2, g, c]
            td_target = reward + beta * V[i1p, i2p, gp, cp]
            delta = alpha * (td_target - old_v)
            V[i1, i2, g, c] += delta

            total_updates += 1
            total_delta   += abs(delta)

            state = next_state

        if ep % 100 == 0 or ep == Nepisodes:
            avg_update = total_delta / total_updates if total_updates>0 else 0.0
            print(f"[VF-SARSA] Ep {ep}/{Nepisodes} – avg |ΔV| = {avg_update:.5f}")

    print(f"[VF-SARSA] Finished. mean V-value = {V.mean():.5f}, V[0,0,0,0] = {V[0,0,0,0]:.5f}")
    policy = np.zeros((Qmax+1, Qmax+1, 2, 11), dtype=int)
    for i1 in range(Qmax+1):
        for i2 in range(Qmax+1):
            for g in (0,1):
                for c in range(11):
                    if c < env.max_red:
                        policy[i1,i2,g,c] = 0
                    else:
                        # re-compute one-step lookahead
                        Qvals = np.zeros(2)
                        for a in (0,1):
                            if a==1 and c<env.max_red:
                                g_new, c_new = g, min(c+1, env.max_red)
                            elif a==1:
                                g_new, c_new = 1-g, 0
                            else:
                                g_new, c_new = g, min(c+1, env.max_red)
                            r_sa = -(i1+i2)
                            backup = 0.0
                            for a1 in (0,1):
                                p_a1 = env.alpha[0] if a1 else 1-env.alpha[0]
                                for a2 in (0,1):
                                    p_a2 = env.alpha[1] if a2 else 1-env.alpha[1]
                                    if g_new==0:
                                        p_d1 = env.green_depart
                                        p_d2 = env.green_depart*(1 - c_new**2/100)
                                    else:
                                        p_d2 = env.green_depart
                                        p_d1 = env.green_depart*(1 - c_new**2/100)
                                    for d1 in (0,1):
                                        p_d1_eff = p_d1 if d1 else 1-p_d1
                                        for d2 in (0,1):
                                            p_d2_eff = p_d2 if d2 else 1-p_d2
                                            p_combo = p_a1*p_a2*p_d1_eff*p_d2_eff
                                            r1pp = min(max(i1-d1+a1,0), Qmax)
                                            r2pp = min(max(i2-d2+a2,0), Qmax)
                                            backup += p_combo * V[r1pp, r2pp, g_new, c_new]
                            Qvals[a] = r_sa + beta * backup
                        policy[i1,i2,g,c] = int(np.argmax(Qvals))
    return policy

if __name__ == "__main__":
    env = GymTrafficEnv()
    Nepisodes, alpha, beta = 2000, 0.1, 0.997

    print("=== Training SARSA ===")
    policy1 = SARSA(env, beta, Nepisodes, alpha)

    print("\n=== Training Expected SARSA ===")
    policy2 = ExpectedSARSA(env, beta, Nepisodes, alpha)

    print("\n=== Training Value-Function SARSA ===")
    policy3 = ValueFunctionSARSA(env, beta, Nepisodes, alpha)

    np.save("policy1.npy", policy1)
    np.save("policy2.npy", policy2)
    np.save("policy3.npy", policy3)
    env.close()

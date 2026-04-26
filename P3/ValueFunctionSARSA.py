# ValueFunctionSARSA.py

import numpy as np

def ValueFunctionSARSA(env, beta, Nepisodes, alpha):
    """
    Section 5.3: Value‐Function SARSA
    Model‐based one‐step lookahead action selection, TD update on V, queue truncation at 20.
    Enforces safety constraint and uses exact exploration formula:
      P(a) ∝ exp( q(s,a) / (ν + ∑_{a'} |q(s,a')| ) )
    """
    # 1) Initialize V[r1,r2,g,c] for r1,r2∈0..20, g∈{0,1}, c∈0..10
    V = np.zeros((21, 21, 2, 11))
    nu = 1e-3  # small constant in denominator of softmax

    for ep in range(Nepisodes):
        if ep % 100 == 0:
            print(f"Episode {ep}/{Nepisodes}")
        epsilon = max(0.1, 1.0 - ep / Nepisodes)

        state, _ = env.reset()
        truncated = False

        while not truncated:
            r1, r2, g, c = state
            i1, i2 = min(r1, 20), min(r2, 20)

            # 2) One‐step lookahead
            Q = np.zeros(2)
            for a in (0, 1):
                # light transition with safety hold
                if a == 1 and c < env.max_red:
                    g_new, c_new = g, min(c + 1, env.max_red)
                elif a == 1:
                    g_new, c_new = 1 - g, 0
                else:
                    g_new, c_new = g, min(c + 1, env.max_red)

                # immediate reward
                r_sa = -(r1 + r2)

                # expected next-value under model
                backup = 0.0
                for a1 in (0, 1):
                    p_a1 = env.alpha[0] if a1 else 1 - env.alpha[0]
                    for a2 in (0, 1):
                        p_a2 = env.alpha[1] if a2 else 1 - env.alpha[1]
                        # departure probabilities
                        if g_new == 0:
                            p_d1 = env.green_depart
                            p_d2 = env.green_depart * (1 - c_new**2 / 100)
                        else:
                            p_d2 = env.green_depart
                            p_d1 = env.green_depart * (1 - c_new**2 / 100)

                        for d1 in (0, 1):
                            p_d1_eff = p_d1 if d1 else 1 - p_d1
                            for d2 in (0, 1):
                                p_d2_eff = p_d2 if d2 else 1 - p_d2
                                p_combo = p_a1 * p_a2 * p_d1_eff * p_d2_eff
                                r1p = np.clip(r1 - d1 + a1, 0, env.max_queue)
                                r2p = np.clip(r2 - d2 + a2, 0, env.max_queue)
                                backup += p_combo * V[min(r1p,20), min(r2p,20), g_new, c_new]

                Q[a] = r_sa + beta * backup

            # 3) Action selection with safety constraint
            if c < env.max_red:
                action = 0
            else:
                if np.random.rand() < epsilon:
                    # Exploration using the specified formula
                    denom = nu + np.sum(np.abs(Q))
                    weights = np.exp(Q / denom)
                    probs = weights / weights.sum()
                    action = np.random.choice([0, 1], p=probs)
                else:
                    # Greedy action
                    action = int(np.argmax(Q))

            # 4) Step the environment
            next_state, reward, _, truncated, _ = env.step(action)
            r1p, r2p, gp, cp = next_state
            i1p, i2p = min(r1p,20), min(r2p,20)

            # 5) TD update on V
            delta = reward + beta * V[i1p, i2p, gp, cp] - V[i1, i2, g, c]
            V[i1, i2, g, c] += alpha * delta

            state = next_state

    # 6) Extract final greedy policy (with same safety logic)
    policy = np.zeros((21, 21, 2, 11), dtype=int)
    for i1 in range(21):
        for i2 in range(21):
            for g in (0, 1):
                for c in range(11):
                    Q = np.zeros(2)
                    for a in (0, 1):
                        if a == 1 and c < env.max_red:
                            g_new, c_new = g, min(c + 1, env.max_red)
                        elif a == 1:
                            g_new, c_new = 1 - g, 0
                        else:
                            g_new, c_new = g, min(c + 1, env.max_red)

                        r_sa = -(i1 + i2)
                        backup = 0.0
                        for a1 in (0, 1):
                            p_a1 = env.alpha[0] if a1 else 1 - env.alpha[0]
                            for a2 in (0, 1):
                                p_a2 = env.alpha[1] if a2 else 1 - env.alpha[1]
                                if g_new == 0:
                                    p_d1 = env.green_depart
                                    p_d2 = env.green_depart * (1 - c_new**2 / 100)
                                else:
                                    p_d2 = env.green_depart
                                    p_d1 = env.green_depart * (1 - c_new**2 / 100)
                                for d1 in (0, 1):
                                    p_d1_eff = p_d1 if d1 else 1 - p_d1
                                    for d2 in (0, 1):
                                        p_d2_eff = p_d2 if d2 else 1 - p_d2
                                        p_combo = p_a1 * p_a2 * p_d1_eff * p_d2_eff
                                        r1p = min(max(i1 - d1 + a1, 0), 20)
                                        r2p = min(max(i2 - d2 + a2, 0), 20)
                                        backup += p_combo * V[r1p, r2p, g_new, c_new]
                        Q[a] = r_sa + beta * backup

                    # enforce safety
                    if c < env.max_red:
                        policy[i1, i2, g, c] = 0
                    else:
                        policy[i1, i2, g, c] = int(np.argmax(Q))

    return policy

import random
import time

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    random.seed(seed)
    dim = len(bounds)
    # initialize wolves
    wolves = [[random.uniform(b[0], b[1]) for b in bounds] for _ in range(pop_size)]
    def score(x):
        return obj_func(x)
    start = time.time()
    # alpha, beta, delta
    alpha = beta = delta = None
    alpha_score = beta_score = delta_score = -1e9
    for it in range(iterations):
        for w in wolves:
            s = score(w)
            if s > alpha_score:
                delta_score, delta = beta_score, beta
                beta_score, beta = alpha_score, alpha
                alpha_score, alpha = s, w.copy()
            elif s > beta_score:
                delta_score, delta = beta_score, beta
                beta_score, beta = s, w.copy()
            elif s > delta_score:
                delta_score, delta = s, w.copy()
        a = 2.0*(1 - it/iterations)
        new_wolves = []
        for w in wolves:
            new_pos = []
            for d in range(dim):
                r1 = random.random(); r2 = random.random()
                A1 = 2*a*r1 - a
                C1 = 2*r2
                D_alpha = abs(C1*alpha[d] - w[d])
                X1 = alpha[d] - A1*D_alpha

                r1 = random.random(); r2 = random.random()
                A2 = 2*a*r1 - a
                C2 = 2*r2
                D_beta = abs(C2*beta[d] - w[d])
                X2 = beta[d] - A2*D_beta

                r1 = random.random(); r2 = random.random()
                A3 = 2*a*r1 - a
                C3 = 2*r2
                D_delta = abs(C3*delta[d] - w[d])
                X3 = delta[d] - A3*D_delta

                nx = (X1+X2+X3)/3.0
                nx = max(bounds[d][0], min(bounds[d][1], nx))
                new_pos.append(nx)
            new_wolves.append(new_pos)
        wolves = new_wolves
    total_time = time.time()-start
    return {'best_x': alpha, 'best_fitness': alpha_score, 'time': total_time}

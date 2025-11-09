import random
import time

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    random.seed(seed)
    dim = len(bounds)
    # init
    xs = [[random.uniform(b[0], b[1]) for b in bounds] for _ in range(pop_size)]
    vs = [[0.0]*dim for _ in range(pop_size)]
    pbest = xs.copy()
    pbest_scores = [None]*pop_size
    gbest = None
    gbest_score = None

    start = time.time()
    for it in range(iterations):
        for i,x in enumerate(xs):
            if pbest_scores[i] is None:
                score = obj_func(x)
                pbest_scores[i] = score
                if gbest is None or score > gbest_score:
                    gbest = x.copy(); gbest_score = score
            else:
                score = obj_func(x)
                if score > pbest_scores[i]:
                    pbest[i] = x.copy(); pbest_scores[i] = score
                if score > gbest_score:
                    gbest = x.copy(); gbest_score = score
        # update velocities
        for i in range(pop_size):
            for d in range(dim):
                r1 = random.random(); r2 = random.random()
                w = 0.7
                c1 = c2 = 1.4
                vs[i][d] = w*vs[i][d] + c1*r1*(pbest[i][d]-xs[i][d]) + c2*r2*(gbest[d]-xs[i][d])
                xs[i][d] += vs[i][d]
                # clamp
                xs[i][d] = max(bounds[d][0], min(bounds[d][1], xs[i][d]))
    total_time = time.time()-start
    return {'best_x': gbest, 'best_fitness': gbest_score, 'time': total_time}

import random
import math
import time

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    random.seed(seed)
    dim = len(bounds)
    fireflies = [[random.uniform(b[0], b[1]) for b in bounds] for _ in range(pop_size)]
    light = [None]*pop_size
    gamma = 1.0
    beta0 = 1.0
    start = time.time()
    for it in range(iterations):
        for i in range(pop_size):
            if light[i] is None:
                light[i] = obj_func(fireflies[i])
        for i in range(pop_size):
            for j in range(pop_size):
                if light[j] > light[i]:
                    rij = math.sqrt(sum((fireflies[i][d]-fireflies[j][d])**2 for d in range(dim)))
                    beta = beta0*math.exp(-gamma*(rij**2))
                    new = [fireflies[i][d] + beta*(fireflies[j][d]-fireflies[i][d]) + 0.01*random.uniform(-1,1)*(bounds[d][1]-bounds[d][0]) for d in range(dim)]
                    # clamp
                    for d in range(dim):
                        new[d] = max(bounds[d][0], min(bounds[d][1], new[d]))
                    new_fit = obj_func(new)
                    if new_fit > light[i]:
                        fireflies[i] = new; light[i] = new_fit
    best_idx = max(range(pop_size), key=lambda i: light[i])
    total_time = time.time()-start
    return {'best_x': fireflies[best_idx], 'best_fitness': light[best_idx], 'time': total_time}

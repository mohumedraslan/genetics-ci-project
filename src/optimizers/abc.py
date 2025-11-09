import random
import time

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    random.seed(seed)
    dim = len(bounds)
    # initialize food sources
    foods = [[random.uniform(b[0], b[1]) for b in bounds] for _ in range(pop_size)]
    fitness = [None]*pop_size
    trials = [0]*pop_size
    start = time.time()
    for it in range(iterations):
        # employed bees
        for i in range(pop_size):
            if fitness[i] is None:
                fitness[i] = obj_func(foods[i])
            k = random.choice([j for j in range(pop_size) if j!=i])
            phi = random.uniform(-1,1)
            new = foods[i].copy()
            j = random.randrange(dim)
            new[j] = foods[i][j] + phi*(foods[i][j]-foods[k][j])
            # clamp
            new[j] = max(bounds[j][0], min(bounds[j][1], new[j]))
            new_fit = obj_func(new)
            if new_fit > fitness[i]:
                foods[i] = new; fitness[i] = new_fit; trials[i]=0
            else:
                trials[i]+=1
        # onlooker bees (roulette selection)
        total_fit = sum([f if f is not None and f>0 else 1e-6 for f in fitness])
        for _ in range(pop_size):
            r = random.random()*total_fit
            cum = 0
            idx = 0
            for i,f in enumerate(fitness):
                cum += (f if f is not None and f>0 else 1e-6)
                if cum >= r:
                    idx = i; break
            k = random.choice([j for j in range(pop_size) if j!=idx])
            phi = random.uniform(-1,1)
            new = foods[idx].copy()
            j = random.randrange(dim)
            new[j] = foods[idx][j] + phi*(foods[idx][j]-foods[k][j])
            new[j] = max(bounds[j][0], min(bounds[j][1], new[j]))
            new_fit = obj_func(new)
            if new_fit > fitness[idx]:
                foods[idx]=new; fitness[idx]=new_fit; trials[idx]=0
            else:
                trials[idx]+=1
        # scout
        for i,t in enumerate(trials):
            if t > 5:
                foods[i] = [random.uniform(b[0], b[1]) for b in bounds]
                fitness[i] = obj_func(foods[i]); trials[i]=0
    best_idx = max(range(pop_size), key=lambda i: fitness[i])
    total_time = time.time()-start
    return {'best_x': foods[best_idx], 'best_fitness': fitness[best_idx], 'time': total_time}

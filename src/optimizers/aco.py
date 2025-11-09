import random
import time
import math

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    # Simple continuous ACO-like search using pheromone-weighted sampling
    random.seed(seed)
    dim = len(bounds)
    pheromone = [[1.0 for _ in range(10)] for __ in range(dim)]
    def sample():
        x = []
        for d in range(dim):
            # discretize into 10 slots
            probs = pheromone[d]
            s = sum(probs)
            r = random.random()*s
            cum = 0
            idx = 0
            for i,p in enumerate(probs):
                cum += p
                if cum >= r:
                    idx = i; break
            val = bounds[d][0] + (idx+random.random())/10.0*(bounds[d][1]-bounds[d][0])
            x.append(val)
        return x

    best = None
    best_score = -1e9
    start = time.time()
    for it in range(iterations):
        samples = [sample() for _ in range(pop_size)]
        scores = [obj_func(s) for s in samples]
        # update pheromone: reinforce top 3
        ranked = sorted(list(zip(samples, scores)), key=lambda z: z[1], reverse=True)
        for d in range(dim):
            # evaporate
            for k in range(10):
                pheromone[d][k] *= 0.9
        for rnk in range(min(3, len(ranked))):
            svec, sc = ranked[rnk]
            for d in range(dim):
                slot = int((svec[d]-bounds[d][0])/(bounds[d][1]-bounds[d][0]+1e-12)*10)
                slot = max(0, min(9, slot))
                pheromone[d][slot] += (3-rnk)
            if sc > best_score:
                best_score = sc; best = svec
    total_time = time.time()-start
    return {'best_x': best, 'best_fitness': best_score, 'time': total_time}

import random
import math
import copy
import time

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    random.seed(seed)
    dim = len(bounds)
    # initialize
    pop = []
    for _ in range(pop_size):
        individual = [random.uniform(b[0], b[1]) for b in bounds]
        pop.append({'x': individual, 'fitness': None})

    def evaluate(ind):
        if ind['fitness'] is None:
            ind['fitness'] = obj_func(ind['x'])
        return ind['fitness']

    best = None
    start = time.time()
    for it in range(iterations):
        # evaluate
        for ind in pop:
            evaluate(ind)
        pop.sort(key=lambda z: z['fitness'], reverse=True)
        if best is None or pop[0]['fitness'] > best['fitness']:
            best = copy.deepcopy(pop[0])
        # selection (tournament)
        new_pop = [best]
        while len(new_pop) < pop_size:
            a, b = random.sample(pop, 2)
            parent1 = a if a['fitness'] > b['fitness'] else b
            c, d = random.sample(pop, 2)
            parent2 = c if c['fitness'] > d['fitness'] else d
            # crossover
            cx = []
            pt = random.randint(1, dim-1)
            for i in range(dim):
                if i < pt:
                    cx.append(parent1['x'][i])
                else:
                    cx.append(parent2['x'][i])
            # mutation
            if random.random() < 0.2:
                mi = random.randint(0, dim-1)
                cx[mi] += random.gauss(0, 0.1*(bounds[mi][1]-bounds[mi][0]))
                cx[mi] = max(bounds[mi][0], min(bounds[mi][1], cx[mi]))
            new_pop.append({'x': cx, 'fitness': None})
        pop = new_pop
    total_time = time.time()-start
    return {'best_x': best['x'], 'best_fitness': best['fitness'], 'time': total_time}

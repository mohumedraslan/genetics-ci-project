import random
import time

# FCGWO: simplified wrapper around GWO
from .gwo import optimize as gwo_opt

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    return gwo_opt(obj_func, bounds, pop_size=pop_size, iterations=iterations, seed=seed)

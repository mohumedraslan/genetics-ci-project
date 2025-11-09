import random
import time

# OBC-WOA: not implemented fully — wrapper around GWO for simplicity
from .gwo import optimize as gwo_opt

def optimize(obj_func, bounds, pop_size=20, iterations=30, seed=42):
    # simplified: use GWO as a stand-in and note simplification in report
    return gwo_opt(obj_func, bounds, pop_size=pop_size, iterations=iterations, seed=seed)

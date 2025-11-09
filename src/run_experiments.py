"""
Run experiments for NN and CNN hyperparameter optimization using multiple metaheuristics.

Quick start (after creating virtualenv):
    pip install -r requirements.txt
    python src/run_experiments.py

Notes:
 - For runtime reasons this script uses a subset of MNIST training set by default (10000 examples).
 - Population=20, iterations=30 by default as requested.
"""
import os
import json
import time
import math
import random
from functools import partial

import torch

from train_utils import set_seed, get_dataloaders, FeedForwardNet, SimpleCNN, build_optimizer, evaluate, train_epoch

import optimizers

RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
set_seed(SEED)

POP_SIZE = 20
ITERATIONS = 30

# default smaller subset to keep runs reasonable; note in report
SUBSET_TRAIN = 10000

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def encode_nn_vector(x):
    # x: [lr (log10), batch_idx, n_hidden_layers, hidden_units (log2?), dropout, opt_idx]
    lr = 10**x[0]
    batch_choices = [32,64,128]
    batch = batch_choices[int(round(x[1]))%len(batch_choices)]
    n_hidden = int(round(x[2]))
    n_hidden = max(1, min(3, n_hidden))
    hidden_units = int(round(x[3]))
    hidden_units = max(32, min(512, hidden_units))
    dropout = max(0.0, min(0.5, x[4]))
    opt = int(round(x[5]))%2
    return dict(lr=lr, batch_size=batch, n_hidden_layers=n_hidden, hidden_units=hidden_units, dropout=dropout, opt=opt)

def encode_cnn_vector(x):
    lr = 10**x[0]
    batch_choices = [32,64,128]
    batch = batch_choices[int(round(x[1]))%len(batch_choices)]
    n_conv = int(round(x[2])); n_conv = max(1,min(3,n_conv))
    filters = int(round(x[3])); filters = max(16,min(128,filters))
    kernel = 3 if int(round(x[4]))%2==0 else 5
    dropout = max(0.0,min(0.5,x[5]))
    opt = int(round(x[6]))%2
    return dict(lr=lr, batch_size=batch, n_conv_layers=n_conv, filters_per_layer=filters, kernel_size=kernel, dropout=dropout, opt=opt)

def make_bounds_nn():
    # lr in log10: -4..-1
    return [(-4, -1), (0,2), (1,3), (32,512), (0.0,0.5), (0,1)]

def make_bounds_cnn():
    return [(-4, -1), (0,2), (1,3), (16,128), (0,1), (0.0,0.5), (0,1)]

def evaluate_candidate_nn(xvec, epochs=5, subset=SUBSET_TRAIN, seed=SEED):
    hp = encode_nn_vector(xvec)
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=hp['batch_size'], subset_train=subset, val_split=0.2, seed=seed)
    model = FeedForwardNet(n_hidden_layers=hp['n_hidden_layers'], hidden_units=hp['hidden_units'], dropout=hp['dropout']).to(DEVICE)
    optim = build_optimizer(model, hp['opt'], hp['lr'])
    for e in range(epochs):
        train_epoch(model, train_loader, optim, DEVICE)
    val_loss, val_acc = evaluate(model, val_loader, DEVICE)
    return val_acc

def evaluate_candidate_cnn(xvec, epochs=5, subset=SUBSET_TRAIN, seed=SEED):
    hp = encode_cnn_vector(xvec)
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=hp['batch_size'], subset_train=subset, val_split=0.2, seed=seed)
    model = SimpleCNN(n_conv_layers=hp['n_conv_layers'], filters_per_layer=hp['filters_per_layer'], kernel_size=hp['kernel_size'], dropout=hp['dropout']).to(DEVICE)
    optim = build_optimizer(model, hp['opt'], hp['lr'])
    for e in range(epochs):
        train_epoch(model, train_loader, optim, DEVICE)
    val_loss, val_acc = evaluate(model, val_loader, DEVICE)
    return val_acc

def run_algorithm_for_model(algo_name, algo_func, model_type):
    print(f"Running {algo_name} for {model_type}")
    if model_type == 'nn':
        bounds = make_bounds_nn()
        obj = lambda x: evaluate_candidate_nn(x)
    else:
        bounds = make_bounds_cnn()
        obj = lambda x: evaluate_candidate_cnn(x)
    start = time.time()
    res = algo_func(obj, bounds, pop_size=POP_SIZE, iterations=ITERATIONS, seed=SEED)
    total_time = time.time()-start
    res['time'] = total_time
    # decode best
    if model_type == 'nn':
        res['best_hp'] = encode_nn_vector(res['best_x'])
    else:
        res['best_hp'] = encode_cnn_vector(res['best_x'])
    return res

def retrain_and_evaluate(model_type, best_hp, epochs=15, subset=SUBSET_TRAIN):
    if model_type == 'nn':
        hp = best_hp
        train_loader, val_loader, test_loader = get_dataloaders(batch_size=hp['batch_size'], subset_train=subset, val_split=0.2, seed=SEED)
        model = FeedForwardNet(n_hidden_layers=hp['n_hidden_layers'], hidden_units=hp['hidden_units'], dropout=hp['dropout']).to(DEVICE)
    else:
        hp = best_hp
        train_loader, val_loader, test_loader = get_dataloaders(batch_size=hp['batch_size'], subset_train=subset, val_split=0.2, seed=SEED)
        model = SimpleCNN(n_conv_layers=hp['n_conv_layers'], filters_per_layer=hp['filters_per_layer'], kernel_size=hp['kernel_size'], dropout=hp['dropout']).to(DEVICE)
    optim = build_optimizer(model, hp['opt'], hp['lr'])
    for e in range(epochs):
        train_epoch(model, train_loader, optim, DEVICE)
    test_loss, test_acc = evaluate(model, test_loader, DEVICE)
    return dict(test_accuracy=test_acc)

def main():
    algorithms = {
        'GA': optimizers.ga_optimize,
        'PSO': optimizers.pso_optimize,
        'GWO': optimizers.gwo_optimize,
        'ABC': optimizers.abc_optimize,
        'Firefly': optimizers.firefly_optimize,
        'ACO': optimizers.aco_optimize,
        'OBC-WOA': optimizers.obc_woa_optimize,
        'FCR': optimizers.fcr_optimize,
        'FCGWO': optimizers.fcgwo_optimize,
    }
    summary = {}
    for model_type in ['nn', 'cnn']:
        summary[model_type] = {}
        for name, func in algorithms.items():
            res = run_algorithm_for_model(name, func, model_type)
            # retrain best
            retrain_res = retrain_and_evaluate(model_type, res['best_hp'])
            res.update(retrain_res)
            res['population_size'] = POP_SIZE
            res['iterations'] = ITERATIONS
            res['subset_train'] = SUBSET_TRAIN
            # save
            fname = os.path.join(RESULTS_DIR, f"{model_type}_{name}.json")
            with open(fname, 'w') as f:
                json.dump(res, f, indent=2)
            summary[model_type][name] = res
    # save summary
    with open(os.path.join(RESULTS_DIR, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('Done. Results saved to results/')

if __name__ == '__main__':
    main()

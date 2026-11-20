from common import run_experiment


for weight_decay in (0.0, 1e-4, 1e-3, 1e-2):
    run_experiment("weight_decay", weight_decay, weight_decay=weight_decay)

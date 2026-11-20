from common import run_experiment


for te_layers in (1, 2, 3):
    run_experiment("te_layers", te_layers, te_layers=te_layers)

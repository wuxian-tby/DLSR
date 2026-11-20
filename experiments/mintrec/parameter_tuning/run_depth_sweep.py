from common import run_experiment


for depth in (2, 3, 5):
    run_experiment("depth", depth, depth=depth)

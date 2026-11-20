from common import run_experiment


for learning_rate in (1e-5, 2e-5, 5e-5):
    run_experiment("learning_rate", learning_rate, learning_rate=learning_rate)

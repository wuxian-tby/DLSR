from common import run_experiment


for dropout_prob in (0.1, 0.3, 0.5):
    run_experiment("dropout", dropout_prob, dropout_prob=dropout_prob)

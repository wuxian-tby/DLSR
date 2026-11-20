from common import run_experiment


for num_heads in (4, 8, 16):
    run_experiment("num_heads", num_heads, num_heads=num_heads)

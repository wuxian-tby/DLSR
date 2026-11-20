from common import run_experiment


for num_latents in (3, 5, 8, 12):
    run_experiment("num_latents", num_latents, num_latents=num_latents)

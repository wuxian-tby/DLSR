# MIntRec2-30 Parameter Tuning

Configuration:

```text
dataset=mintrec2_30
num_labels=30
text_length=65
acoustic_length=992
visual_length=475
```

Available sweeps: `d_l`, learning rate, `num_latents`, Perceiver depth,
attention heads, Transformer layers, dropout, and weight decay.

Example:

```powershell
python experiments/mintrec2_30/parameter_tuning/run_d_l_sweep.py
```

Run the combined grid (1 configurations per seed):

```powershell
python experiments/mintrec2_30/parameter_tuning/run_combined_grid.py --run
```

Use the validation Macro-F1 in `best_validation.valid_f1` in the JSON log to compare configurations. Report the test metrics after selecting the configuration.
The default seeds in `common.py` are 0 through 9.

# MIntRec2 Parameter Tuning

Configuration:

```text
dataset=mintrec2
num_labels=31
text_length=76
acoustic_length=992
visual_length=475
```

Available sweeps: `d_l`, learning rate, `num_latents`, Perceiver depth,
attention heads, Transformer layers, dropout, and weight decay.

Example:

```powershell
python experiments/mintrec2/parameter_tuning/run_d_l_sweep.py
```

Run the combined grid (24 configurations per seed):

```powershell
python experiments/mintrec2/parameter_tuning/run_combined_grid.py --run
```

Use the validation Macro-F1 in `best_validation.valid_f1` in the JSON log to compare configurations. Report the test metrics after selecting the configuration.
The default seeds in `common.py` are (0, 4, 9).

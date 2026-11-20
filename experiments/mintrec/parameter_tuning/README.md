# MIntRec Parameter Tuning

Configuration:

```text
dataset=mintrec
num_labels=20
text_length=37
acoustic_length=479
visual_length=225
reference_d_l=1024
reference_num_latents=32
reference_learning_rate=2e-5
reference_dropout=0.5
reference_weight_decay=0.30
```

Available sweeps: `d_l`, learning rate, `num_latents`, Perceiver depth,
attention heads, Transformer layers, dropout, and weight decay.

The multi-parameter grid covers `d_l`, `num_latents`, learning rate, dropout,
and weight decay. Depth, attention heads, and Transformer layers use the
reference values from `common.py`. Inspect the number of combinations without
training:

```powershell
python experiments/mintrec/parameter_tuning/run_combined_grid.py
```

Run a manageable slice, for example combinations 0 through 19:

```powershell
python experiments/mintrec/parameter_tuning/run_combined_grid.py --run --start 0 --end 20
```

Use `--max-runs` to cap the number of experiments in a slice.

Example:

```powershell
python experiments/mintrec/parameter_tuning/run_d_l_sweep.py
```

Use the validation Macro-F1 in `best_validation.valid_f1` in the JSON log to compare configurations. Report the test metrics after selecting the configuration.
The default seeds in `common.py` are (0,).

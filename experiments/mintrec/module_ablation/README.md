# DLSR Ablations on MIntRec

These variants use the same data, alignment settings, and base hyperparameters.

```text
A: Full model + CE
B: A without Perceiver (adaptive average pooling replacement)
C: A without DLSR-AF (unweighted mean replacement)
D: A without four-view fusion (classify pooled fused_z)
E: A + Prototype Loss
F: A + Auxiliary Classification Loss on the Fused View
G: A + Prototype Loss + Auxiliary Classification Loss on the Fused View
```

Run all experiments:

```powershell
python experiments/mintrec/module_ablation/run_all.py
```

Change `SEEDS` in `common.py` to control repeated runs. MIntRec uses 20
classes and full lengths `37 / 479 / 225`.

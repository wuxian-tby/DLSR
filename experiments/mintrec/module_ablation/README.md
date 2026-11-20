# MIntRec Unified Ablation

All experiments use CTC alignment and the same dataset/model hyperparameters.

```text
A: Full model + CE
B: A without Perceiver (adaptive average pooling replacement)
C: A without GDAF (unweighted mean replacement)
D: A without four-view fusion (classify pooled fused_z)
E: A + Prototype Loss
F: A + GDAF Auxiliary Classification Loss
G: A + Prototype Loss + GDAF Auxiliary Classification Loss
```

Run all experiments:

```powershell
python experiments/mintrec/module_ablation/run_all.py
```

Change `SEEDS` in `common.py` to control repeated runs. MIntRec uses 20
classes and full lengths `37 / 479 / 225`.

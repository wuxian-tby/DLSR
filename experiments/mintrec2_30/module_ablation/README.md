# MIntRec2-30 Unified Ablation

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
python experiments/mintrec2_30/module_ablation/run_all.py
```

Change `SEEDS` in `common.py` to control repeated runs. MIntRec2-30 uses 30
classes and full lengths `65 / 992 / 475`.

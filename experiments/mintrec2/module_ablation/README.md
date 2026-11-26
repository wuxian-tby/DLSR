# DLSR Ablations on MIntRec2.0 (31 classes)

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
python experiments/mintrec2/module_ablation/run_all.py
```

Change `SEEDS` in `common.py` to control repeated runs. MIntRec2 uses 31
classes and full lengths `76 / 992 / 475`.

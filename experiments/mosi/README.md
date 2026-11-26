# CMU-MOSI Classification Launchers

These launchers train classifiers for two or seven sentiment classes. The paper evaluates CMU-MOSI with a task-specific regression head and training objective.

```text
2-class: negative (< 0) vs non-negative (>= 0)
7-class: round and clip sentiment scores to -3, -2, -1, 0, 1, 2, 3
```

```powershell
python experiments/mosi/train_2class.py
python experiments/mosi/train_7class.py
```

Change `SEEDS` in `common.py` to `tuple(range(10))` for seeds 0-9.

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATASET = "mintrec2_30"
NUM_LABELS = 30
TEXT_LENGTH = 65
ACOUSTIC_LENGTH = 992
VISUAL_LENGTH = 475
SEEDS = (0,1,2,3,4,5,6,7,8,9)


# Run d_l first, then update these reference values with the best validation Macro-F1 settings
# before starting the remaining one-factor sweeps.
REFERENCE_D_L = 256
REFERENCE_NUM_LATENTS = 5
REFERENCE_DEPTH = 5
REFERENCE_LEARNING_RATE = 2e-5
REFERENCE_DROPOUT = 0.5
REFERENCE_NUM_HEADS = 8
REFERENCE_TE_LAYERS = 2
REFERENCE_WEIGHT_DECAY = 1e-4


def _value_name(value):
    return str(value).replace(".", "p").replace("-", "m")


def run_experiment(
    parameter,
    value,
    *,
    d_l=REFERENCE_D_L,
    num_latents=REFERENCE_NUM_LATENTS,
    depth=REFERENCE_DEPTH,
    learning_rate=REFERENCE_LEARNING_RATE,
    dropout_prob=REFERENCE_DROPOUT,
    num_heads=REFERENCE_NUM_HEADS,
    te_layers=REFERENCE_TE_LAYERS,
    weight_decay=REFERENCE_WEIGHT_DECAY,
    seeds=SEEDS,
):
    if d_l % num_heads != 0:
        raise ValueError(f"d_l={d_l} must be divisible by num_heads={num_heads}")

    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    name = f"{parameter}_{_value_name(value)}"
    output_root = Path("outputs") / DATASET / "parameter_tuning" / name
    for seed in seeds:
        seed_root = output_root / f"seed_{seed}"
        cmd = [
            sys.executable,
            "train.py",
            "--dataset", DATASET,
            "--num_labels", str(NUM_LABELS),
            "--model", "bert-large-uncased",
            "--bert_path", "./BERT_LARGE_EN/",
            "--seed", str(seed),
            "--text_length", str(TEXT_LENGTH),
            "--acoustic_length", str(ACOUSTIC_LENGTH),
            "--visual_length", str(VISUAL_LENGTH),
            "--use_ctc_align", "true",
            "--require_full_sequences", "true",
            "--print_test_confusion_matrix", "true",
            "--d_l", str(d_l),
            "--latent_dim", str(d_l),
            "--num_latents", str(num_latents),
            "--depth", str(depth),
            "--learning_rate", str(learning_rate),
            "--wd", str(weight_decay),
            "--n_epochs", "100",
            "--te_layers", str(te_layers),
            "--train_batch_size", "16",
            "--dev_batch_size", "8",
            "--test_batch_size", "8",
            "--early_stop_patience", "10",
            "--best_metric", "valid_f1",
            "--dropout_prob", str(dropout_prob),
            "--num_heads", str(num_heads),
            "--attn_dropout", "0.1",
            "--relu_dropout", "0.0",
            "--res_dropout", "0.1",
            "--prototype_loss_weight", "0.0",
            "--gdaf_aux_loss_weight", "0.0",
            "--log_dir", str(seed_root / "logs"),
            "--save_path", str(seed_root / "checkpoints"),
        ]
        print(
            "Running BERT-large parameter tuning: "
            f"{parameter}={value}, seed={seed}, d_l={d_l}, "
            f"num_latents={num_latents}, depth={depth}, "
            f"lr={learning_rate}, dropout={dropout_prob}, "
            f"heads={num_heads}, te_layers={te_layers}, wd={weight_decay}"
        )
        subprocess.run(cmd, cwd=ROOT, check=True)


def run_d_l(d_l):
    run_experiment("d_l", d_l, d_l=d_l)

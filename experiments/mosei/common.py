import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (0,)


def run_experiment(num_classes, seeds=SEEDS):
    if num_classes not in (2, 7):
        raise ValueError("num_classes must be 2 or 7")
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    output_root = Path("outputs") / "mosei" / f"{num_classes}class"
    for seed in seeds:
        cmd = [
            sys.executable,
            "train.py",
            "--dataset", "mosei",
            "--sentiment_classes", str(num_classes),
            "--model", "bert-large-uncased",
            "--bert_path", "./BERT_LARGE_EN/",
            "--seed", str(seed),
            "--text_length", "64",
            "--acoustic_length", "50",
            "--visual_length", "50",
            "--use_ctc_align", "true",
            "--require_full_sequences", "true",
            "--d_l", "1024",
            "--latent_dim", "1024",
            "--num_latents", "32",
            "--depth", "5",
            "--num_heads", "8",
            "--te_layers", "2",
            "--learning_rate", "1e-5",
            "--wd", "0.05",
            "--dropout_prob", "0.1",
            "--attn_dropout", "0.1",
            "--relu_dropout", "0.0",
            "--res_dropout", "0.1",
            "--n_epochs", "100",
            "--train_batch_size", "16",
            "--dev_batch_size", "8",
            "--test_batch_size", "8",
            "--early_stop_patience", "10",
            "--best_metric", "valid_f1",
            "--prototype_loss_weight", "0.0",
            "--gdaf_aux_loss_weight", "0.0",
            "--print_test_confusion_matrix", "true",
            "--log_dir", str(output_root / "logs"),
            "--save_path", str(output_root / "checkpoints"),
        ]
        print(f"Running MOSEI {num_classes}-class classification, seed={seed}")
        subprocess.run(cmd, cwd=ROOT, check=True)

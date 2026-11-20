import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASET = "mintrec2_to_mintrec"
SEEDS = tuple(range(10))


def main():
    for seed in SEEDS:
        output_root = Path("outputs") / DATASET / "train" / f"seed_{seed}"
        cmd = [
            sys.executable,
            "train.py",
            "--dataset", DATASET,
            "--num_labels", "20",
            "--model", "bert-large-uncased",
            "--bert_path", "./BERT_LARGE_EN/",
            "--seed", str(seed),
            "--text_length", "76",
            "--acoustic_length", "992",
            "--visual_length", "475",
            "--use_ctc_align", "true",
            "--require_full_sequences", "true",
            "--print_test_confusion_matrix", "true",
            "--best_metric", "valid_f1",
            "--d_l", "1024",
            "--latent_dim", "1024",
            "--num_latents", "32",
            "--depth", "5",
            "--learning_rate", "1e-5",
            "--wd", "0.05",
            "--n_epochs", "100",
            "--te_layers", "2",
            "--train_batch_size", "32",
            "--dev_batch_size", "8",
            "--test_batch_size", "8",
            "--early_stop_patience", "10",
            "--dropout_prob", "0.2",
            "--num_heads", "8",
            "--attn_dropout", "0.0",
            "--relu_dropout", "0.0",
            "--res_dropout", "0.0",
            "--prototype_loss_weight", "0.0",
            "--gdaf_aux_loss_weight", "0.0",
            "--log_dir", str(output_root / "logs"),
            "--save_path", str(output_root / "checkpoints"),
        ]
        print(f"Running {DATASET} with seed={seed}")
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

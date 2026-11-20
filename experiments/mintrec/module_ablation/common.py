import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATASET = "mintrec"
NUM_LABELS = 20
TEXT_LENGTH = 37
ACOUSTIC_LENGTH = 479
VISUAL_LENGTH = 225
SEEDS = (0,1,2,3,4,5,6,7,8,9)


def run_experiment(
    name,
    use_perceiver=True,
    use_gdaf=True,
    use_four_view_fusion=True,
    prototype_loss_weight=0.0,
    gdaf_aux_loss_weight=0.0,
    d_l=1024,
    num_latents=32,
    learning_rate=1e-5,
    dropout_prob=0.1,
    weight_decay=0.05,
    seeds=SEEDS,
):
    train_script = "train.py"
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    output_root = Path("outputs") / DATASET / "module_ablation" / name
    for seed in seeds:
        seed_root = output_root / f"seed_{seed}"
        cmd = [
            sys.executable,
            train_script,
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
            "--depth", "5",
            "--learning_rate", str(learning_rate),
            "--wd", str(weight_decay),
            "--n_epochs", "100",
            "--te_layers", "2",
            "--train_batch_size", "16",
            "--dev_batch_size", "8",
            "--test_batch_size", "8",
            "--early_stop_patience", "10",
            "--best_metric", "valid_f1",
            "--dropout_prob", str(dropout_prob),
            "--num_heads", "8",
            "--attn_dropout", "0.1",
            "--relu_dropout", "0.0",
            "--res_dropout", "0.1",
            "--prototype_loss_weight", str(prototype_loss_weight),
            "--gdaf_aux_loss_weight", str(gdaf_aux_loss_weight),
            "--use_perceiver", str(use_perceiver).lower(),
            "--use_gdaf", str(use_gdaf).lower(),
            "--use_four_view_fusion", str(use_four_view_fusion).lower(),
            "--log_dir", str(seed_root / "logs"),
            "--save_path", str(seed_root / "checkpoints"),
        ]
        print(
            f"Running BERT-large module ablation: {name}, seed={seed}, "
            f"d_l={d_l}, num_latents={num_latents}, lr={learning_rate}, "
            f"dropout={dropout_prob}, wd={weight_decay}, "
            f"perceiver={use_perceiver}, gdaf={use_gdaf}, "
            f"four_view={use_four_view_fusion}, "
            f"prototype={prototype_loss_weight}, aux={gdaf_aux_loss_weight}"
        )
        subprocess.run(cmd, cwd=ROOT, check=True)

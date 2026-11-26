import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASET = "mintrec2_30_9"
NUM_LABELS = 9
TEXT_LENGTH = 65
ACOUSTIC_LENGTH = 992
VISUAL_LENGTH = 475


def parse_seeds(value):
    seeds = tuple(int(seed.strip()) for seed in value.split(",") if seed.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("seeds must contain at least one integer")
    return seeds


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("yes", "true", "t", "y", "1"):
        return True
    if lowered in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DLSR on the MIntRec2.0-Directive9 subset."
    )
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0"))
    parser.add_argument("--d_l", type=int, default=1024)
    parser.add_argument("--num_latents", type=int, default=32)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--dropout_prob", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--te_layers", type=int, default=2)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--dev_batch_size", type=int, default=8)
    parser.add_argument("--test_batch_size", type=int, default=8)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument(
        "--best_metric",
        choices=[
            "valid_loss",
            "valid_acc",
            "valid_f1",
            "valid_macro_f1",
            "valid_weighted_f1",
        ],
        default="valid_f1",
    )
    parser.add_argument("--save_strategy", choices=["best", "last", "all", "none"], default="none")
    parser.add_argument("--use_perceiver", type=str2bool, default=True)
    parser.add_argument("--use_gdaf", type=str2bool, default=True)
    parser.add_argument("--use_four_view_fusion", type=str2bool, default=True)
    parser.add_argument("--prototype_loss_weight", type=float, default=0.0)
    parser.add_argument("--gdaf_aux_loss_weight", type=float, default=0.0)
    parser.add_argument("--print_test_confusion_matrix", type=str2bool, default=True)
    parser.add_argument("--print_test_classification_report", type=str2bool, default=True)
    parser.add_argument("--print_gdaf_weight_distribution", type=str2bool, default=True)
    parser.add_argument("--save_test_predictions", type=str2bool, default=False)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def run(args):
    if args.d_l % args.num_heads != 0:
        raise ValueError(f"d_l={args.d_l} must be divisible by num_heads={args.num_heads}")

    train_script = "train.py"
    name = (
        f"dl{args.d_l}_lat{args.num_latents}_lr{args.learning_rate:g}"
        f"_drop{args.dropout_prob:g}_wd{args.weight_decay:g}"
    ).replace(".", "p")

    for seed in args.seeds:
        output_root = Path("outputs") / DATASET / "train" / name / f"seed_{seed}"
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
            "--print_test_confusion_matrix", str(args.print_test_confusion_matrix).lower(),
            "--print_test_classification_report", str(args.print_test_classification_report).lower(),
            "--print_gdaf_weight_distribution", str(args.print_gdaf_weight_distribution).lower(),
            "--save_test_predictions", str(args.save_test_predictions).lower(),
            "--d_l", str(args.d_l),
            "--latent_dim", str(args.d_l),
            "--num_latents", str(args.num_latents),
            "--depth", str(args.depth),
            "--learning_rate", str(args.learning_rate),
            "--wd", str(args.weight_decay),
            "--n_epochs", str(args.n_epochs),
            "--te_layers", str(args.te_layers),
            "--train_batch_size", str(args.train_batch_size),
            "--dev_batch_size", str(args.dev_batch_size),
            "--test_batch_size", str(args.test_batch_size),
            "--early_stop_patience", str(args.early_stop_patience),
            "--best_metric", args.best_metric,
            "--dropout_prob", str(args.dropout_prob),
            "--num_heads", str(args.num_heads),
            "--attn_dropout", "0.1",
            "--relu_dropout", "0.0",
            "--res_dropout", "0.1",
            "--prototype_loss_weight", str(args.prototype_loss_weight),
            "--gdaf_aux_loss_weight", str(args.gdaf_aux_loss_weight),
            "--use_perceiver", str(args.use_perceiver).lower(),
            "--use_gdaf", str(args.use_gdaf).lower(),
            "--use_four_view_fusion", str(args.use_four_view_fusion).lower(),
            "--save_strategy", args.save_strategy,
            "--log_dir", str(output_root / "logs"),
            "--save_path", str(output_root / "checkpoints"),
        ]
        print(
            f"Training {DATASET}: seed={seed}, config={name}, "
            f"best_metric={args.best_metric}"
        )
        if args.dry_run:
            print(" ".join(cmd))
        else:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    run(parse_args())

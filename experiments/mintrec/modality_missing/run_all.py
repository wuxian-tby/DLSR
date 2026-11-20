import argparse
from itertools import product
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE_DATASET = "mintrec"
ASR_DATASET = "mintrec_va"
NUM_LABELS = 20
TEXT_LENGTH = 41
ACOUSTIC_LENGTH = 479
VISUAL_LENGTH = 225

MODALITY_COMBINATIONS = {
    "L": {
        "dataset": BASE_DATASET,
        "available_modalities": "l",
        "name": "text",
    },
    "A": {
        "dataset": ASR_DATASET,
        "available_modalities": "la",
        "name": "acoustic_asr_text",
    },
    "V": {
        "dataset": BASE_DATASET,
        "available_modalities": "v",
        "name": "visual",
    },
    "LA": {
        "dataset": BASE_DATASET,
        "available_modalities": "la",
        "name": "text_acoustic",
    },
    "LV": {
        "dataset": BASE_DATASET,
        "available_modalities": "lv",
        "name": "text_visual",
    },
    "AV": {
        "dataset": ASR_DATASET,
        "available_modalities": "lav",
        "name": "acoustic_visual_asr_text",
    },
    "LAV": {
        "dataset": BASE_DATASET,
        "available_modalities": "lav",
        "name": "text_acoustic_visual",
    },
}


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("yes", "true", "t", "y", "1"):
        return True
    if lowered in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}")


def parse_seeds(value):
    if value is None:
        return (0,)
    seeds = tuple(int(seed.strip()) for seed in value.split(",") if seed.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("seeds must contain at least one integer")
    return seeds


def parse_combinations(value):
    combinations = tuple(item.strip().upper() for item in value.split(",") if item.strip())
    invalid = [item for item in combinations if item not in MODALITY_COMBINATIONS]
    if invalid:
        valid = ", ".join(MODALITY_COMBINATIONS)
        raise argparse.ArgumentTypeError(
            f"Invalid combination(s): {', '.join(invalid)}. Valid values: {valid}"
        )
    if not combinations:
        raise argparse.ArgumentTypeError("At least one modality combination is required")
    return combinations


def build_parser(default_combinations=None):
    parser = argparse.ArgumentParser(
        description="Run MIntRec missing-modality experiments with BERT-large GDAF."
    )
    if default_combinations is None:
        parser.add_argument(
            "--combinations",
            type=parse_combinations,
            default=parse_combinations("L,A,V,LA,LV,AV,LAV"),
            help="comma-separated combinations to run: L,A,V,LA,LV,AV,LAV",
        )
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0"))
    parser.add_argument("--d_l", type=int, default=1024)
    parser.add_argument("--num_latents", type=int, default=32)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--dropout_prob", type=float, default=0.1)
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
    parser.add_argument("--use_perceiver", type=str2bool, default=True)
    parser.add_argument("--use_gdaf", type=str2bool, default=True)
    parser.add_argument("--use_four_view_fusion", type=str2bool, default=True)
    parser.add_argument("--prototype_loss_weight", type=float, default=0.0)
    parser.add_argument("--gdaf_aux_loss_weight", type=float, default=0.0)
    parser.add_argument("--use_ctc_align", type=str2bool, default=True)
    parser.add_argument("--require_full_sequences", type=str2bool, default=True)
    parser.add_argument("--print_test_confusion_matrix", type=str2bool, default=True)
    parser.add_argument("--print_normalized_test_confusion_matrix", type=str2bool, default=False)
    parser.add_argument("--print_test_classification_report", type=str2bool, default=False)
    parser.add_argument("--print_gdaf_weight_distribution", type=str2bool, default=True)
    parser.add_argument("--save_test_predictions", type=str2bool, default=False)
    parser.add_argument("--record_training_efficiency", type=str2bool, default=False)
    parser.add_argument(
        "--save_strategy",
        choices=["best", "last", "all", "none"],
        default="none",
    )
    parser.add_argument("--output_suffix", default="")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if default_combinations is not None:
        args.combinations = tuple(default_combinations)
    if args.d_l % args.num_heads != 0:
        raise ValueError(f"d_l={args.d_l} must be divisible by num_heads={args.num_heads}")
    return args


def value_name(value):
    if isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    return text.replace(".", "p").replace("-", "m").replace("+", "")


def parameter_suffix(key, value):
    short_names = {
        "d_l": "dl",
        "num_latents": "lat",
        "depth": "dep",
        "learning_rate": "lr",
        "dropout_prob": "drop",
        "weight_decay": "wd",
        "num_heads": "heads",
        "te_layers": "tel",
        "n_epochs": "ep",
        "train_batch_size": "trainbs",
        "dev_batch_size": "devbs",
        "test_batch_size": "testbs",
    }
    return f"{short_names.get(key, key)}{value_name(value)}"


def is_sweep_value(key, value):
    if key in {"name", "output_suffix", "seeds"}:
        return False
    if isinstance(value, (str, bytes)):
        return False
    return isinstance(value, (list, tuple))


def expand_parameter_config(parameter_config):
    config = dict(parameter_config)
    sweep_items = [
        (key, tuple(value))
        for key, value in config.items()
        if is_sweep_value(key, value)
    ]
    for key, values in sweep_items:
        if not values:
            raise ValueError(f"Parameter sweep for {key} must not be empty")
        config.pop(key)
    if not sweep_items:
        return [config]

    expanded_configs = []
    sweep_keys = [key for key, _ in sweep_items]
    sweep_values = [values for _, values in sweep_items]
    for selected_values in product(*sweep_values):
        expanded_config = dict(config)
        suffix = "_".join(
            parameter_suffix(key, value)
            for key, value in zip(sweep_keys, selected_values)
        )
        expanded_config["name"] = "_".join(
            part for part in (config.get("name", ""), suffix) if part
        )
        for key, value in zip(sweep_keys, selected_values):
            expanded_config[key] = value
        expanded_configs.append(expanded_config)
    return expanded_configs


def apply_parameter_config(base_args, parameter_config):
    args = argparse.Namespace(**vars(base_args))
    config = dict(parameter_config)
    config_name = config.pop("name", "")
    config_suffix = config.pop("output_suffix", "")
    for key, value in config.items():
        if not hasattr(args, key):
            raise ValueError(f"Unknown parameter config key: {key}")
        setattr(args, key, value)
    suffix_parts = [args.output_suffix, config_name, config_suffix]
    args.output_suffix = "_".join(part for part in suffix_parts if part)
    if args.d_l % args.num_heads != 0:
        raise ValueError(f"d_l={args.d_l} must be divisible by num_heads={args.num_heads}")
    return args


def output_name(combination_key, combination_name, suffix):
    name = f"{combination_key}_{combination_name}"
    if suffix:
        safe_suffix = suffix.replace(" ", "_").replace("/", "_").replace("\\", "_")
        name = f"{name}_{safe_suffix}"
    return name


def run_modality_experiment(combination_key, args):
    combination_config = MODALITY_COMBINATIONS[combination_key]
    dataset = combination_config["dataset"]
    modalities = combination_config["available_modalities"]
    combination_name = combination_config["name"]
    name = output_name(combination_key, combination_name, args.output_suffix)
    output_root = Path("outputs") / BASE_DATASET / "modality_missing" / name
    train_script = "train.py"

    for seed in args.seeds:
        cmd = [
            sys.executable,
            train_script,
            "--dataset", dataset,
            "--num_labels", str(NUM_LABELS),
            "--model", "bert-large-uncased",
            "--bert_path", "./BERT_LARGE_EN/",
            "--seed", str(seed),
            "--text_length", str(TEXT_LENGTH),
            "--acoustic_length", str(ACOUSTIC_LENGTH),
            "--visual_length", str(VISUAL_LENGTH),
            "--available_modalities", modalities,
            "--use_ctc_align", str(args.use_ctc_align).lower(),
            "--require_full_sequences", str(args.require_full_sequences).lower(),
            "--print_test_confusion_matrix", str(args.print_test_confusion_matrix).lower(),
            "--print_normalized_test_confusion_matrix",
            str(args.print_normalized_test_confusion_matrix).lower(),
            "--print_test_classification_report",
            str(args.print_test_classification_report).lower(),
            "--print_gdaf_weight_distribution",
            str(args.print_gdaf_weight_distribution).lower(),
            "--save_test_predictions", str(args.save_test_predictions).lower(),
            "--record_training_efficiency", str(args.record_training_efficiency).lower(),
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
            f"Running MIntRec missing-modality experiment: {name}, "
            f"dataset={dataset}, available_modalities={modalities}, seed={seed}, "
            f"d_l={args.d_l}, num_latents={args.num_latents}, depth={args.depth}, "
            f"lr={args.learning_rate}, dropout={args.dropout_prob}, "
            f"heads={args.num_heads}, te_layers={args.te_layers}, wd={args.weight_decay}"
        )
        if args.dry_run:
            print(" ".join(cmd))
        else:
            subprocess.run(cmd, cwd=ROOT, check=True)


def main(default_combinations=None, parameter_configs=None):
    args = build_parser(default_combinations)
    if parameter_configs is None:
        configured_args = [args]
    else:
        configured_args = [
            apply_parameter_config(args, expanded_config)
            for parameter_config in parameter_configs
            for expanded_config in expand_parameter_config(parameter_config)
        ]
    for combination_key in args.combinations:
        for run_args in configured_args:
            run_modality_experiment(combination_key, run_args)


if __name__ == "__main__":
    main()

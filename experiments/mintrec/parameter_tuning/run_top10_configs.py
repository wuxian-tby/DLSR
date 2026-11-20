import argparse

from common import run_experiment


TOP10_CONFIGS = (
    {"learning_rate": 2e-5, "dropout_prob": 0.5, "weight_decay": 0.30},
    {"learning_rate": 1e-5, "dropout_prob": 0.1, "weight_decay": 0.05},
    {"learning_rate": 1e-5, "dropout_prob": 0.5, "weight_decay": 0.30},
    {"learning_rate": 2e-5, "dropout_prob": 0.5, "weight_decay": 0.05},
    {"learning_rate": 1e-5, "dropout_prob": 0.5, "weight_decay": 0.20},
    {"learning_rate": 1e-5, "dropout_prob": 0.1, "weight_decay": 0.30},
    {"learning_rate": 2e-5, "dropout_prob": 0.2, "weight_decay": 0.10},
    {"learning_rate": 1e-5, "dropout_prob": 0.2, "weight_decay": 0.10},
    {"learning_rate": 2e-5, "dropout_prob": 0.2, "weight_decay": 0.01},
    {"learning_rate": 1e-5, "dropout_prob": 0.2, "weight_decay": 0.30},
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the ten best MIntRec parameter configurations."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="actually start training; without this flag only print configurations",
    )
    return parser.parse_args()


def value_name(rank, config):
    return (
        f"top{rank}"
        f"_lr{config['learning_rate']}"
        f"_drop{config['dropout_prob']}"
        f"_wd{config['weight_decay']}"
    )


if __name__ == "__main__":
    args = parse_args()
    print(f"Selected top configurations: {len(TOP10_CONFIGS)}")

    for rank, config in enumerate(TOP10_CONFIGS, start=1):
        print(
            f"Top {rank}: "
            + ", ".join(f"{name}={value}" for name, value in config.items())
        )
        if args.run:
            run_experiment(
                "top10",
                value_name(rank, config),
                d_l=1024,
                num_latents=32,
                **config,
            )

    if not args.run:
        print("Dry run only. Add --run to start training.")

import argparse
from itertools import product

from common import run_experiment


PARAMETER_GRID = {
    "d_l": (1024,),
    "num_latents": (32,),
    "learning_rate": (1e-5, 2e-5),
    "dropout_prob": (0.01, 0.1, 0.2),
    "weight_decay": (0.01, 0.05, 0.10, 0.20),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a Cartesian-product grid over multiple MIntRec2 parameters."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="actually start training; without this flag only print the grid summary",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max-runs", type=int, default=None)
    return parser.parse_args()


def build_combinations():
    names = tuple(PARAMETER_GRID)
    return [
        dict(zip(names, values))
        for values in product(*(PARAMETER_GRID[name] for name in names))
    ]


def value_name(config):
    return (
        f"dl{config['d_l']}"
        f"_lat{config['num_latents']}"
        f"_lr{config['learning_rate']}"
        f"_drop{config['dropout_prob']}"
        f"_wd{config['weight_decay']}"
    )


if __name__ == "__main__":
    args = parse_args()
    combinations = build_combinations()
    end = len(combinations) if args.end is None else min(args.end, len(combinations))
    selected = combinations[args.start:end]
    if args.max_runs is not None:
        selected = selected[:args.max_runs]

    print(f"Full-grid combinations: {len(combinations)}")
    print(f"Selected index range: [{args.start}, {end})")
    print(f"Selected runs: {len(selected)}")

    if not args.run:
        print("Dry run only. Add --run to start training.")
    else:
        for offset, config in enumerate(selected, start=args.start):
            print(
                f"Combined-grid experiment {offset + 1}/{len(combinations)}: "
                + ", ".join(f"{name}={value}" for name, value in config.items())
            )
            run_experiment(
                "combined_grid",
                value_name(config),
                **config,
            )

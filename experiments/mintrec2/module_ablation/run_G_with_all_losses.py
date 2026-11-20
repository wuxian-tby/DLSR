from common import run_experiment


if __name__ == "__main__":
    run_experiment(
        name="G_with_all_losses",
        prototype_loss_weight=0.1,
        gdaf_aux_loss_weight=0.2,
    )

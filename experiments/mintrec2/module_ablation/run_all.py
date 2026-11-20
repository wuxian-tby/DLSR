from common import run_experiment


EXPERIMENTS = [
    ("A_full_ce", True, True, True, 0.0, 0.0),
    ("B_without_perceiver", False, True, True, 0.0, 0.0),
    ("C_without_gdaf", True, False, True, 0.0, 0.0),
    ("D_without_four_view", True, True, False, 0.0, 0.0),
    ("E_with_prototype", True, True, True, 0.1, 0.0),
    ("F_with_auxiliary", True, True, True, 0.0, 0.2),
    ("G_with_all_losses", True, True, True, 0.1, 0.2),
]


if __name__ == "__main__":
    for (
        name,
        use_perceiver,
        use_gdaf,
        use_four_view_fusion,
        prototype_weight,
        aux_weight,
    ) in EXPERIMENTS:
        run_experiment(
            name=name,
            use_perceiver=use_perceiver,
            use_gdaf=use_gdaf,
            use_four_view_fusion=use_four_view_fusion,
            prototype_loss_weight=prototype_weight,
            gdaf_aux_loss_weight=aux_weight,
        )

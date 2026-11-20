import torch
import torch.nn.functional as F


def effective_number_weights(class_counts, beta, device):
    counts = torch.as_tensor(class_counts, dtype=torch.float, device=device)
    effective_numbers = 1.0 - torch.pow(beta, counts.clamp_min(1.0))
    weights = (1.0 - beta) / effective_numbers.clamp_min(1e-12)
    return weights / weights.mean()


def class_balanced_prototype_loss(
    features,
    labels,
    prototypes,
    class_counts,
    temperature=0.1,
    beta=0.999,
):
    features = F.normalize(features, dim=-1)
    prototypes = F.normalize(prototypes, dim=-1)
    prototype_logits = features @ prototypes.transpose(0, 1)
    prototype_logits = prototype_logits / temperature
    class_weights = effective_number_weights(
        class_counts,
        beta=beta,
        device=features.device,
    )
    return F.cross_entropy(prototype_logits, labels, weight=class_weights)

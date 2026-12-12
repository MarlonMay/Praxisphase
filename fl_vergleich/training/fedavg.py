import torch


def fed_avg(client_models, sample_counts):
    """Average client model states in proportion to their training sample counts."""
    if not client_models:
        raise ValueError("FedAvg needs at least one client model.")
    if len(sample_counts) != len(client_models) or any(count < 0 for count in sample_counts):
        raise ValueError("Provide one nonnegative sample count per client model.")
    total_samples = sum(sample_counts)
    if total_samples == 0:
        raise ValueError("FedAvg needs at least one training sample.")

    client_weights = [count / total_samples for count in sample_counts]
    avg_weights = {}
    for key, parameter in client_models[0].items():
        dtype = parameter.dtype if parameter.is_floating_point() or parameter.is_complex() else None
        averaged = torch.zeros_like(parameter, dtype=dtype or torch.get_default_dtype())
        for model, weight in zip(client_models, client_weights):
            if weight:
                averaged.add_(model[key], alpha=weight)
        avg_weights[key] = averaged

    return avg_weights

import torch

def fed_avg(client_models):
    """
    Aggregiert eine Liste von Client-Modellen (state_dicts)
    mittels Federated Averaging.
    """

    avg_weights = {}

    # initialisiere mit erstem Modell
    for key in client_models[0].keys():
        avg_weights[key] = torch.zeros_like(client_models[0][key])

    # summiere alle Modelle
    for client_model in client_models:
        for key in avg_weights.keys():
            avg_weights[key] += client_model[key]

    # Mittelwert bilden
    for key in avg_weights.keys():
        avg_weights[key] = avg_weights[key] / len(client_models)

    return avg_weights

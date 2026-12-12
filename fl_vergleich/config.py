from types import SimpleNamespace


# The pilot preserves the original reference run budget. Select the full budget
# with "python main.py --profile benchmark".
NUM_CLIENTS = 5
ROUNDS = 5
LOCAL_EPOCHS = 2
SEEDS = (42, 43)
SEED = SEEDS[0]
PARTITION_TYPE = "iid"
DIRICHLET_ALPHA = 0.5
VALIDATION_FRACTION = 0.10
VALIDATION_SEED = 42
PLATEAU_THRESHOLDS = (0.01, 0.02, 0.05)
BATCH_SIZE = 32
LEARNING_RATE = 0.001
ADAM_OPTIONS = dict(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False)
DEVICE = "cuda"


def get_config(profile="pilot", *, split=None, alpha=None, seeds=None):
    budgets = {
        "pilot": (NUM_CLIENTS, ROUNDS, LOCAL_EPOCHS, SEEDS),
        "benchmark": (10, 20, 10, (42, 43, 44, 45, 46)),
    }
    clients, rounds, epochs, default_seeds = budgets[profile]
    seeds = tuple(default_seeds if seeds is None else seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(
        not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in seeds
    ):
        raise ValueError("Provide distinct integer seeds between 0 and 2**32 - 1.")
    return SimpleNamespace(
        NUM_CLIENTS=clients, ROUNDS=rounds, LOCAL_EPOCHS=epochs,
        SEEDS=seeds, SEED=seeds[0], PARTITION_TYPE=split or PARTITION_TYPE,
        DIRICHLET_ALPHA=DIRICHLET_ALPHA if alpha is None else alpha,
        VALIDATION_FRACTION=VALIDATION_FRACTION, VALIDATION_SEED=VALIDATION_SEED,
        BATCH_SIZE=BATCH_SIZE, LEARNING_RATE=LEARNING_RATE,
        ADAM_OPTIONS=ADAM_OPTIONS.copy(), PLATEAU_THRESHOLDS=PLATEAU_THRESHOLDS,
        DEVICE=DEVICE, DATA_PIPELINE="mnist-prepared-tensors-v1",
    )

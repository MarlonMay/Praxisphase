import torch
import numpy as np
import random
import config

def set_seed(seed=config.SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

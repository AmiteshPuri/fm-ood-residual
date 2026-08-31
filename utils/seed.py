"""Reproducible seeding.

Seed is a first-class experimental axis here: every robustness claim is
reported as mean +/- CI over several seeds (the spec insists on this -- a
3% difference inside run-to-run noise is not a result), so the seed used
is always recorded in each run's metadata.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> torch.Generator:
    """Seed Python / NumPy / Torch (CPU + CUDA); return a seeded Generator for loaders."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen

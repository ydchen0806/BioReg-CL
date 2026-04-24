"""Factory for building continual learning methods."""

import torch
import torch.nn as nn

from .base import BaseContinualLearner
from .bioreg import BioReg
from .ewc import EWC
from .si import SI
from .mas import MAS
from .lwf import LwF
from .der import DERPlusPlus


METHOD_REGISTRY: dict[str, type[BaseContinualLearner]] = {
    "bioreg": BioReg,
    "biocs": BioReg,
    "spatial_biocs": BioReg,
    "ewc": EWC,
    "si": SI,
    "mas": MAS,
    "lwf": LwF,
    "der++": DERPlusPlus,
    "derpp": DERPlusPlus,
}


def build_method(
    config: dict, model: nn.Module, device: torch.device
) -> BaseContinualLearner:
    name = config["name"].lower()
    if name not in METHOD_REGISTRY:
        raise ValueError(
            f"Unknown method '{name}'. Available: {list(METHOD_REGISTRY.keys())}"
        )
    return METHOD_REGISTRY[name](model=model, device=device, config=config)

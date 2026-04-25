from .encoder import Encoder3D
from .decoder import Decoder3D
from .affinity_head import AffinityHead
from .affinity3d import Affinity3DNet

MODEL_REGISTRY = {
    "affinity3d": Affinity3DNet,
    "affinity3d_small": lambda: Affinity3DNet(base_channels=16),
    "affinity3d_large": lambda: Affinity3DNet(base_channels=64),
}

def get_model(name, **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    model_fn = MODEL_REGISTRY[name]
    if callable(model_fn) and not isinstance(model_fn, type):
        return model_fn(**kwargs)
    return model_fn(**kwargs)

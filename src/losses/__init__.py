from .soft_ncuts import LearnedSoftNCutsLoss
from .reconstruction import ReconstructionLoss
from .affinity_consistency import AffinityConsistencyLoss
from .combined import CombinedLoss

LOSS_REGISTRY = {
    "learned_ncuts": LearnedSoftNCutsLoss,
    "reconstruction": ReconstructionLoss,
    "affinity_consistency": AffinityConsistencyLoss,
    "combined": CombinedLoss,
}

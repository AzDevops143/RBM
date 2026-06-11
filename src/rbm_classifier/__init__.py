"""RBM-based multimodal classification (audio, video, XML, text)."""

from .rbm import BernoulliRBM, RBMConfig
from .pipeline import run_all, run_modality

__all__ = ["BernoulliRBM", "RBMConfig", "run_all", "run_modality"]
__version__ = "1.0.0"

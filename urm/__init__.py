"""
Universal Reasoning Model (URM)

A PyTorch implementation of the Universal Reasoning Model from the paper:
"Universal Reasoning Model" (arXiv:2512.14693)

Key components:
- ConvSwiGLU: SwiGLU FFN with depthwise short convolution
- Truncated Backpropagation Through Loops (TBPTL)
- Adaptive Computation Time (ACT) for dynamic halting
"""

from .config import URMConfig
from .model import URM, URMBlock, URMInner
from .layers import RMSNorm, RotaryEmbedding, Attention, ConvSwiGLU, SwiGLU
from .losses import stablemax_cross_entropy, ACTLoss

__version__ = "0.1.0"
__all__ = [
    "URMConfig",
    "URM",
    "URMBlock", 
    "URMInner",
    "RMSNorm",
    "RotaryEmbedding",
    "Attention",
    "ConvSwiGLU",
    "SwiGLU",
    "stablemax_cross_entropy",
    "ACTLoss",
]

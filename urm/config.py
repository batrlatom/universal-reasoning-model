"""
Configuration for the Universal Reasoning Model (URM).
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class URMConfig:
    """
    Configuration class for URM.
    
    Architecture hyperparameters based on the paper:
    - 8 layers with weight sharing
    - 512 hidden dimension
    - 8 attention heads
    - 4x FFN expansion
    - 3 L_cycles (inner loops per H_cycle)
    - 4 H_cycles (outer recurrent cycles)
    - 16 max ACT loops
    """
    
    # Vocabulary
    vocab_size: int = 11  # Default for ARC-AGI (0-10)
    
    # Model architecture
    hidden_size: int = 512
    num_layers: int = 8
    num_heads: int = 8
    head_dim: Optional[int] = None  # Computed from hidden_size / num_heads if None
    expansion: float = 4.0
    
    # ConvSwiGLU
    conv_kernel: int = 2
    
    # Recurrent loops
    l_cycles: int = 3  # Inner loops (layers applied per H_cycle)
    h_cycles: int = 4  # Outer recurrent cycles
    max_loops: int = 16  # Maximum ACT loops
    tbptl_forward_only: int = 3  # Number of H_cycles that are forward-only (no gradients)
    
    # Normalization
    rms_norm_eps: float = 1e-5
    
    # Positional encoding
    rope_theta: float = 10000.0
    max_seq_len: int = 2048
    
    # Dropout
    attn_dropout: float = 0.0
    mlp_dropout: float = 0.0
    
    # Precision
    dtype: str = "float32"
    
    # ACT (Adaptive Computation Time)
    use_act: bool = True
    halt_exploration_prob: float = 0.1  # Exploration probability during training
    
    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_heads
        
        assert self.hidden_size % self.num_heads == 0, \
            f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
        
        assert self.tbptl_forward_only < self.h_cycles, \
            f"tbptl_forward_only ({self.tbptl_forward_only}) must be less than h_cycles ({self.h_cycles})"

"""
Core layers for the Universal Reasoning Model (URM).

Includes:
- RMSNorm: Root Mean Square Layer Normalization
- RotaryEmbedding: Rotary Position Embedding (RoPE)
- Attention: Multi-Head Self-Attention with RoPE
- SwiGLU: Standard SwiGLU FFN
- ConvSwiGLU: SwiGLU with depthwise short convolution
"""

import math
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Try to import flash attention, fall back to vanilla if not available
try:
    from flash_attn import flash_attn_func
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False


def _find_multiple(a: int, b: int) -> int:
    """Find the smallest multiple of b that is >= a."""
    return (-(a // -b)) * b


def trunc_normal_init_(tensor: torch.Tensor, std: float = 1.0) -> torch.Tensor:
    """
    Truncated normal initialization (JAX-style).
    
    Args:
        tensor: Tensor to initialize in-place
        std: Standard deviation
        
    Returns:
        Initialized tensor
    """
    with torch.no_grad():
        if std == 0:
            tensor.zero_()
        else:
            lower, upper = -2.0, 2.0
            sqrt2 = math.sqrt(2)
            a = math.erf(lower / sqrt2)
            b = math.erf(upper / sqrt2)
            z = (b - a) / 2

            c = (2 * math.pi) ** -0.5
            pdf_u = c * math.exp(-0.5 * lower ** 2)
            pdf_l = c * math.exp(-0.5 * upper ** 2)
            comp_std = std / math.sqrt(1 - (upper * pdf_u - lower * pdf_l) / z - ((pdf_u - pdf_l) / z) ** 2)

            tensor.uniform_(a, b)
            tensor.erfinv_()
            tensor.mul_(sqrt2 * comp_std)
            tensor.clip_(lower * comp_std, upper * comp_std)

    return tensor


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    
    Faster than LayerNorm as it doesn't compute mean or learnable bias.
    """
    
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (x * self.weight).to(input_dtype)


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Functional RMS normalization (without learnable weights).
    
    Used in the paper's post-norm style.
    """
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.square().mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return x.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).
    
    Encodes positional information directly into the query and key vectors
    through rotation in the complex plane.
    """
    
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        
        # Compute inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        
        # Compute position encodings
        t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        
        # Concatenate for rotation (cos and sin for both halves)
        emb = torch.cat((freqs, freqs), dim=-1)
        
        # Register as buffers (not parameters)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
    
    def forward(self, seq_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns cos and sin embeddings for positional encoding.
        
        Args:
            seq_len: Optional sequence length to slice embeddings
            
        Returns:
            Tuple of (cos, sin) tensors of shape [seq_len, dim]
        """
        if seq_len is not None:
            return self.cos_cached[:seq_len], self.sin_cached[:seq_len]
        return self.cos_cached, self.sin_cached


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input (for RoPE)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embedding to query and key tensors.
    
    Args:
        q: Query tensor of shape [batch, seq_len, num_heads, head_dim]
        k: Key tensor of shape [batch, seq_len, num_heads, head_dim]
        cos: Cosine embeddings of shape [seq_len, head_dim]
        sin: Sine embeddings of shape [seq_len, head_dim]
        
    Returns:
        Tuple of rotated (q, k) tensors
    """
    orig_dtype = q.dtype
    q = q.to(cos.dtype)
    k = k.to(cos.dtype)
    
    # Add head dimension for broadcasting: [seq_len, 1, head_dim]
    cos = cos.unsqueeze(-2)
    sin = sin.unsqueeze(-2)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


class Attention(nn.Module):
    """
    Multi-Head Self-Attention with Rotary Position Embedding.
    
    Supports optional Flash Attention for efficiency.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: Optional[int] = None,
        num_key_value_heads: Optional[int] = None,
        causal: bool = False,
        attn_dropout: float = 0.0,
        use_flash_attn: bool = True,
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim or (hidden_size // num_heads)
        self.num_key_value_heads = num_key_value_heads or num_heads
        self.output_size = self.head_dim * self.num_heads
        self.causal = causal
        self.attn_dropout = attn_dropout
        self.use_flash_attn = use_flash_attn and FLASH_ATTN_AVAILABLE
        
        # Combined QKV projection for efficiency
        self.qkv_proj = nn.Linear(
            hidden_size,
            (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(self.output_size, hidden_size, bias=False)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        trunc_normal_init_(self.qkv_proj.weight, std=1.0 / math.sqrt(self.hidden_size))
        trunc_normal_init_(self.o_proj.weight, std=1.0 / math.sqrt(self.output_size))
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Forward pass for attention.
        
        Args:
            hidden_states: Input tensor of shape [batch, seq_len, hidden_size]
            cos_sin: Optional tuple of (cos, sin) for RoPE
            
        Returns:
            Output tensor of shape [batch, seq_len, hidden_size]
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Cast to weight dtype
        hidden_states = hidden_states.to(self.qkv_proj.weight.dtype)
        
        # Compute Q, K, V
        qkv = self.qkv_proj(hidden_states)
        qkv = qkv.view(batch_size, seq_len, self.num_heads + 2 * self.num_key_value_heads, self.head_dim)
        
        query = qkv[:, :, :self.num_heads]
        key = qkv[:, :, self.num_heads:self.num_heads + self.num_key_value_heads]
        value = qkv[:, :, self.num_heads + self.num_key_value_heads:]
        
        # Apply RoPE
        if cos_sin is not None:
            cos, sin = cos_sin
            cos = cos[:seq_len]
            sin = sin[:seq_len]
            query, key = apply_rotary_pos_emb(query, key, cos, sin)
        
        # Expand key/value for multi-query attention if needed
        if self.num_key_value_heads != self.num_heads:
            n_rep = self.num_heads // self.num_key_value_heads
            key = key.repeat_interleave(n_rep, dim=2)
            value = value.repeat_interleave(n_rep, dim=2)
        
        # Compute attention
        if self.use_flash_attn:
            # Flash attention expects [batch, seq_len, num_heads, head_dim]
            attn_output = flash_attn_func(query, key, value, causal=self.causal)
            if isinstance(attn_output, tuple):
                attn_output = attn_output[0]
        else:
            # Vanilla scaled dot-product attention
            # Reshape for attention: [batch, num_heads, seq_len, head_dim]
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            
            attn_output = F.scaled_dot_product_attention(
                query, key, value,
                is_causal=self.causal,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
            
            # Reshape back: [batch, seq_len, num_heads, head_dim]
            attn_output = attn_output.transpose(1, 2)
        
        # Output projection
        attn_output = attn_output.reshape(batch_size, seq_len, self.output_size)
        return self.o_proj(attn_output)


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.
    
    Uses Swish activation with gating for improved performance.
    """
    
    def __init__(
        self,
        hidden_size: int,
        expansion: float = 4.0,
        intermediate_size: Optional[int] = None,
        mlp_dropout: float = 0.0,
    ):
        super().__init__()
        
        # Compute intermediate size (2/3 of expansion to account for gating)
        if intermediate_size is None:
            intermediate_size = _find_multiple(round(expansion * hidden_size * 2 / 3), 256)
        
        self.intermediate_size = intermediate_size
        
        # Gate and up projection combined
        self.gate_up_proj = nn.Linear(hidden_size, intermediate_size * 2, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(mlp_dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        trunc_normal_init_(self.gate_up_proj.weight, std=1.0 / math.sqrt(self.gate_up_proj.in_features))
        trunc_normal_init_(self.down_proj.weight, std=1.0 / math.sqrt(self.intermediate_size))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(self.dropout(F.silu(gate) * up))


class ConvSwiGLU(nn.Module):
    """
    ConvSwiGLU Feed-Forward Network.
    
    Enhances SwiGLU with a depthwise short convolution to inject local
    contextual interactions into the gating mechanism. This is the key
    innovation in URM for strengthening nonlinearity.
    
    Architecture:
        1. gate, up = linear(x)
        2. gated = silu(gate) * up
        3. conv = dwconv(gated)  # Depthwise 1D convolution
        4. activated = silu(conv)
        5. output = linear(activated)
    """
    
    def __init__(
        self,
        hidden_size: int,
        expansion: float = 4.0,
        conv_kernel: int = 2,
        intermediate_size: Optional[int] = None,
    ):
        super().__init__()
        
        # Compute intermediate size
        if intermediate_size is None:
            intermediate_size = _find_multiple(round(expansion * hidden_size * 2 / 3), 256)
        
        self.intermediate_size = intermediate_size
        
        # Gate and up projection combined
        self.gate_up_proj = nn.Linear(hidden_size, intermediate_size * 2, bias=False)
        
        # Depthwise convolution
        self.dwconv = nn.Conv1d(
            in_channels=intermediate_size,
            out_channels=intermediate_size,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=intermediate_size,  # Depthwise
            bias=True,
        )
        
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        trunc_normal_init_(self.gate_up_proj.weight, std=1.0 / math.sqrt(self.gate_up_proj.in_features))
        trunc_normal_init_(self.down_proj.weight, std=1.0 / math.sqrt(self.intermediate_size))
        # Conv uses default initialization
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for ConvSwiGLU.
        
        Args:
            x: Input tensor of shape [batch, seq_len, hidden_size]
            
        Returns:
            Output tensor of shape [batch, seq_len, hidden_size]
        """
        # Cast to weight dtype
        x = x.to(self.gate_up_proj.weight.dtype)
        
        # Gated projection
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        x_ffn = F.silu(gate) * up
        
        # Depthwise convolution
        # Conv1d expects [batch, channels, seq_len]
        x_conv = self.dwconv(x_ffn.transpose(1, 2))
        
        # Truncate to original sequence length (padding may add extra)
        x_conv = x_conv[..., :x_ffn.size(1)]
        
        # Apply activation
        x_conv = F.silu(x_conv)
        
        # Transpose back to [batch, seq_len, channels]
        x_conv = x_conv.transpose(1, 2).contiguous()
        
        # Down projection
        return self.down_proj(x_conv)

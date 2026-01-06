"""
Universal Reasoning Model (URM) - Main Model.

Implements:
- URMBlock: Single transformer block with ConvSwiGLU
- URMInner: Universal Transformer with recurrent loops and TBPTL
- URM: Complete model with Adaptive Computation Time (ACT)
"""

import math
from typing import Tuple, Dict, Optional, List, Any
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import URMConfig
from .layers import (
    RMSNorm,
    RotaryEmbedding,
    Attention,
    ConvSwiGLU,
    rms_norm,
    trunc_normal_init_,
)


@dataclass
class URMCarry:
    """
    Carry state for recurrent URM computation.
    
    Attributes:
        current_hidden: Hidden state tensor [batch, seq_len, hidden_size]
        steps: Number of steps taken per sample [batch]
        halted: Whether each sample has halted [batch]
    """
    current_hidden: torch.Tensor
    steps: Optional[torch.Tensor] = None
    halted: Optional[torch.Tensor] = None


class URMBlock(nn.Module):
    """
    Single Universal Reasoning Model block.
    
    Architecture (post-norm style as in the paper):
        1. attn_out = attention(x)
        2. x = rms_norm(x + attn_out)
        3. ffn_out = conv_swiglu(x)
        4. x = rms_norm(x + ffn_out)
    """
    
    def __init__(self, config: URMConfig):
        super().__init__()
        
        self.attn = Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            causal=False,  # Non-causal for reasoning tasks
            attn_dropout=config.attn_dropout,
        )
        
        self.ffn = ConvSwiGLU(
            hidden_size=config.hidden_size,
            expansion=config.expansion,
            conv_kernel=config.conv_kernel,
        )
        
        self.norm_eps = config.rms_norm_eps
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Forward pass for URMBlock.
        
        Args:
            hidden_states: Input tensor [batch, seq_len, hidden_size]
            cos_sin: RoPE embeddings (cos, sin)
            
        Returns:
            Output tensor [batch, seq_len, hidden_size]
        """
        # Attention with post-norm
        attn_output = self.attn(hidden_states, cos_sin=cos_sin)
        hidden_states = rms_norm(hidden_states + attn_output, eps=self.norm_eps)
        
        # FFN with post-norm
        ffn_output = self.ffn(hidden_states)
        hidden_states = rms_norm(hidden_states + ffn_output, eps=self.norm_eps)
        
        return hidden_states


class URMInner(nn.Module):
    """
    Universal Transformer with recurrent loops and TBPTL.
    
    Implements:
    - L_cycles: Number of times to apply all layers per H_cycle
    - H_cycles: Number of outer recurrent cycles
    - TBPTL: Only backpropagates through the final H_cycles
    
    The hidden state is iteratively refined by adding input embeddings
    and applying transformer layers repeatedly.
    """
    
    def __init__(self, config: URMConfig):
        super().__init__()
        self.config = config
        
        # Get the compute dtype
        self.forward_dtype = getattr(torch, config.dtype)
        
        # Embedding scale (as in the paper)
        self.embed_scale = math.sqrt(config.hidden_size)
        embed_init_std = 1.0 / self.embed_scale
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        trunc_normal_init_(self.embed_tokens.weight, std=embed_init_std)
        
        # Language modeling head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        trunc_normal_init_(self.lm_head.weight, std=1.0 / math.sqrt(config.hidden_size))
        
        # Q-head for halting decision (2 outputs: halt and continue logits)
        self.q_head = nn.Linear(config.hidden_size, 2, bias=True)
        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)  # Initialize to not halt
        
        # Rotary embeddings
        self.rotary_emb = RotaryEmbedding(
            dim=config.head_dim,
            max_position_embeddings=config.max_seq_len,
            base=config.rope_theta,
        )
        
        # Transformer layers (shared weights across depth)
        self.layers = nn.ModuleList([URMBlock(config) for _ in range(config.num_layers)])
        
        # Learnable initial hidden state
        self.init_hidden = nn.Parameter(
            trunc_normal_init_(torch.empty(config.hidden_size, dtype=self.forward_dtype), std=1)
        )
    
    def _input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute scaled input embeddings."""
        embeddings = self.embed_tokens(input_ids.to(torch.int32))
        return self.embed_scale * embeddings.to(self.forward_dtype)
    
    def empty_carry(self, batch_size: int, seq_len: int, device: torch.device) -> URMCarry:
        """Create an empty carry state."""
        return URMCarry(
            current_hidden=torch.empty(
                batch_size,
                seq_len,
                self.config.hidden_size,
                dtype=self.forward_dtype,
                device=device,
            ),
        )
    
    def reset_carry(self, reset_flag: torch.Tensor, carry: URMCarry) -> URMCarry:
        """Reset carry state for samples that need it."""
        new_hidden = torch.where(
            reset_flag.view(-1, 1, 1),
            self.init_hidden,
            carry.current_hidden,
        )
        return replace(carry, current_hidden=new_hidden)
    
    def forward(
        self,
        carry: URMCarry,
        input_ids: torch.Tensor,
    ) -> Tuple[URMCarry, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass with TBPTL (Truncated Backpropagation Through Loops).
        
        Args:
            carry: Current carry state
            input_ids: Input token IDs [batch, seq_len]
            
        Returns:
            Tuple of:
            - new_carry: Updated carry state
            - logits: Output logits [batch, seq_len, vocab_size]
            - q_logits: Tuple of (halt_logits, continue_logits)
        """
        # Get RoPE embeddings
        cos_sin = self.rotary_emb(seq_len=input_ids.size(1))
        
        # Compute input embeddings
        input_embeddings = self._input_embeddings(input_ids)
        
        hidden_states = carry.current_hidden
        
        # TBPTL: Forward-only for first (H_cycles - 1) cycles
        # These don't receive gradients
        if self.config.h_cycles > 1:
            with torch.no_grad():
                for _ in range(self.config.h_cycles - 1):
                    for _ in range(self.config.l_cycles):
                        # Add input embeddings at each step
                        hidden_states = hidden_states + input_embeddings
                        # Apply all layers
                        for layer in self.layers:
                            hidden_states = layer(hidden_states, cos_sin=cos_sin)
        
        # Trainable: Only last H_cycle receives gradients
        for _ in range(self.config.l_cycles):
            hidden_states = hidden_states + input_embeddings
            for layer in self.layers:
                hidden_states = layer(hidden_states, cos_sin=cos_sin)
        
        # Create new carry (detached for next iteration)
        new_carry = replace(carry, current_hidden=hidden_states.detach())
        
        # Compute output logits
        logits = self.lm_head(hidden_states)
        
        # Compute halting logits (from first token position)
        q_logits = self.q_head(hidden_states[:, 0]).to(torch.float32)
        q_halt_logits = q_logits[..., 0]
        q_continue_logits = q_logits[..., 1]
        
        return new_carry, logits, (q_halt_logits, q_continue_logits)


class URM(nn.Module):
    """
    Complete Universal Reasoning Model with Adaptive Computation Time (ACT).
    
    This is the main entry point for using URM. It wraps URMInner with
    the outer ACT loop that dynamically decides when to stop computation.
    
    Usage:
        config = URMConfig()
        model = URM(config)
        
        # Training: returns logits for each loop iteration
        outputs = model(input_ids, return_all_loops=True)
        
        # Inference: returns final logits
        logits = model(input_ids)
    """
    
    def __init__(self, config: URMConfig):
        super().__init__()
        self.config = config
        self.inner = URMInner(config)
    
    def _initial_carry(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> URMCarry:
        """Create initial carry state for a new batch."""
        base = self.inner.empty_carry(batch_size, seq_len, device)
        return URMCarry(
            current_hidden=base.current_hidden,
            steps=torch.zeros(batch_size, dtype=torch.int32, device=device),
            halted=torch.ones(batch_size, dtype=torch.bool, device=device),
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_all_loops: bool = False,
    ) -> Dict[str, Any]:
        """
        Forward pass with ACT (Adaptive Computation Time).
        
        Args:
            input_ids: Input token IDs [batch, seq_len]
            labels: Optional labels for loss computation [batch, seq_len]
            return_all_loops: Whether to return outputs from all loops
            
        Returns:
            Dictionary containing:
            - logits: Output logits [batch, seq_len, vocab_size]
            - q_halt_logits: Halting logits [batch]
            - q_continue_logits: Continue logits [batch]
            - steps: Number of steps taken [batch]
            - all_logits: (optional) Logits from all loops
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Initialize carry state
        carry = self._initial_carry(batch_size, seq_len, device)
        
        # Storage for all loop outputs
        all_logits = [] if return_all_loops else None
        
        # ACT outer loop
        for loop in range(self.config.max_loops):
            # Reset carry for samples that halted in previous iteration
            carry = self.inner.reset_carry(carry.halted, carry)
            
            # Reset steps for halted samples
            new_steps = torch.where(carry.halted, torch.zeros_like(carry.steps), carry.steps)
            
            # Forward pass through inner model
            carry, logits, (q_halt_logits, q_continue_logits) = self.inner(carry, input_ids)
            
            if return_all_loops:
                all_logits.append(logits.detach())
            
            # Update steps and halting decisions
            with torch.no_grad():
                new_steps = new_steps + 1
                halted = new_steps >= self.config.max_loops
                
                if self.training and self.config.max_loops > 1 and self.config.use_act:
                    # Use q_halt prediction for halting during training
                    halted = halted | (q_halt_logits > 0)
                    
                    # Exploration: sometimes don't halt early
                    if self.config.halt_exploration_prob > 0:
                        halt_exploration_prob = self.config.halt_exploration_prob
                        min_halt_steps = (
                            (torch.rand_like(q_halt_logits) < halt_exploration_prob).int() *
                            torch.randint_like(new_steps, low=2, high=self.config.max_loops + 1)
                        )
                        halted = halted & (new_steps >= min_halt_steps)
            
            # Update carry
            carry = URMCarry(
                current_hidden=carry.current_hidden,
                steps=new_steps,
                halted=halted,
            )
            
            # Check if all samples have halted
            if carry.halted.all():
                break
        
        # Prepare outputs
        outputs = {
            "logits": logits,
            "q_halt_logits": q_halt_logits,
            "q_continue_logits": q_continue_logits,
            "steps": carry.steps,
        }
        
        if return_all_loops:
            outputs["all_logits"] = all_logits
        
        return outputs
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 1,
    ) -> torch.Tensor:
        """
        Simple greedy generation.
        
        Args:
            input_ids: Input token IDs [batch, seq_len]
            max_new_tokens: Number of tokens to generate
            
        Returns:
            Generated token IDs [batch, seq_len + max_new_tokens]
        """
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                outputs = self(input_ids)
                next_token = outputs["logits"][:, -1].argmax(dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids
    
    @property
    def num_parameters(self) -> int:
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

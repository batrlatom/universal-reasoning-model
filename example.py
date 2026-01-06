"""
Universal Reasoning Model (URM) - Example Usage

This script demonstrates:
1. Model instantiation with configuration
2. Forward pass example
3. Basic training loop structure
4. Simple inference/generation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from urm import URM, URMConfig, ACTLoss


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def basic_usage_example():
    """Demonstrate basic model usage."""
    print("=" * 60)
    print("Universal Reasoning Model (URM) - Basic Usage Example")
    print("=" * 60)
    
    # Create configuration
    config = URMConfig(
        vocab_size=11,         # ARC-AGI uses 11 tokens (0-10)
        hidden_size=512,       # Model dimension
        num_layers=8,          # Number of transformer layers
        num_heads=8,           # Number of attention heads
        expansion=4.0,         # FFN expansion ratio
        l_cycles=3,            # Inner loops per H_cycle
        h_cycles=4,            # Outer recurrent cycles with TBPTL
        max_loops=16,          # Maximum ACT loops
        max_seq_len=512,       # Maximum sequence length
    )
    
    print(f"\nConfiguration:")
    print(f"  - Hidden size: {config.hidden_size}")
    print(f"  - Num layers: {config.num_layers}")
    print(f"  - Num heads: {config.num_heads}")
    print(f"  - L_cycles (inner): {config.l_cycles}")
    print(f"  - H_cycles (outer): {config.h_cycles}")
    print(f"  - Max ACT loops: {config.max_loops}")
    
    # Create model
    model = URM(config)
    print(f"\nModel created with {count_parameters(model):,} trainable parameters")
    
    # Move to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Create dummy input
    batch_size = 2
    seq_len = 64
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    
    print(f"\nInput shape: {input_ids.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids)
    
    print(f"\nOutput shapes:")
    print(f"  - logits: {outputs['logits'].shape}")
    print(f"  - q_halt_logits: {outputs['q_halt_logits'].shape}")
    print(f"  - steps: {outputs['steps']}")
    
    return model, config, device


def training_loop_example(model, config, device):
    """Demonstrate a basic training loop."""
    print("\n" + "=" * 60)
    print("Training Loop Example")
    print("=" * 60)
    
    # Create loss module
    loss_module = ACTLoss(model, loss_type="stablemax_cross_entropy")
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.1,
        betas=(0.9, 0.95),
    )
    
    # Training settings
    num_steps = 5
    batch_size = 4
    seq_len = 32
    
    model.train()
    
    print(f"\nRunning {num_steps} training steps...")
    
    for step in range(num_steps):
        # Generate random batch
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
        # For demonstration, labels are just shifted inputs
        labels = torch.roll(input_ids, -1, dims=1)
        labels[:, -1] = -100  # Ignore last position
        
        # Forward + loss
        optimizer.zero_grad()
        loss, metrics = loss_module(input_ids, labels)
        
        # Backward
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        # Update
        optimizer.step()
        
        print(f"  Step {step + 1}: loss={loss.item():.4f}, "
              f"accuracy={metrics['accuracy'].item() / metrics['count'].item():.4f}, "
              f"avg_steps={metrics['steps'].item() / metrics['count'].item():.1f}")
    
    print("\nTraining complete!")


def inference_example(model, config, device):
    """Demonstrate inference/generation."""
    print("\n" + "=" * 60)
    print("Inference Example")
    print("=" * 60)
    
    model.eval()
    
    # Create an input sequence
    input_seq = torch.tensor([[1, 2, 3, 4, 5]], device=device)
    print(f"\nInput: {input_seq.tolist()}")
    
    with torch.no_grad():
        # Get predictions
        outputs = model(input_seq)
        predictions = outputs["logits"].argmax(dim=-1)
        print(f"Predictions: {predictions.tolist()}")
        print(f"Steps taken: {outputs['steps'].item()}")
        
        # Generate new tokens
        generated = model.generate(input_seq, max_new_tokens=3)
        print(f"Generated: {generated.tolist()}")


def architecture_demo():
    """Demonstrate the architecture components."""
    print("\n" + "=" * 60)
    print("Architecture Components Demo")
    print("=" * 60)
    
    from urm.layers import RMSNorm, RotaryEmbedding, Attention, ConvSwiGLU
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    batch_size = 2
    seq_len = 16
    hidden_size = 256
    num_heads = 4
    
    x = torch.randn(batch_size, seq_len, hidden_size, device=device)
    
    # RMSNorm
    print("\n1. RMSNorm")
    norm = RMSNorm(hidden_size).to(device)
    y = norm(x)
    print(f"   Input:  {x.shape} -> Output: {y.shape}")
    print(f"   Mean of output variance: {y.var(dim=-1).mean().item():.4f}")
    
    # RotaryEmbedding
    print("\n2. RotaryEmbedding")
    rope = RotaryEmbedding(hidden_size // num_heads, max_position_embeddings=64).to(device)
    cos, sin = rope(seq_len=seq_len)
    print(f"   cos shape: {cos.shape}, sin shape: {sin.shape}")
    
    # Attention
    print("\n3. Attention")
    attn = Attention(hidden_size, num_heads).to(device)
    y = attn(x, cos_sin=(rope.cos_cached, rope.sin_cached))
    print(f"   Input:  {x.shape} -> Output: {y.shape}")
    
    # ConvSwiGLU
    print("\n4. ConvSwiGLU (key innovation)")
    ffn = ConvSwiGLU(hidden_size, expansion=4.0, conv_kernel=2).to(device)
    y = ffn(x)
    print(f"   Input:  {x.shape} -> Output: {y.shape}")
    print(f"   Intermediate size: {ffn.intermediate_size}")


def main():
    """Run all examples."""
    # Basic usage
    model, config, device = basic_usage_example()
    
    # Architecture demo
    architecture_demo()
    
    # Training loop
    training_loop_example(model, config, device)
    
    # Inference
    inference_example(model, config, device)
    
    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

# Universal Reasoning Model (URM)

A from-scratch PyTorch implementation of the **Universal Reasoning Model** from the paper:

> **Universal Reasoning Model**  
> Zitian Gao, Lynx Chen, Yihao Xiao, He Xing, Ran Tao, Haoming Luo, Joey Zhou, Bryan Dai  
> [arXiv:2512.14693](https://arxiv.org/abs/2512.14693)

## Key Features

- **ConvSwiGLU**: Enhanced SwiGLU FFN with depthwise short convolution for stronger nonlinearity
- **Truncated Backpropagation Through Loops (TBPTL)**: Only backpropagate through the final recurrent cycles
- **Adaptive Computation Time (ACT)**: Dynamic halting mechanism for the outer loop
- **Universal Transformer**: Weight-shared layers with recurrent refinement

## Installation

```bash
pip install -r requirements.txt
```

For optional Flash Attention support (recommended for training):
```bash
pip install flash-attn --no-build-isolation
```

## Quick Start

```python
import torch
from urm import URM, URMConfig

# Create configuration (paper defaults)
config = URMConfig(
    vocab_size=11,      # 11 tokens for ARC-AGI
    hidden_size=512,
    num_layers=8,
    num_heads=8,
    l_cycles=3,         # Inner loops
    h_cycles=4,         # Outer cycles (with TBPTL)
    max_loops=16,       # ACT maximum
)

# Create model
model = URM(config)

# Forward pass
input_ids = torch.randint(0, 11, (2, 64))  # [batch, seq_len]
outputs = model(input_ids)

print(outputs["logits"].shape)  # [2, 64, 11]
print(outputs["steps"])         # Number of ACT steps taken
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Universal Reasoning Model                 │
├─────────────────────────────────────────────────────────────┤
│  Input Tokens → Token Embedding (scaled by √hidden_size)    │
│                           ↓                                  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │            Outer ACT Loop (max 16 iterations)         │   │
│  │  ┌────────────────────────────────────────────────┐  │   │
│  │  │         H_cycles (4 iterations)                 │  │   │
│  │  │    ┌────────────────────────────────────────┐  │  │   │
│  │  │    │        L_cycles (3 iterations)         │  │  │   │
│  │  │    │  ┌──────────────────────────────────┐  │  │  │   │
│  │  │    │  │      URMBlock (8 layers)         │  │  │  │   │
│  │  │    │  │  • Multi-Head Attention + RoPE   │  │  │  │   │
│  │  │    │  │  • RMSNorm (post-norm)           │  │  │  │   │
│  │  │    │  │  • ConvSwiGLU FFN                │  │  │  │   │
│  │  │    │  │  • RMSNorm (post-norm)           │  │  │  │   │
│  │  │    │  └──────────────────────────────────┘  │  │  │   │
│  │  │    │            + input embeddings          │  │  │   │
│  │  │    └────────────────────────────────────────┘  │  │   │
│  │  │                                                 │  │   │
│  │  │   * First 3 H_cycles: forward-only (TBPTL)     │  │   │
│  │  │   * Last 1 H_cycle: receives gradients         │  │   │
│  │  └────────────────────────────────────────────────┘  │   │
│  │                                                       │   │
│  │   Halting decision: q_head predicts stop/continue    │   │
│  └──────────────────────────────────────────────────────┘   │
│                           ↓                                  │
│           LM Head → Output Logits [batch, seq, vocab]        │
└─────────────────────────────────────────────────────────────┘
```

## Key Components

### ConvSwiGLU

The key innovation from the paper. Adds a depthwise 1D convolution to inject local contextual interactions:

```python
def forward(self, x):
    gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
    x = F.silu(gate) * up           # Gating
    x = self.dwconv(x)              # Short convolution
    x = F.silu(x)                   # Activation
    return self.down_proj(x)
```

### Truncated Backpropagation Through Loops (TBPTL)

Only the final H_cycle receives gradients, preventing gradient instability in deep recurrent computation:

```python
# Forward-only (no gradients)
with torch.no_grad():
    for _ in range(h_cycles - 1):
        hidden = process(hidden)

# Trainable (receives gradients)  
for _ in range(1):  # Last H_cycle
    hidden = process(hidden)
```

### Adaptive Computation Time (ACT)

The outer loop dynamically decides when to stop based on a learned halting probability:

```python
for loop in range(max_loops):
    carry, logits, (halt, cont) = model(carry, input_ids)
    if halt.all():  # All samples halted
        break
```

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `vocab_size` | 11 | Vocabulary size |
| `hidden_size` | 512 | Model dimension |
| `num_layers` | 8 | Number of transformer layers (shared) |
| `num_heads` | 8 | Attention heads |
| `expansion` | 4.0 | FFN expansion ratio |
| `conv_kernel` | 2 | ConvSwiGLU kernel size |
| `l_cycles` | 3 | Inner loop iterations |
| `h_cycles` | 4 | Outer recurrent cycles |
| `max_loops` | 16 | Maximum ACT iterations |
| `tbptl_forward_only` | 3 | Forward-only H_cycles |

## Training

```python
from urm import URM, URMConfig, ACTLoss
import torch.optim as optim

model = URM(URMConfig())
loss_fn = ACTLoss(model, loss_type="stablemax_cross_entropy")
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)

for batch in dataloader:
    loss, metrics = loss_fn(batch["input_ids"], batch["labels"])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

## Results (from paper)

| Model | ARC-AGI 1 (pass@1) | ARC-AGI 2 (pass@1) | Sudoku |
|-------|-------------------|-------------------|--------|
| HRM | 34.4% | 5.7% | 63.6% |
| TRM | 40.0% | 7.0% | 70.6% |
| **URM** | **53.8%** | **16.0%** | **77.6%** |

## License

This implementation is provided for research purposes. Please cite the original paper if you use this code.

## Citation

```bibtex
@article{gao2024urm,
  title={Universal Reasoning Model},
  author={Gao, Zitian and Chen, Lynx and Xiao, Yihao and Xing, He and Tao, Ran and Luo, Haoming and Zhou, Joey and Dai, Bryan},
  journal={arXiv preprint arXiv:2512.14693},
  year={2024}
}
```

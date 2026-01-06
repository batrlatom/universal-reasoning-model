"""
Loss functions for the Universal Reasoning Model (URM).

Includes:
- stablemax_cross_entropy: Numerically stable cross-entropy
- softmax_cross_entropy: Standard cross-entropy wrapper
- ACTLoss: Combined loss for ACT training
"""

from typing import Dict, Tuple, Optional, Set, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


IGNORE_LABEL_ID = -100


def stablemax(x: torch.Tensor, epsilon: float = 1e-30) -> torch.Tensor:
    """
    Stablemax function for numerical stability.
    
    s(x) = 1/(1-x) if x < 0 else x + 1
    
    This ensures all values are positive and bounded away from zero.
    """
    return torch.where(
        x < 0,
        1 / (1 - x + epsilon),
        x + 1,
    )


def log_stablemax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Log-stablemax for numerical stability in cross-entropy.
    
    log_stablemax(x) = log(stablemax(x) / sum(stablemax(x)))
    """
    s_x = stablemax(x)
    return torch.log(s_x / torch.sum(s_x, dim=dim, keepdim=True))


def stablemax_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_LABEL_ID,
) -> torch.Tensor:
    """
    Stablemax cross-entropy loss.
    
    A numerically stable alternative to standard softmax cross-entropy.
    
    Args:
        logits: Model outputs [batch, seq_len, vocab_size]
        labels: Target labels [batch, seq_len]
        ignore_index: Label value to ignore
        
    Returns:
        Per-token loss [batch, seq_len]
    """
    logprobs = log_stablemax(logits.to(torch.float64), dim=-1)
    
    valid_mask = labels != ignore_index
    transformed_labels = torch.where(valid_mask, labels, 0)
    prediction_logprobs = torch.gather(
        logprobs,
        index=transformed_labels.to(torch.long).unsqueeze(-1),
        dim=-1,
    ).squeeze(-1)
    
    return -torch.where(valid_mask, prediction_logprobs, 0).to(logits.dtype)


def softmax_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_LABEL_ID,
) -> torch.Tensor:
    """
    Standard softmax cross-entropy loss.
    
    Args:
        logits: Model outputs [batch, seq_len, vocab_size]
        labels: Target labels [batch, seq_len]
        ignore_index: Label value to ignore
        
    Returns:
        Per-token loss [batch, seq_len]
    """
    return F.cross_entropy(
        logits.to(torch.float32).view(-1, logits.shape[-1]),
        labels.to(torch.long).view(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).view(labels.shape)


class ACTLoss(nn.Module):
    """
    Adaptive Computation Time Loss for URM.
    
    Combines:
    - LM loss: Language modeling cross-entropy
    - Q-halt loss: BCE for predicting whether to halt
    - Q-continue loss: Bootstrapping target for continuation
    
    Total loss = lm_loss + 0.5 * (q_halt_loss + q_continue_loss)
    """
    
    def __init__(
        self,
        model: nn.Module,
        loss_type: str = "stablemax_cross_entropy",
    ):
        super().__init__()
        self.model = model
        
        # Select loss function
        if loss_type == "stablemax_cross_entropy":
            self.loss_fn = stablemax_cross_entropy
        elif loss_type == "softmax_cross_entropy":
            self.loss_fn = softmax_cross_entropy
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        return_metrics: bool = True,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Compute ACT loss.
        
        Args:
            input_ids: Input token IDs [batch, seq_len]
            labels: Target labels [batch, seq_len]
            return_metrics: Whether to return detailed metrics
            
        Returns:
            Tuple of (total_loss, metrics_dict)
        """
        # Forward pass
        outputs = self.model(input_ids)
        logits = outputs["logits"]
        q_halt_logits = outputs["q_halt_logits"]
        q_continue_logits = outputs["q_continue_logits"]
        steps = outputs["steps"]
        
        # Compute predictions
        preds = torch.argmax(logits, dim=-1)
        
        # Create mask for valid tokens
        mask = labels != IGNORE_LABEL_ID
        loss_counts = mask.sum(-1)
        loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)
        
        # Compute correctness
        is_correct = mask & (preds == labels)
        seq_is_correct = is_correct.sum(-1) == loss_counts
        
        # LM Loss
        lm_loss = (self.loss_fn(logits, labels) / loss_divisor).sum()
        
        # Q-halt loss: predict whether the sequence is correct
        q_halt_loss = F.binary_cross_entropy_with_logits(
            q_halt_logits,
            seq_is_correct.to(q_halt_logits.dtype),
            reduction="sum",
        )
        
        # Q-continue loss (optional bootstrapping)
        q_continue_loss = torch.tensor(0.0, device=logits.device)
        
        # Total loss
        total_loss = lm_loss + 0.5 * (q_halt_loss + q_continue_loss)
        
        if return_metrics:
            # Compute metrics for samples that have halted
            valid_metrics = (loss_counts > 0)
            
            metrics = {
                "count": valid_metrics.sum(),
                "lm_loss": lm_loss.detach(),
                "q_halt_loss": q_halt_loss.detach(),
                "accuracy": torch.where(
                    valid_metrics,
                    (is_correct.to(torch.float32) / loss_divisor).sum(-1),
                    torch.tensor(0.0, device=logits.device),
                ).sum(),
                "exact_accuracy": (valid_metrics & seq_is_correct).sum(),
                "q_halt_accuracy": (
                    valid_metrics & ((q_halt_logits >= 0) == seq_is_correct)
                ).sum(),
                "steps": torch.where(valid_metrics, steps, 0).sum(),
            }
            
            return total_loss, metrics
        
        return total_loss, None


def compute_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    loss_type: str = "stablemax_cross_entropy",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Convenience function for computing loss.
    
    Args:
        model: URM model
        input_ids: Input token IDs
        labels: Target labels
        loss_type: Loss function type
        
    Returns:
        Tuple of (loss, metrics)
    """
    loss_module = ACTLoss(model, loss_type)
    return loss_module(input_ids, labels)

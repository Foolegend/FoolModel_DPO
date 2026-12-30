"""DPO loss and log-probability helpers."""

from typing import Tuple

import torch
import torch.nn.functional as F


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Sum token log-probabilities over positions where ``labels != -100``.

    Args:
        logits: ``(batch, seq_len, vocab)`` model logits.
        labels: ``(batch, seq_len)`` shifted targets, ``-100`` for ignored tokens.

    Returns:
        ``(batch,)`` log-probability of each sequence's response.
    """
    logits = logits[:, :-1, :].float()
    labels = labels[:, 1:]

    mask = labels != -100
    safe_labels = labels.masked_fill(~mask, 0)

    log_probs = F.log_softmax(logits, dim=-1)
    token_logps = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logps = token_logps.masked_fill(~mask, 0.0)
    return token_logps.sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct Preference Optimization loss.

    L = -log sigmoid(beta * (log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x)))

    Returns:
        ``(losses, chosen_rewards, rejected_rewards)``, each of shape ``(batch,)``.
    """
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps
    logits = chosen_logratios - rejected_logratios

    losses = -F.logsigmoid(beta * logits)
    chosen_rewards = (beta * chosen_logratios).detach()
    rejected_rewards = (beta * rejected_logratios).detach()
    return losses, chosen_rewards, rejected_rewards

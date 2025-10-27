"""
FastV: An Image is Worth 1/2 Tokens After Layer 2
Plug-and-Play Inference Acceleration for Large Vision-Language Models

This module implements token pruning for visual tokens to accelerate inference.
"""

import torch
import torch.nn as nn


class FastVPruner:
    """
    FastV token pruner for vision-language models.

    Args:
        prune_start_layer (int): Layer index to start pruning (e.g., 2 means after layer 2)
        prune_ratio (float): Ratio of tokens to KEEP (e.g., 0.5 keeps 50% of visual tokens)
        num_layers (int): Total number of layers in the model
    """

    def __init__(self, prune_start_layer=2, prune_ratio=0.5, num_layers=32):
        self.prune_start_layer = prune_start_layer
        self.prune_ratio = prune_ratio
        self.num_layers = num_layers
        self.pruned = False
        self.visual_token_indices = None
        self.kept_indices = None

    def should_prune(self, layer_idx):
        """Check if pruning should be applied at this layer."""
        return layer_idx >= self.prune_start_layer and not self.pruned

    def prune_tokens(self, hidden_states, attention_mask, visual_token_mask, layer_idx):
        """
        Prune visual tokens based on attention scores.

        Args:
            hidden_states (torch.Tensor): [batch_size, seq_len, hidden_dim]
            attention_mask (torch.Tensor): [batch_size, seq_len]
            visual_token_mask (torch.Tensor): [batch_size, seq_len, 1] where 1 indicates visual tokens
            layer_idx (int): Current layer index

        Returns:
            Pruned hidden_states, attention_mask, visual_token_mask, and position mapping
        """
        if not self.should_prune(layer_idx):
            return hidden_states, attention_mask, visual_token_mask, None

        batch_size, seq_len, hidden_dim = hidden_states.shape
        device = hidden_states.device

        # Mark as pruned to avoid multiple prunings
        self.pruned = True

        # Identify visual tokens (visual_token_mask is [batch_size, seq_len, 1])
        visual_mask = visual_token_mask.squeeze(-1)  # [batch_size, seq_len]

        # Process each sample in the batch
        new_hidden_states = []
        new_attention_mask = []
        new_visual_token_mask = []

        for i in range(batch_size):
            # Get indices of visual and non-visual tokens
            visual_indices = torch.where(visual_mask[i] > 0)[0]
            non_visual_indices = torch.where(visual_mask[i] == 0)[0]

            if len(visual_indices) == 0:
                # No visual tokens, keep everything
                new_hidden_states.append(hidden_states[i])
                new_attention_mask.append(attention_mask[i])
                new_visual_token_mask.append(visual_token_mask[i])
                continue

            # Calculate number of visual tokens to keep
            num_visual = len(visual_indices)
            num_keep = max(1, int(num_visual * self.prune_ratio))

            # Use L2 norm of hidden states as importance metric
            # (Alternative: could use attention scores from previous layer)
            visual_hidden = hidden_states[i, visual_indices, :]  # [num_visual, hidden_dim]
            importance = torch.norm(visual_hidden, p=2, dim=-1)  # [num_visual]

            # Select top-k important visual tokens
            _, top_indices = torch.topk(importance, k=num_keep, largest=True)
            kept_visual_indices = visual_indices[top_indices]

            # Sort to maintain original order
            kept_visual_indices, _ = torch.sort(kept_visual_indices)

            # Combine non-visual tokens and kept visual tokens
            all_kept_indices = torch.cat([non_visual_indices, kept_visual_indices])
            all_kept_indices, sort_idx = torch.sort(all_kept_indices)

            # Gather kept tokens
            new_hidden_states.append(hidden_states[i, all_kept_indices, :])
            new_attention_mask.append(attention_mask[i, all_kept_indices])
            new_visual_token_mask.append(visual_token_mask[i, all_kept_indices, :])

        # Pad to same length for batching
        max_len = max(h.shape[0] for h in new_hidden_states)

        padded_hidden_states = []
        padded_attention_mask = []
        padded_visual_token_mask = []

        for i in range(batch_size):
            cur_len = new_hidden_states[i].shape[0]
            if cur_len < max_len:
                pad_len = max_len - cur_len
                padded_hidden_states.append(torch.cat([
                    new_hidden_states[i],
                    torch.zeros(pad_len, hidden_dim, dtype=hidden_states.dtype, device=device)
                ], dim=0))
                padded_attention_mask.append(torch.cat([
                    new_attention_mask[i],
                    torch.zeros(pad_len, dtype=attention_mask.dtype, device=device)
                ], dim=0))
                padded_visual_token_mask.append(torch.cat([
                    new_visual_token_mask[i],
                    torch.zeros(pad_len, 1, dtype=visual_token_mask.dtype, device=device)
                ], dim=0))
            else:
                padded_hidden_states.append(new_hidden_states[i])
                padded_attention_mask.append(new_attention_mask[i])
                padded_visual_token_mask.append(new_visual_token_mask[i])

        # Stack back to batch
        pruned_hidden_states = torch.stack(padded_hidden_states, dim=0)
        pruned_attention_mask = torch.stack(padded_attention_mask, dim=0)
        pruned_visual_token_mask = torch.stack(padded_visual_token_mask, dim=0)

        return pruned_hidden_states, pruned_attention_mask, pruned_visual_token_mask, None

    def reset(self):
        """Reset pruner state for new inference."""
        self.pruned = False
        self.visual_token_indices = None
        self.kept_indices = None


class FastVAttentionPruner:
    """
    FastV token pruner using attention scores (more accurate but requires attention output).

    This version uses actual attention scores from the model to determine token importance.
    """

    def __init__(self, prune_start_layer=2, prune_ratio=0.5, num_layers=32):
        self.prune_start_layer = prune_start_layer
        self.prune_ratio = prune_ratio
        self.num_layers = num_layers
        self.pruned = False
        self.attention_scores = []

    def should_prune(self, layer_idx):
        """Check if pruning should be applied at this layer."""
        return layer_idx >= self.prune_start_layer and not self.pruned

    def collect_attention(self, attention_weights, visual_token_mask):
        """
        Collect attention scores for later pruning decision.

        Args:
            attention_weights (torch.Tensor): Attention weights from the layer
            visual_token_mask (torch.Tensor): Mask indicating visual tokens
        """
        self.attention_scores.append((attention_weights, visual_token_mask))

    def prune_with_attention(self, hidden_states, attention_mask, visual_token_mask,
                            attention_weights, layer_idx):
        """
        Prune visual tokens based on attention scores.

        Args:
            hidden_states (torch.Tensor): [batch_size, seq_len, hidden_dim]
            attention_mask (torch.Tensor): [batch_size, seq_len]
            visual_token_mask (torch.Tensor): [batch_size, seq_len, 1]
            attention_weights (torch.Tensor): [batch_size, num_heads, seq_len, seq_len]
            layer_idx (int): Current layer index

        Returns:
            Pruned tensors
        """
        if not self.should_prune(layer_idx):
            return hidden_states, attention_mask, visual_token_mask

        self.pruned = True

        batch_size, seq_len, hidden_dim = hidden_states.shape
        device = hidden_states.device

        # Compute average attention received by each token
        # attention_weights: [batch, heads, seq_len, seq_len]
        # Sum over query dimension and average over heads
        avg_attention = attention_weights.mean(dim=1).sum(dim=1)  # [batch, seq_len]

        visual_mask = visual_token_mask.squeeze(-1)  # [batch, seq_len]

        new_hidden_states = []
        new_attention_mask = []
        new_visual_token_mask = []

        for i in range(batch_size):
            visual_indices = torch.where(visual_mask[i] > 0)[0]
            non_visual_indices = torch.where(visual_mask[i] == 0)[0]

            if len(visual_indices) == 0:
                new_hidden_states.append(hidden_states[i])
                new_attention_mask.append(attention_mask[i])
                new_visual_token_mask.append(visual_token_mask[i])
                continue

            num_visual = len(visual_indices)
            num_keep = max(1, int(num_visual * self.prune_ratio))

            # Use attention scores as importance
            visual_attention = avg_attention[i, visual_indices]

            # Select top-k important visual tokens
            _, top_indices = torch.topk(visual_attention, k=num_keep, largest=True)
            kept_visual_indices = visual_indices[top_indices]
            kept_visual_indices, _ = torch.sort(kept_visual_indices)

            all_kept_indices = torch.cat([non_visual_indices, kept_visual_indices])
            all_kept_indices, _ = torch.sort(all_kept_indices)

            new_hidden_states.append(hidden_states[i, all_kept_indices, :])
            new_attention_mask.append(attention_mask[i, all_kept_indices])
            new_visual_token_mask.append(visual_token_mask[i, all_kept_indices, :])

        # Pad to same length
        max_len = max(h.shape[0] for h in new_hidden_states)

        padded_hidden_states = []
        padded_attention_mask = []
        padded_visual_token_mask = []

        for i in range(batch_size):
            cur_len = new_hidden_states[i].shape[0]
            if cur_len < max_len:
                pad_len = max_len - cur_len
                padded_hidden_states.append(torch.cat([
                    new_hidden_states[i],
                    torch.zeros(pad_len, hidden_dim, dtype=hidden_states.dtype, device=device)
                ], dim=0))
                padded_attention_mask.append(torch.cat([
                    new_attention_mask[i],
                    torch.zeros(pad_len, dtype=attention_mask.dtype, device=device)
                ], dim=0))
                padded_visual_token_mask.append(torch.cat([
                    new_visual_token_mask[i],
                    torch.zeros(pad_len, 1, dtype=visual_token_mask.dtype, device=device)
                ], dim=0))
            else:
                padded_hidden_states.append(new_hidden_states[i])
                padded_attention_mask.append(new_attention_mask[i])
                padded_visual_token_mask.append(new_visual_token_mask[i])

        pruned_hidden_states = torch.stack(padded_hidden_states, dim=0)
        pruned_attention_mask = torch.stack(padded_attention_mask, dim=0)
        pruned_visual_token_mask = torch.stack(padded_visual_token_mask, dim=0)

        return pruned_hidden_states, pruned_attention_mask, pruned_visual_token_mask

    def reset(self):
        """Reset pruner state for new inference."""
        self.pruned = False
        self.attention_scores = []

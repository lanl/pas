# © 2026. Triad National Security, LLC. All rights reserved.
# This program was produced under U.S. Government contract 89233218CNA000001
# for Los Alamos National Laboratory (LANL), which is operated by Triad
# National Security, LLC for the U.S. Department of Energy/National Nuclear
# Security Administration. All rights in the program are reserved by Triad
# National Security, LLC, and the U.S. Department of Energy/National Nuclear
# Security Administration. The Government is granted for itself and others
# acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license
# in this material to reproduce, prepare derivative works, distribute copies
# to the public, perform publicly and display publicly, and to permit others
# to do so.
"""Processing utilities for model internals (attentions, hidden states).

Handles conversion of raw transformer output tuples into dense tensors,
padding removal, and attention matrix contraction by token groups.
"""

from typing import Sequence, Optional

import torch
from transformers.generation.utils import GenerateDecoderOnlyOutput

from pas.utils.schemas import ModelInternal


def process_batch_outputs(
    raw_outputs: GenerateDecoderOnlyOutput, processor, device
) -> list[ModelInternal]:
    # batch process internals

    if raw_outputs.hidden_states is not None:
        hidden_states = process_batch_hidden_states(raw_outputs.hidden_states, device=device)
    else:
        hidden_states = None

    attentions = process_batch_attentions(raw_outputs.attentions, raw_outputs.sequences, device=device)

    processed_outputs = trim_pad_internals(
        attentions, hidden_states, raw_outputs.sequences, processor.tokenizer.pad_token_id
    )

    # compute the diagonal
    for output in processed_outputs:
        # attentions is a tensor of shape (n_layers, n_heads, n_tokens, n_tokens)
        assert output.attentions is not None
        output.diagonals = output.attentions.diagonal(dim1=-2, dim2=-1)

    return processed_outputs


def process_batch_attentions(
    attn_outputs: tuple[tuple[torch.Tensor]], output_ids: torch.Tensor, reduce_mean=True, device=None,
):
    """Returns a tensor of shape (batch_size, n_layers, n_heads, n_tokens, n_tokens)."""
    # input attentions has shape (n_output_tokens, n_layers, batch_size, n_heads, seq_len, seq_len)
    batch_size, n_tokens = output_ids.shape
    n_heads = attn_outputs[0][0].shape[1]
    n_layers = len(attn_outputs[0])

    attn_shape = (
        batch_size, n_tokens - 1, n_tokens - 1
    ) if reduce_mean else (
        batch_size, n_layers, n_heads, n_tokens - 1, n_tokens - 1
    )

    attention_matrices = torch.zeros(
        attn_shape,
        dtype=attn_outputs[0][0].dtype,
        device=device,
    )

    n_output_tokens = len(attn_outputs)
    n_input_tokens = n_tokens - n_output_tokens

    # the first map has shape (head, n_input_tokens, n_input_tokens)
    # the subsequent i-th (from 1) maps have shape (head, 1, n_input_tokens + i)
    for i, attn_all_layers in enumerate(attn_outputs):
        # attn_maps has shape (batch_size, n_layer, n_heads, seq_len, seq_len)
        attn_maps = torch.stack(attn_all_layers).transpose(0, 1)
        if reduce_mean:
            attn_maps = attn_maps.mean(dim=(1, 2))

        if i == 0:
            attention_matrices[..., :n_input_tokens, :n_input_tokens] = attn_maps
        else:
            attention_matrices[..., n_input_tokens + i - 1, :n_input_tokens + i] = attn_maps[..., 0, :]

    return attention_matrices


def process_batch_hidden_states(
    hidden_states: tuple[tuple[torch.Tensor]],
    device=None,
):
    """Returns a tensor of shape (batch_size, n_layers, n_tokens, hidden_dim)"""
    batch_size, n_input_tokens, hidden_dim = hidden_states[0][0].shape
    n_tokens = len(hidden_states) + n_input_tokens - 1
    n_layers = len(hidden_states[0])

    hidden_tensor = torch.zeros(
        (batch_size, n_layers, n_tokens, hidden_dim),
        dtype=hidden_states[0][0].dtype,
        device=device,
    )

    for i, hidden_all_layers in enumerate(hidden_states):
        # hidden has shape (batch_size, n_layers, n_tokens, hidden_dim)
        hidden = torch.stack(hidden_all_layers).transpose(0, 1)

        if i == 0:
            hidden_tensor[..., :n_input_tokens, :] = hidden
        else:
            hidden_tensor[..., n_input_tokens + i - 1, :] = hidden[..., 0, :]

    return hidden_tensor


def check_pad_location(mask: torch.Tensor) -> torch.Tensor:
    """
    Checks if the pad tokens form a prefix and/or a suffix for each row.

    Args:
        mask (torch.Tensor): A 2D tensor of 0s and 1s of shape (N, L).

    Returns:
        torch.Tensor: A 1D boolean tensor of shape (N,) where True indicates
                      a valid pattern for the corresponding row.

    Raises:
        ValueError: If any row in the mask contains only 1s.
    """
    if mask.ndim != 2:
        raise ValueError("Input must be a 2D tensor.")

    N, L = mask.shape

    # A mask where True indicates a '0' in the input tensor.
    zeros_mask = (mask == 0)

    # 1. Count the number of zeros in each row.
    num_zeros = zeros_mask.sum(dim=1)

    # 2. NEW: Explicitly check for the all-1s case and raise an error.
    if torch.any(num_zeros == 0):
        raise ValueError("Invalid mask: found at least one row containing all 1s.")

    # 3. Rows that are all zeros are always valid.
    is_valid = (num_zeros == L)

    # 4. Identify rows with a mix of 0s and 1s that need checking.
    rows_to_check = ~(is_valid)

    # If no rows need further checking, we can return.
    if not torch.any(rows_to_check):
        return is_valid

    # --- Process only the rows that need checking ---
    sub_mask = mask[rows_to_check]
    sub_zeros_mask = zeros_mask[rows_to_check]
    sub_num_zeros = num_zeros[rows_to_check]
    sub_L = sub_mask.shape[1]

    # 5. Find the index of the first and last '0'.
    first_zero_idx = torch.argmax(sub_zeros_mask.int(), dim=1)
    last_zero_idx = (sub_L - 1) - torch.argmax(torch.fliplr(sub_zeros_mask).int(), dim=1)

    # 6. The core check: Are all zeros contiguous?
    span_length = last_zero_idx - first_zero_idx + 1
    valid_in_subset = (sub_num_zeros == span_length)

    # 7. Place the results for the checked rows back into the main tensor.
    is_valid[rows_to_check] = valid_in_subset

    return is_valid


def trim_pad_output(outputs_ids: torch.Tensor, pad_token_id: int) -> list[torch.Tensor]:
    """Removes padding token from the outputs.
    Args:
        outputs_ids: A tensor of shape (n_inputs, n_tokens).
        pad_token_id: The ID of the padding token.
    Returns:
        A list of tensors of length (n_inputs).
    """
    # create a mask where True indicates a padding token
    pad_mask = outputs_ids == pad_token_id
    if not check_pad_location(pad_mask).all():
        raise ValueError("Padding tokens must form a prefix and/or suffix.")

    outputs = [
        output_ids[row_mask] for output_ids, row_mask in zip(outputs_ids, ~pad_mask)
    ]
    return outputs


def trim_pad_internals(
    attentions: Optional[torch.Tensor], hidden_states: Optional[torch.Tensor],
    outputs_ids: torch.Tensor, pad_token_id: int
) -> list[ModelInternal]:
    """Removes padding token from the outputs and trims the attention matrix accordingly.
    Args:
        attentions: A tensor of shape (n_inputs, ..., n_tokens, n_tokens).
        hidden_states: A tensor of shape (n_inputs, ..., n_tokens, hidden_dim).
        outputs_ids: A tensor of shape (n_inputs, n_tokens).
        pad_token_id: The ID of the padding token.
    Returns:
        A list of tuple of tensors, where each tuple contains:
            - A tensor of shape (..., n_tokens - n_pads, n_tokens - n_pads).
            - A tensor of shape (..., n_tokens - n_pads, hidden_dim).s
            - A tensor of shape (n_tokens - n_pads,).
    """
    outputs = []

    if hidden_states is None:
        hidden_states = [None] * len(outputs_ids)

    for attn_matrix, hidden_matrix, output_ids in zip(attentions, hidden_states, outputs_ids):
        # find the length of the padding suffix
        pad_length = 0
        while pad_length < len(output_ids) and output_ids[-(pad_length + 1)] == pad_token_id:
            pad_length += 1
        assert pad_length == 0 or all(output_ids[-pad_length:] == pad_token_id), "Padding token mismatch"

        if pad_length == 0:
            outputs.append(ModelInternal(output_ids, attn_matrix, hidden_matrix))
        else:
            outputs.append(ModelInternal(
                output_ids=output_ids[:-pad_length],
                attentions=attn_matrix[..., :-pad_length, :-pad_length],
                hidden_states=(hidden_matrix[..., :-pad_length, :] if hidden_matrix is not None else None),
            ))
    return outputs


def contract_attention(attentions: torch.Tensor, groups: Sequence[torch.Tensor]):
    """Contract attention matrices based on the provided groups.
    Args:
        attentions: A tensor of shape (..., n_tokens, n_tokens).
        groups: An iterable of tensors, where each tensor contains a mask of indices for a group.
    Returns:
        A tensor of shape (..., n_groups, n_groups), where n_groups is the number of groups.
    """
    if attentions.dim() < 2:
        raise ValueError(f"Expected attentions to have at least 2 dimensions, got {attentions.dim()}")

    n_groups = len(groups)
    contracted_attention = torch.zeros((*attentions.shape[:-2], n_groups, n_groups), dtype=attentions.dtype, device=attentions.device)

    # assert that all groups are non-empty and do not overlap and that they cover all tokens
    if not torch.any(torch.stack(groups, dim=0), dim=0).all():
        raise ValueError("Groups must cover all tokens")
    if not all(group_i.sum() > 0 for group_i in groups):
        raise ValueError("All groups must be non-empty")
    if groups[0].shape[0] != attentions.shape[-1]:
        raise ValueError(f"Group shape {groups[0].shape} does not match attention shape {attentions.shape[-1]}")

    for i, group_i in enumerate(groups):
        for j, group_j in enumerate(groups):
            mask = group_i[..., None] & group_j
            contracted_attention[..., i, j] = attentions[..., mask].sum(dim=-1).mean(dim=-1)

    return contracted_attention

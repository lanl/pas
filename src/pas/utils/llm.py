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
"""Token-level text processing for mapping words to token positions.

Provides utilities for finding word boundaries in tokenized sequences,
locating specific words by whole-word matching, and mapping character
positions back to token indices. Used by CHAIR token labeling.
"""

import re
from bisect import bisect_right
from typing import Sequence

import transformers


def get_sentence_start_index(token_ids: Sequence[int], idx: int, tokenizer):
    """
    Returns a list of indices from the start of the sentence up to and including idx,
    using only the period '.' as a separator.

    Raises:
        ValueError: If idx is not a valid index for the token_ids list.
    
    Args:
        token_ids (list): The list of token IDs.
        idx (int): The index of the token within the list.
        tokenizer: The tokenizer object.

    Returns:
        The index of the token immediately after the last period before idx.
    """
    # Check if the provided index is valid.
    if not (0 <= idx < len(token_ids)):
        raise ValueError(f"Index {idx} is out of bounds for the token list of length {len(token_ids)}")

    # Get the token ID for the period.
    period_id = tokenizer.convert_tokens_to_ids('.')

    start_index = 0

    # Search backward from idx to find the start of the sentence.
    # The start is considered the token immediately after the last period.
    for i in range(idx, -1, -1):
        if token_ids[i] == period_id:
            start_index = i + 1
            break
            
    return start_index


def find_word_boundaries(
    token_ids: list[int],
    target_idx: int,
    tokenizer: transformers.PreTrainedTokenizerBase,
) -> tuple[int, int]:
    """
    Finds the start and end token indices of the word that contains the token at target_idx.

    This function is model-agnostic. It works by decoding the token sequence into a
    string and then identifying word boundaries based on whitespace. This avoids
    making assumptions about a specific tokenizer's subword marking scheme.

    Args:
        token_ids: A list of token IDs from the tokenizer.
        target_idx: The index of the token within token_ids for which to find the word.
        tokenizer: The tokenizer instance (e.g., from AutoTokenizer) used to
                   generate the token_ids.

    Returns:
        A tuple (start_index, end_index) representing the slice of token_ids
        that corresponds to the full word.

    Raises:
        ValueError: If target_idx is out of bounds.
    """
    # --- 1. Input Validation ---
    if not 0 <= target_idx < len(token_ids):
        raise ValueError(
            f"target_idx {target_idx} is out of bounds for token_ids of length {len(token_ids)}."
        )

    # --- 2. Find Character Span of the Target Word in the Decoded String ---

    # Decode the full sequence to get the ground-truth string.
    # We set clean_up_tokenization_spaces=False to preserve the exact string
    # representation and accurately map tokens to characters.
    full_text = tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)

    # To find the character span of our target token, we decode the sequence
    # up to the token and up to and including the token. The difference in
    # length gives us the span.
    text_up_to_token = tokenizer.decode(
        token_ids[0:target_idx], clean_up_tokenization_spaces=False
    )
    text_up_to_including_token = tokenizer.decode(
        token_ids[0 : target_idx + 1], clean_up_tokenization_spaces=False
    )
    
    token_char_start = len(text_up_to_token)
    token_char_end = len(text_up_to_including_token)

    # Now, expand from the token's character span to find the boundaries of the
    # entire word based on whitespace.
    word_char_start = token_char_start
    while word_char_start > 0 and not full_text[word_char_start - 1].isspace():
        word_char_start -= 1

    word_char_end = token_char_end
    while word_char_end < len(full_text) and not full_text[word_char_end].isspace():
        word_char_end += 1

    # --- 3. Map Character Word Span Back to Token Indices ---

    start_token_idx = -1
    end_token_idx = -1

    # To avoid repeated decoding in a loop, we can pre-calculate the
    # character spans for all tokens.
    token_char_spans = []
    for i in range(len(token_ids)):
        start = len(tokenizer.decode(token_ids[0:i], clean_up_tokenization_spaces=False))
        end = len(tokenizer.decode(token_ids[0:i+1], clean_up_tokenization_spaces=False))
        token_char_spans.append((start, end))

    # Find all tokens that overlap with the word's character span.
    for i, (span_start, span_end) in enumerate(token_char_spans):
        # A token is part of the word if it has a non-zero overlap with the word's span.
        # Overlap exists if one span starts before the other one ends.
        if span_start < word_char_end and span_end > word_char_start:
            if start_token_idx == -1:
                start_token_idx = i  # Set the start index for the first overlapping token
            end_token_idx = i  # Keep updating to find the last overlapping token

    # This should not happen if target_idx is valid, but as a fallback:
    if start_token_idx == -1:
        return target_idx, target_idx

    return start_token_idx, end_token_idx


def find_word_position(output_tokens: Sequence[str], word: str):
    """
    Finds the starting token index of a whole word by checking both left and
    right boundaries.
    """
    # 1. Create the full string from all tokens first.
    full_text = "".join(output_tokens)

    # 2. Define a regex pattern to find the whole word, ignoring case.
    # \b is a word boundary, ensuring we don't match parts of words.
    # re.escape handles cases where the word itself might contain special characters.
    pattern = r'\b' + re.escape(word) + r'\b'
    match = re.search(pattern, full_text, re.IGNORECASE)

    # 3. If no whole-word match is found, return -1.
    if not match:
        return -1

    # 4. A match was found. Get its starting character position.
    match_start_char = match.start()

    # 5. Map the character position back to the index of the token where the
    #    word starts.
    char_count = 0
    for i, token in enumerate(output_tokens):
        # Check if the match's starting character falls within the span
        # of the current token.
        if char_count <= match_start_char < char_count + len(token):
            return i
        char_count += len(token)

    return -1 # Should not be reached if a match was found


def find_all_word_positions(output_tokens: Sequence[str], words: Sequence[str]) -> list[int]:
    """
    Finds the starting token index for each word in an ordered list of words.

    This function assumes the words in the 'words' list appear in the text
    in the same relative order. It performs a "whole word" search, meaning
    it won't match "ball" inside of "baseball".

    Args:
        output_tokens: A list of strings representing the text.
        words: An ordered list of words to find within the text.

    Returns:
        A list of integers, where each integer is the starting token index
        for the corresponding word.

    Raises:
        ValueError: If a word in the sequence is not found in the text after
                    the previous word.
    """
    if not words:
        return []

    # 1. Create the full text and a map of character positions to token indices
    #    for efficient lookups later.
    full_text = "".join(output_tokens)
    
    # This list stores the starting character position of each token.
    # 
    token_start_chars = []
    current_pos = 0
    for token in output_tokens:
        token_start_chars.append(current_pos)
        current_pos += len(token)

    # 2. Iterate through the words, searching for each one in order.
    start_positions = []
    search_offset = 0  # The character position to start the next search from.

    for word in words:
        # Use a regex with word boundaries (\b) for a "whole word" search.
        # Compiling the regex is efficient if used in a loop.
        pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
        
        # Search for the pattern in the full text, starting from our offset.
        match = pattern.search(full_text, pos=search_offset)

        if not match:
            raise ValueError(f"Word '{word}' not found in sequence after previous word.")

        # 3. Map the match's character position back to a token index.
        match_start_char = match.start()
        
        # bisect_right finds the insertion point, and subtracting 1 gives us the
        # index of the token that contains the start of the match.
        token_index = bisect_right(token_start_chars, match_start_char) - 1
        start_positions.append(token_index)
        
        # 4. Update the offset to the end of the current match for the next search.
        search_offset = match.end()

    return start_positions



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
"""Pydantic and dataclass schemas for data exchange between PAS pipeline stages.

Defines structured types for COCO samples, generated captions, model outputs,
and type adapters for batch serialization/deserialization.
"""

from dataclasses import dataclass
from typing import List, Optional

from pydantic import BaseModel, TypeAdapter
import torch


@dataclass
class ModelInternal:
    """Raw model outputs for a single sample (token IDs, attention, hidden states)."""

    output_ids: torch.Tensor
    attentions: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
    diagonals: Optional[torch.Tensor] = None


class COCOImage(BaseModel):
    """Reference to a COCO image by its integer ID."""

    image_id: int


class Text(BaseModel):
    """A text prompt to be paired with an image."""

    prompt: str


class COCOSample(BaseModel):
    """An (image, prompt) pair used as input for caption generation."""

    image: COCOImage
    text: Text


class COCOOutputJSON(BaseModel):
    """Serializable output of a captioning run: input sample, caption, and token IDs."""

    input: COCOSample
    caption: str
    output_ids: List[int]


@dataclass
class COCOOutputInternal:
    """Pairs a COCO input sample with the full model internal state."""

    input: COCOSample
    output: ModelInternal


COCOSampleAdapter = TypeAdapter(List[COCOSample])
"""Type adapter for batch validation of ``List[COCOSample]`` from JSON."""

COCOOutputJSONAdapter = TypeAdapter(List[COCOOutputJSON])
"""Type adapter for batch validation of ``List[COCOOutputJSON]`` from JSON."""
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
"""CLI argument parsers and shared constants for PAS scripts."""

from pathlib import Path
from typing import Literal

default_output_root = Path("experiments")

SUPPORTED_MODELS = [
    "llava-1.5-7b",
    "llava-1.5-13b",
    "instructblip-vicuna-7b",
    "instructblip-vicuna-13b",
    "minigpt4",
    "shikra",
    "cambrian-13b"
]
SUPPORTED_DATASETS = [
    "coco",
    "voc",
]
SUPPORTED_DATASETS_LITERAL = Literal['coco', 'voc']

def add_caption_args(parser) -> "argparse.ArgumentParser":
    """Add captioning-related arguments (tokens, device, batch size, etc.)."""
    parser.add_argument(
        "--max_new_tokens", type=int, default=512,
        help="Maximum number of new tokens to generate."
    )
    parser.add_argument(
        "--deterministic", action="store_true",
        help="Use deterministic mode for reproducibility."
            "Defaults to False, which is faster but less reproducible.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size for processing images. Defaults to 1."
    )
    parser.add_argument(
        "--num_workers", type=int, default=1,
        help="Number of workers for DataLoader. Defaults to 1."
    )
    parser.add_argument(
        "--device", type=str,
        help="Device to use for computation. Defaults to 'cuda', 'mps' if available, else 'cpu'.",
    )
    return parser


def add_experiment_args(parser) -> "argparse.ArgumentParser":
    """Add experiment name and output root directory arguments."""
    parser.add_argument(
        "--exp_name", type=str, required=True,
        help="Name of the experiment. Used for reading/writing experiment data."
    )
    parser.add_argument(
        "--output_root", type=Path,
        help=f"Path to the directory where the experiment folder resides. Defaults to '{default_output_root}'",
        default=default_output_root,
    )
    return parser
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
"""Run CHAIR evaluation on caption files and optionally save detailed results.

This script wraps the CHAIR evaluator to compute hallucination metrics on
COCO-style captions stored as JSON/JSONL. It supports caching a pre-built
CHAIR object for fast re-runs.
"""

# adapted from https://github.com/YUECHE77/SPIN/blob/34c0565c9bda5ee46a39c9be90e584605e22c72c/chair.py
import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict

from dotenv import find_dotenv, dotenv_values

from pas.evaluate.chair import CHAIR

# Check your path
# nltk.data.path.append('/path/to/nltk_data')

def save_hallucinated_words(cap_file: str, cap_dict: Dict[str, Any]) -> None:
    """Write CHAIR evaluation outputs to a JSON file."""
    with open(cap_file, "w") as f:
        json.dump(cap_dict, f, indent=2, ensure_ascii=False)

def print_metrics(hallucination_cap_dict: Dict[str, Any]) -> None:
    """Print summary metrics from CHAIR outputs."""
    sentence_metrics = hallucination_cap_dict["overall_metrics"]

    for k, v in sentence_metrics.items():
        k_str = str(k).ljust(10)
        v_str = f"{v * 100:.01f}"
        print(k_str, v_str, sep=": ")

def _load_envs() -> Dict[str, str]:
    """Load .env values from the project root (or nearest parent)."""
    return dotenv_values(find_dotenv(".env"))

def _default_coco_path(envs: Dict[str, str]) -> Path:
    """Resolve the COCO annotations path from .env."""
    coco_root = envs.get("COCO_PATH")
    if not coco_root:
        raise ValueError(
            "COCO_PATH is not set. Add it to your .env file, e.g. COCO_PATH=/path/to/coco"
        )
    return Path(coco_root) / "annotations"

def main() -> None:
    envs = _load_envs()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cap_file",
        type=str,
        default="",
        help="Path to JSON/JSONL storing image ids and captions (list of dicts).",
    )
    parser.add_argument(
        "--image_id_key",
        type=str,
        default="image_id",
        help="Key for COCO image id in each caption entry.",
    )
    parser.add_argument(
        "--caption_key",
        type=str,
        default="caption",
        help="Key for the caption text in each entry.",
    )

    parser.add_argument(
        "--cache",
        type=str,
        default="data/chair_coco.pkl",
        help="Pickled CHAIR evaluator for fast loading.",
    )
    parser.add_argument(
        "--coco_path",
        type=str,
        default=str(_default_coco_path(envs)),
        help="COCO annotations path used to build CHAIR if cache is missing.",
    )

    parser.add_argument(
        "--save_path",
        type=str,
        default="./tmp/chair_debug.json",
        help="Where to save CHAIR outputs for debugging.",
    )

    args = parser.parse_args()

    if args.cache and os.path.exists(args.cache):
        evaluator = pickle.load(open(args.cache, "rb"))
        print(f"loaded evaluator from cache: {args.cache}")
    else:
        print(f"cache not setted or not exist yet, building from scratch...")
        evaluator = CHAIR(args.coco_path)
        pickle.dump(evaluator, open(args.cache, "wb"))
        print(f"cached evaluator to: {args.cache}")

    cap_dict = evaluator.compute_chair(args.cap_file, args.image_id_key, args.caption_key)
    print_metrics(cap_dict)

    if args.save_path:
        save_hallucinated_words(args.save_path, cap_dict)

if __name__ == "__main__":
    main()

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
"""Stage 1: Sample random images from COCO or Pascal VOC and create prompts.

Generates a ``gen_input.json`` file containing image IDs paired with
model-specific prompts, ready for the captioning stage.
"""

import os
import json
import logging
import argparse
import random
from pathlib import Path

from dotenv import load_dotenv, find_dotenv
from torchvision.datasets import VOCDetection

import pas.constants as constants
from pas.utils.coco import load_coco_val2014, get_random_coco_ids
from pas.utils.model import build_prompt
from pas.utils.schemas import COCOSample, COCOImage, Text
from pas.utils.args import SUPPORTED_MODELS, SUPPORTED_DATASETS, add_experiment_args
from pas.experiments import save_experiment, ExperimentData


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def parse_args():
    """Parse and return command line arguments."""
    parser = argparse.ArgumentParser(description="Generate captioning prompts for a dataset on random image IDs.")
    parser = add_experiment_args(parser)
    parser.add_argument(
        "--dataset", type=str,
        choices=SUPPORTED_DATASETS,
        help="Dataset to use.",
    )
    parser.add_argument(
        "--prompt_key", type=str,
        help="Key of user prompt to use",
        default='base',
    )
    parser.add_argument(
        "--num_samples", type=int, default=2000,
        help="Number of samples to process from the dataset. " \
            "If -1, all samples will be processed. " \
            "Defaults to 2000.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="The seed used to randomly sample image IDs. Defaults to 42",
    )
    parser.add_argument(
        "--filter_objects", nargs='+',
        help="List of object names to filter images by. " \
             "If provided, only images containing these objects will be sampled. " \
             "If not provided, all images will be sampled.",
        type=str,
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Model name (e.g., llava-1.5-7b, minigpt4, shikra)",
        choices=SUPPORTED_MODELS,
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Whether to overwrite existing experiment data. Defaults to False.",
    )

    return parser.parse_args()

def main(args, env_values):
    if args.dataset == 'coco':
        # load COCO
        coco = load_coco_val2014(Path(env_values["COCO_PATH"]))

        # get random image IDs
        image_ids = get_random_coco_ids(coco, k=args.num_samples, filter_objects=args.filter_objects, seed=args.seed)

    elif args.dataset == 'voc':
        # load pascal voc
        voc = VOCDetection(root=Path(env_values["VOC_PATH"]), year='2012', image_set='val')

        random.seed(args.seed)
        image_ids = random.choices(
            population=range(len(voc)),
            k=args.num_samples if args.num_samples != -1 else len(voc),
        )

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # build the prompt
    prompt = build_prompt(constants.USER_PROMPTS[args.prompt_key], args.model)
    logger.info("Full prompt: %s", prompt)

    # create the output data
    data = [
        COCOSample(
            image=COCOImage(image_id=image_id),
            text=Text(prompt=prompt),
        ).model_dump()
        for image_id in image_ids
    ]

    output_path = args.output_root / args.exp_name / "gen_input.json"
    save_experiment(
        name=args.exp_name,
        output_root=args.output_root,
        data=ExperimentData(
            experiment_name=args.exp_name,
            dataset_name=args.dataset,
            model_name=args.model,
            prompt_key=args.prompt_key,
            generation_input_json=output_path,
        ),
        overwrite=args.overwrite,
    )
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f)

    logger.info(f"Saved {len(data)} records to {output_path}")

if __name__ == "__main__":
    load_dotenv(find_dotenv(".env"))

    args = parse_args()
    main(args=args, env_values=os.environ)

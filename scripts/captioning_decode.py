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
"""Stage 2 (variant): Generate captions with configurable decoding strategies.

Supports beam search, top-k, top-p, and temperature sampling in addition
to the default greedy decoding provided by ``captioning.py``.
"""

import os
import argparse
import logging
import json
from typing import Sequence

from dotenv import load_dotenv, find_dotenv
import torch
from tqdm import tqdm

from pas.utils import init_seeds
from pas.utils.model import load_model, extract_caption_from_generation, cnt_extract_errors
from pas.utils.args import add_caption_args, add_experiment_args
from pas.utils.coco import create_dataloader, load_samples_json, get_dataset_root
from pas.utils.schemas import COCOOutputJSON
from pas.utils.internal import trim_pad_output
from pas.experiments import load_experiment, save_experiment

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

logger.info("Finished importing libraries.")


def parse_args():
    """Parse and return command line arguments."""
    parser = argparse.ArgumentParser(description="Run Chair evaluation on COCO dataset.")
    parser = add_caption_args(parser)
    parser = add_experiment_args(parser)
    parser.add_argument(
        "--output_name", type=str, default="generation.json",
        help="Name of the output JSON file to save generations. Defaults to generation.json"
    )
    parser.add_argument(
        "--do_sample", action='store_true',
        help="Whether to use sampling during generation."
    )
    parser.add_argument(
        "--num_beams", type=int, default=1,
        help="Number of beams for beam search. Defaults to 1."
    )
    parser.add_argument(
        "--top_k", type=int, 
        help="Top-k sampling parameter. If not set, top-k sampling is not used."
    )
    parser.add_argument(
        "--top_p", type=float,
        help="Top-p (nucleus) sampling parameter. If not set, top-p sampling is not used."
    )
    return parser.parse_args()


def model_generate(
    model, processor, dataloader, max_new_tokens: int, device: str, args,
):
    outputs: list[torch.Tensor] = []
    for batch in tqdm(dataloader):
        _ = batch.pop('index')
        inputs = batch.to(device, dtype=torch.float16)

        with torch.inference_mode():
            raw_outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=args.do_sample,
                num_beams=args.num_beams,
                top_k=args.top_k,
                top_p=args.top_p,
            )

            unpadded_outputs = trim_pad_output(
                outputs_ids=raw_outputs.detach().cpu(),
                pad_token_id=processor.tokenizer.pad_token_id
            )
            outputs.extend(unpadded_outputs)

    return outputs


def main(args: argparse.Namespace, env_values):
    experiment = load_experiment(args.exp_name, args.output_root)

    device = args.device if args.device is not None else (
        'mps' if torch.backends.mps.is_available() else
        ('cuda' if torch.cuda.is_available() else 'cpu')
    )
    logger.info("Using device: %s", device)

    # handle paths
    if experiment.generation_output_json is None:
        experiment.generation_output_json = args.output_root / args.exp_name / args.output_name
    assert experiment.generation_output_json is not None

    if experiment.generation_output_json.exists():
        logger.warning(
            "Output JSON path %s already exists. It will be overwritten.",
            experiment.generation_output_json
        )

    logger.info("Output JSON path: %s", experiment.generation_output_json)

    assert experiment.generation_input_json is not None, \
        "Experiment does not have generation_input_json defined."

    # load the model and data
    model, processor = load_model(experiment.model_name, device_map=device)
    samples = load_samples_json(experiment.generation_input_json)
    dataloader = create_dataloader(
        data=samples,
        root=get_dataset_root(experiment.dataset_name, env_values),
        dataset_name=experiment.dataset_name,
        processor=processor,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    # run captioning
    generations = model_generate(
        model, processor, dataloader,
        max_new_tokens=args.max_new_tokens,
        device=device,
        args=args,
    )

    # InstructBLIP forward only supports up to 512 tokens (including image tokens),
    # so we truncate the generations to 512 tokens
    if experiment.model_name.startswith("instructblip"):
        generations = [generation[:512] for generation in generations]

    # parse the outputs
    outputs = [
        COCOOutputJSON(
            input=sample,
            caption=extract_caption_from_generation(
                model_name=experiment.model_name,
                output_ids=generation.tolist(),
                processor=processor,
            ),
            output_ids=generation.tolist(),
        ) for sample, generation in zip(samples, generations)
    ]

    # log number of extraction errors for minigpt4
    if experiment.model_name.startswith("minigpt4"):
        logger.info("Number of extraction errors: %d", cnt_extract_errors)

    logger.info("Obtained %d outputs", len(outputs))

    # save the generations
    with open(experiment.generation_output_json, "w", encoding='utf-8') as f:
        json.dump([output.model_dump() for output in outputs], f, default=str)

    # update the experiment data to include the output path
    save_experiment(
        name=args.exp_name,
        output_root=args.output_root,
        data=experiment,
        overwrite=True,
    )

    logger.info("Saved outputs to %s", experiment.generation_output_json)


if __name__ == "__main__":
    load_dotenv(find_dotenv(".env"))
    init_seeds()

    args = parse_args()

    if args.deterministic:
        # see https://docs.pytorch.org/docs/stable/notes/randomness.html
        logger.info("Using deterministic mode for reproducibility.")
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    else:
        logger.info("Using non-deterministic mode for speed.")

    main(args=args, env_values=os.environ)
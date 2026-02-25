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
"""Experimental: Compute hallucination scores using reference-image logit comparisons.

An alternative scoring approach that compares output logits when conditioned
on the original image vs. reference images to detect hallucinated objects.
"""

import os
import logging
import json
from pathlib import Path
import requests
import pprint
import random
from collections import defaultdict
import argparse
from typing import Sequence, Any, Generator, Mapping, Literal

from PIL import Image
from dotenv import find_dotenv, load_dotenv
import torch
from torch.nn import Module
from torch.utils.data import DataLoader
from torch.nn.functional import log_softmax
from tqdm.auto import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score

from pas.utils import load_model
from pas.utils.args import SUPPORTED_DATASETS_LITERAL
from pas.utils.coco import (
    create_dataloader, add_chair_token_labels, evaluate_chair_coco, find_first_mentions_and_prev, get_dataset_root, load_evaluator
)
from pas.utils.model import find_prompt_end_idx, partition_tokens
from pas.utils.schemas import COCOSample, COCOImage, Text, COCOOutputJSONAdapter, COCOOutputJSON
from pas.experiments import load_experiment
from pas.evaluate.chair import CHAIR


#
# Global Setup
#

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

load_dotenv(find_dotenv(".env"))

device = 'mps' if torch.backends.mps.is_available() else 'cuda:0'
seed = 42

#
# Function Definitions
#

def run_batches(model: Module, dataloader: DataLoader) -> Generator[torch.Tensor, None, None]:
    for batch in dataloader:
        _ = batch.pop('index')
        batch = batch.to(device)
        with torch.inference_mode():
            outputs = model(**batch)

        logits = outputs.logits.detach()

        yield from logits


def log_average_probs(log_probs: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Calculates the log of the average of probabilities along a specified axis.

    Args:
        log_probs (torch.Tensor): A tensor of log-probabilities.
        dim (int): The axis to average over.

    Returns:
        torch.Tensor: The log-probability corresponding to the average probability.
    """
    n = log_probs.size(dim)
    return torch.logsumexp(log_probs, dim=dim) - torch.log(torch.tensor(n, dtype=log_probs.dtype, device=log_probs.device))


def compute_scores_from_logits(dep_logits: torch.Tensor, ref_logits: torch.Tensor, objects: Sequence[int]) -> dict[str, list[float]]:
    """
    Compute various scores based on the dependent and reference logits.

    Args:
        dep_logits (torch.Tensor): The logits of the dependent distribution, has shape (num_objects, vocab_size).
        ref_logits (torch.Tensor): The logits from the reference model, has shape (num_ref_images, num_objects, vocab_size).
        objects (Sequence[int]): The object token IDs to extract logits for.

    Returns:
        dict[str, list[float]]: A dictionary containing various computed scores.
    """
    scores = {}

    num_objects = dep_logits.shape[0]
    object_indices = (range(num_objects), objects)

    dep_log_probs = log_softmax(dep_logits, dim=-1)
    dep_probs = torch.exp(dep_log_probs)
    dep_entropy = -torch.sum(dep_probs * dep_log_probs, dim=-1)

    # average logit-based scores
    avg_logits_ref_logits = ref_logits.mean(dim=0)
    avg_logits_ref_log_probs = log_softmax(avg_logits_ref_logits, dim=-1)
    avg_logits_ref_probs = torch.exp(avg_logits_ref_log_probs)
    avg_logits_ref_entropy = -torch.sum(avg_logits_ref_probs * avg_logits_ref_log_probs, dim=-1)

    scores['avg_logits_diff_logit'] = dep_logits[object_indices] - avg_logits_ref_logits[object_indices]
    scores['avg_logits_diff_log_probs'] = dep_log_probs[object_indices] - avg_logits_ref_log_probs[object_indices]
    scores['avg_logits_diff_probs'] = dep_probs[object_indices] - avg_logits_ref_probs[object_indices]
    scores['avg_logits_kl_div'] = torch.sum(avg_logits_ref_probs * (avg_logits_ref_log_probs - dep_log_probs), dim=-1)
    scores['avg_logits_entropy_diff'] = avg_logits_ref_entropy - dep_entropy

    # average probability-based scores
    avg_probs_ref_log_probs = log_average_probs(log_softmax(ref_logits, dim=-1), dim=0)
    avg_probs_ref_probs = torch.exp(avg_probs_ref_log_probs)
    avg_probs_ref_entropy = -torch.sum(avg_probs_ref_probs * avg_probs_ref_log_probs, dim=-1)

    scores['avg_probs_diff_log_probs'] = dep_log_probs[object_indices] - avg_probs_ref_log_probs[object_indices]
    scores['avg_probs_diff_probs'] = dep_probs[object_indices] - avg_probs_ref_probs[object_indices]
    scores['avg_probs_kl_div'] = torch.sum(avg_probs_ref_probs * (avg_probs_ref_log_probs - dep_log_probs), dim=-1)
    scores['avg_probs_entropy_diff'] = avg_probs_ref_entropy - dep_entropy

    assert all(len(v) == num_objects for v in scores.values()), "All score lists must have the same length as the number of objects."

    return { k: v.tolist() for k, v in scores.items() }


def calculate_hallucination_scores(
    data: Sequence[COCOOutputJSON],
    eval_dicts: Sequence[dict[str, Any]],
    ref_images: list[COCOImage],
    model_name: str,
    dataset_name: Literal[SUPPORTED_DATASETS_LITERAL],
    dataset_root: Path,
    processor: Any,
    model: Module,
) -> dict[str, np.ndarray]:
    """
    Processes the data to calculate hallucination scores for object mentions.
    """
    labels: list[int] = []
    scores = defaultdict(list)

    url = "http://images.cocodataset.org/val2014/COCO_val2014_000000150358.jpg"
    sample_image = Image.open(requests.get(url, stream=True).raw).convert("RGB")

    for datum, eval_dict in zip(tqdm(data), eval_dicts):
        object_mentions = find_first_mentions_and_prev(eval_dict)
        
        run_samples: list[COCOSample] = [
            COCOSample(
                image=image,
                text=Text(prompt=datum.input.text.prompt + ' ' + datum.caption),
            ) for image in [datum.input.image] + ref_images
        ]
        
        inputs = processor(
            text=run_samples[0].text.prompt,
            images=sample_image,
            return_tensors='pt'
        )

        if model_name.startswith('minigpt4'):
            # for minigpt4, we need to expand the image tokens in the input_ids
            _, input_ids, _ = model.expand_image_tokens(**inputs.to(device))
        else:
            input_ids = inputs['input_ids']
        input_ids = input_ids.squeeze(0)

        prompt_end_idx = find_prompt_end_idx(model_name, input_ids.tolist())

        # label 1 = hallucination, 0 = non-hallucination
        mention_pos: list[int] = []
        objects: list[int] = []

        if not object_mentions:
            continue

        for mention in object_mentions:
            token_pos, obj = mention['pos'] + prompt_end_idx, mention['word']
            labels.append(1 if mention['hallucinated'] else 0)

            mention_pos.append(token_pos)
            objects.append(input_ids[token_pos + 1])

        dataloader = create_dataloader(
            run_samples,
            root=dataset_root,
            dataset_name=dataset_name,
            processor=processor,
            batch_size=len(run_samples),
            num_workers=0
        )

        # tensor of shape (num_ref_images + 1, num_objects, vocab_size)
        token_logits = torch.stack([
            # logit (before indexing) is of shape (seq_len, vocab_size)
            logit[mention_pos].detach().clone()
            for logit in run_batches(model, dataloader)
        ])

        # print(token_logits.shape, len(mention_pos))

        sample_scores = compute_scores_from_logits(
            dep_logits=token_logits[0],
            ref_logits=token_logits[1:],
            objects=objects
        )

        for k, v in sample_scores.items():
            scores[k].extend(v)

    return {
        "labels": np.array(labels),
    } | {
        k: -np.array(v) for k, v in scores.items()
    }   # negate scores so that higher is more likely to be a hallucination

#
# Main Execution
#

def main(args: argparse.Namespace, env_values: Mapping[str, str]) -> None:
    experiment = load_experiment(
        args.exp_name,
        args.output_root
    )
    print(experiment)

    # load the model
    model, processor = load_model(
        experiment.model_name, load_model=True, device_map=device,
    )

    # initialize CHAIR evaluator
    chair_pkl_root = Path(env_values.get('CHAIR_PICKLE_ROOT', 'data'))
    evaluator = load_evaluator(experiment.dataset_name, chair_pkl_root)

    # load generation data
    assert experiment.generation_output_json is not None, \
        "Experiment does not have generation_output_json defined."

    with open(experiment.generation_output_json, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # parse raw_data back to list of COCOOutputJSON
    data = COCOOutputJSONAdapter.validate_python(raw_data)

    # compute labels for every object mentioned in each caption
    eval_dicts, chair_matrics = evaluate_chair_coco(
        evaluator,
        data=[{"image_id": item.input.image.image_id, "caption": item.caption} for item in data],
    )
    print(chair_matrics)

    # find the position of each mention of any object
    add_chair_token_labels(
        eval_dicts,
        sequences=[processor.tokenizer.encode(item.caption, add_special_tokens=False) for item in data],
        processor=processor,
        evaluator=evaluator,
    )

    # make sure this function runs without error
    i = 0
    for eval_dict in eval_dicts:
        try:
            find_first_mentions_and_prev(eval_dict)
        except Exception as e:
            print(f"Error processing eval_dict {i}")
            raise e
        i += 1

    # get all COCO objects
    universe_set = list(set(evaluator.inverse_synonym_dict.values()) - {''})
    object_to_first_token: dict[str, int] = {
        obj : processor.tokenizer.encode(obj)[1] for obj in universe_set
    }
    logger.info("Found %d unique COCO objects.", len(universe_set)) # e.g. 80

    # obtain the reference images
    random.seed(seed)

    images_containing_object = defaultdict(list)

    for sample in eval_dicts:
        for gt_word in set(sample['mscoco_gt_words']):
            images_containing_object[gt_word].append(COCOImage(image_id=sample['image_id']))

    assert len(set(object_to_first_token.keys()).intersection(set(images_containing_object.keys()))) == len(object_to_first_token), \
        "Some objects do not have any images containing them."

    ref_images = [
        random.choice(v)
        for v in images_containing_object.values()
    ]

    # Calculate scores
    scores = calculate_hallucination_scores(
        data,
        eval_dicts,
        ref_images=ref_images,
        dataset_name=experiment.dataset_name,
        dataset_root=get_dataset_root(experiment.dataset_name, env_values),
        model_name=experiment.model_name,
        processor=processor,
        model=model,
    )

    # compute AUROC for each score type
    roc_auc = {}
    for k, values in tqdm(scores.items()):
        roc_auc[k] = roc_auc_score(scores['labels'], values)

    roc_auc = dict(sorted(roc_auc.items(), key=lambda item: item[1], reverse=True))

    max_auroc, max_key = max((v, k) for k, v in roc_auc.items())
    print(f"Best AUROC: {max_auroc:.4f} from {max_key}")

    pprint.pp(roc_auc)

    # save scores
    np.savez(
        experiment.raw_scores_path.parent / "induce_scores.npz",
        **scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script to compute f.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('exp_name', type=str, help="Experiment name")
    parser.add_argument('--output_root', type=Path, default="experiments/coco", help="Root directory for experiment outputs")
    # parser.add_argument('--samples-for-pi-average', type=int, default=20, help="Number of samples for pi average calculation")

    args = parser.parse_args()

    main(args, os.environ)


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
"""Stage 3: Compute CHAIR metrics, PAS scores, and baseline AUROC values.

Loads generated captions, runs CHAIR evaluation to identify hallucinated
objects, then computes attention-based (PAS) and logit-based (NLL, entropy)
scores per object mention and reports AUROC for each metric.
"""

import os
import logging
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Any, Tuple, Dict, List

from dotenv import find_dotenv, load_dotenv
import torch
import numpy as np
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score
from transformers.feature_extraction_utils import BatchFeature

from pas.utils import load_model
from pas.utils.coco import (
    create_dataloader, add_chair_token_labels, evaluate_chair_coco, get_dataset_root, find_first_mentions_and_prev, load_evaluator, CHAIR
)
from pas.utils.model import find_prompt_end_idx, partition_tokens
from pas.utils.schemas import COCOSample, Text, COCOOutputJSONAdapter
from pas.experiments import load_experiment, save_experiment, ExperimentData

# --- Constants & Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
BATCH_SIZE = 1 # Batch size is now a constant


def get_num_layers(model: torch.nn.Module, model_name: str) -> int:
    """Returns the number of layers in the language model based on the model type."""
    if 'instructblip' in model_name:
        return len(model.language_model.model.layers)
    elif 'minigpt4' in model_name:
        return len(model.minigpt4_model.llm_model.model.layers)
    elif model_name.startswith('shikra'):
        return len(model.shikra.llm_model.model.layers)
    elif model_name.startswith('cambrian'):
        return len(model.model.layers)
    
    return len(model.language_model.layers)

def calculate_scores(
    dataloader: torch.utils.data.DataLoader,
    eval_dicts: list,
    model: torch.nn.Module,
    processor: Any,
    experiment: ExperimentData,
    device: str,
    object_first_token_indices: Dict[str, int]
) -> Tuple[Dict[str, list], List[int]]:
    """
    Main loop to process data, forward pass through the model, and calculate various hallucination scores.
    """
    scores = defaultdict(list)
    labels: list[int] = []

    log_yet = False

    n_layers = get_num_layers(model, experiment.model_name)
    attn_layers_to_use = list(range(0, n_layers))

    for batch, eval_dict in zip(tqdm(dataloader, desc="Calculating Scores"), eval_dicts):
        _ = batch.pop('index')
        
        if isinstance(batch, BatchFeature):
            inputs = batch.to(device, dtype=torch.float16)
        else:
            # Cambrian only
            inputs = batch
            inputs["input_ids"] = inputs.pop("inputs").to(device)

        object_mentions = find_first_mentions_and_prev(eval_dict)

        with torch.inference_mode():
            outputs = model.forward(
                **inputs,
                output_attentions=True,
                output_hidden_states=True,
            )

            if experiment.model_name.startswith('instructblip'):
                outputs = outputs.language_model_outputs

            # outputs.attentions has shape (n_layers, batch_size, n_heads, seq_len, seq_len)
            # mean_attentions is mean over heads
            mean_attentions = torch.stack(outputs.attentions).detach().squeeze(1).mean(dim=1)  # (n_layers, seq_len, seq_len)
                
            # mean_attentions = torch.stack(
            #     [output.detach().mean(dim=1).squeeze(0) for output in outputs.attentions]
            # )  # (n_layers, seq_len, seq_len)
            global_attn = mean_attentions.mean(dim=0)  # (seq_len, seq_len)

            # outputs.hidden_states has shape (n_layers + 1, batch_size, seq_len, hidden_dim)
            hidden_states = torch.stack(outputs.hidden_states).detach().squeeze(1)  # (n_layers + 1, seq_len, hidden_dim)

            # obtain token masks

            # for some models, we need to manually expand image tokens
            if experiment.model_name.startswith('minigpt4'):
                _, input_ids, _ = model.expand_image_tokens(**inputs)
            elif experiment.model_name.startswith('cambrian'):
                input_ids = processor.expand_image_tokens(inputs['input_ids'], mean_attentions.shape[-1])
            else:
                input_ids = inputs['input_ids']

            prompt_end_idx = find_prompt_end_idx(experiment.model_name, input_ids[0].tolist())
            bos_mask, image_token_mask, instruction_token_mask, _ = partition_tokens(
                input_ids[0], processor, prompt_end_idx,
                trunc_last=False,
            )

            if not log_yet:
                logger.info("Number of image tokens: %d", image_token_mask.sum().item())
                log_yet = True


            # NOTE: all token positions refer to the position BEFORE the object
            # this means the logits and the attentions should be taken at the token_pos
            # but the hidden states in general should be taken at token_pos + 1
            for mention in object_mentions:
                token_pos = mention['pos'] + prompt_end_idx

                mention['embedding'] = hidden_states[:, token_pos + 1, :] # (n_layers + 1, hidden_dim,)

                # prelim is defined as the part after the prompt
                mention['prelim_attnention'] = mean_attentions[:, token_pos, prompt_end_idx:]

                # image attention
                mention['image_attention'] = mean_attentions[:, token_pos, image_token_mask]

                # bos attention
                mention['bos_attention'] = mean_attentions[:, token_pos, bos_mask]

                # instruction attention
                mention['instruction_attention'] = mean_attentions[:, token_pos, instruction_token_mask]

            # batch_size = 1, so squeeze the batch dimension
            logits = outputs.logits[0].detach()  # (seq_len, vocab_size)

        # label 1 = hallucination, 0 = non-hallucination
        for mention in object_mentions:
            token_pos, obj = mention['pos'] + prompt_end_idx, mention['word']
            labels.append(1 if mention['hallucinated'] else 0)

            # the index of the object (first) token in the vocabulary
            object_vocab_idx = input_ids[0, token_pos + 1].item()

            # high NLL => low likelihood => hallucination
            nll = -torch.nn.functional.log_softmax(logits[token_pos], dim=-1)[object_first_token_indices[obj]].item()
            scores['nll'].append(nll)

            # high entropy => high uncertainty => hallucination
            entropy = -torch.sum(torch.nn.functional.log_softmax(logits[token_pos], dim=-1) * torch.nn.functional.softmax(logits[token_pos], dim=-1)).item()
            scores['entropy'].append(entropy)

            # general layer attention scores
            for layer, prelim_attn, bos_attn, image_attn, ins_attn in zip(
                attn_layers_to_use,
                mention['prelim_attnention'],
                mention['bos_attention'],
                mention['image_attention'],
                mention['instruction_attention'],
                strict=True
            ):
                # for prelim, high attention => hallucination
                scores[f'prelim_attn_layer_{layer}'].append(prelim_attn.sum().item())
                # for image, bos, instruction, low attention => hallucination
                # thus we negate the scores here
                scores[f'image_attn_layer_{layer}'].append(-image_attn.sum().item())
                scores[f'bos_attn_layer_{layer}'].append(-bos_attn.sum().item())
                scores[f'instruction_attn_layer_{layer}'].append(-ins_attn.sum().item())

            # global attention scores
            scores['global_prelim_attn'].append(global_attn[token_pos, prompt_end_idx:].sum().item())
            scores['global_image_attn'].append(-global_attn[token_pos, image_token_mask].sum().item())
            scores['global_bos_attn'].append(-global_attn[token_pos, bos_mask].sum().item())
            scores['global_instruction_attn'].append(-global_attn[token_pos, instruction_token_mask].sum().item())
            scores['global_self_attn'].append(global_attn[token_pos, token_pos].item())

            # heads of layer 0 attention score:
            attention_layer_0 = outputs.attentions[0][0]    # (n_heads, seq_len, seq_len)
            for head, attn_head in enumerate(attention_layer_0):
                scores[f'layer_0_image_attn_head_{head}'].append(-attn_head[token_pos, image_token_mask].sum().item())
                scores[f'layer_0_bos_attn_head_{head}'].append(-attn_head[token_pos, bos_mask].sum().item())
                scores[f'layer_0_instruction_attn_head_{head}'].append(-attn_head[token_pos, instruction_token_mask].sum().item())
                scores[f'layer_0_prelim_attn_head_{head}'].append(attn_head[token_pos, prompt_end_idx:].sum().item())

    return scores, labels

def save_results(experiment, output_root_path, scores, labels, roc_auc):
    """Handles all file path creation and saving of results."""
    # File Paths and Saving
    experiment.metrics_path = experiment.metrics_path or experiment.generation_output_json.parent / "metrics.json"
    experiment.metrics_path.parent.mkdir(parents=True, exist_ok=True)

    if experiment.metrics_path.exists():
        logger.warning("Metrics path %s already exists and will be overwritten.", experiment.metrics_path)

    experiment.raw_scores_path = experiment.raw_scores_path or experiment.metrics_path.parent / "raw_scores.npz"
    experiment.raw_scores_path.parent.mkdir(parents=True, exist_ok=True)

    if experiment.raw_scores_path.exists():
        logger.warning("Raw scores path %s already exists and will be overwritten.", experiment.raw_scores_path)

    logger.info("Saving metrics to %s", experiment.metrics_path)
    assert experiment.metrics_path is not None and experiment.raw_scores_path is not None
    with open(experiment.metrics_path, 'w', encoding='utf-8') as f:
        json.dump({
            'objects': {
                'total': len(labels),
                'hallu': sum(labels),
                'non_hallu': len(labels) - sum(labels),
            },
            'labels': labels,
            'roc_auc': {k: round(v, 4) for k, v in roc_auc.items()},
        }, f, indent=2)

    logger.info("Saving raw scores to %s", experiment.raw_scores_path)
    with open(experiment.raw_scores_path, 'wb') as f:
        np.savez(f, **{k: np.array(v, dtype=np.float32) for k, v in scores.items()})

    logger.info("Updating and saving experiment configuration...")
    save_experiment(
        name=experiment.experiment_name,
        output_root=output_root_path,
        data=experiment,
        overwrite=True,
    )

def main():
    parser = argparse.ArgumentParser(description="Calculate hallucination scores from model outputs.")
    parser.add_argument("experiment_name", type=str, help="Name of the experiment to load.")
    parser.add_argument("--output_root", type=str, default="experiments", help="Root directory for experiment outputs.")
    parser.add_argument("--device", type=str, default=None, help="Device to use (e.g., 'cuda', 'mps'). Auto-detects if not set.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of workers for data loading.")
    args = parser.parse_args()

    # torch.cuda.memory.set_per_process_memory_fraction(0.096)

    # --- Environment and Device Setup ---
    load_dotenv(find_dotenv(".env"))
    env_values = os.environ
    device = args.device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info("Using device: %s", device)

    # --- Load Experiment, Model, and Evaluator ---
    logger.info("Loading experiment: %s", args.experiment_name)
    output_root_path = Path(args.output_root)
    experiment = load_experiment(args.experiment_name, output_root_path)

    logger.info("Loading model: %s", experiment.model_name)
    model, processor = load_model(
        experiment.model_name, load_model=True, device_map="auto",
        attn_implementation="eager",    # we need eager to access attention weights
    )

    chair_pkl_root = Path(env_values.get('CHAIR_PICKLE_ROOT', 'data'))
    evaluator = load_evaluator(experiment.dataset_name, chair_pkl_root)

    # --- Load and Parse Generation Data ---
    logger.info("Loading and parsing generation data...")
    assert experiment.generation_output_json is not None, "Experiment does not have generation_output_json defined."
    with open(experiment.generation_output_json, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    data = COCOOutputJSONAdapter.validate_python(raw_data)

    # --- CHAIR Evaluation ---
    logger.info("Running CHAIR evaluation to get object labels...")
    eval_dicts, chair_metrics = evaluate_chair_coco(
        evaluator,
        data=[{"image_id": item.input.image.image_id, "caption": item.caption} for item in data],
    )
    logger.info("CHAIR Metrics: %s", chair_metrics)

    logger.info("Adding CHAIR token-level labels...")
    add_chair_token_labels(
        eval_dicts,
        sequences=[processor.tokenizer.encode(item.caption, add_special_tokens=False) for item in data],
        processor=processor,
        evaluator=evaluator,
    )

    # --- Create object token map for NLL calculation (from original notebook) ---
    logger.info("Creating mapping of object names to token IDs...")
    universe_set = list(set(evaluator.inverse_synonym_dict.values()) - {''})
    object_first_token_indices = {
        obj : processor.tokenizer.encode(obj)[1] for obj in universe_set
    }
    logger.info("Found %d unique COCO objects.", len(universe_set)) # e.g. 80

    # --- Dataloader Setup ---
    logger.info("Creating dataloader...")

    samples = [
        COCOSample(
            image=sample.input.image,
            text=Text(prompt=sample.input.text.prompt + ' ' + sample.caption),
        ) for sample in data
    ]
    
    dataloader = create_dataloader(
        samples,
        root=get_dataset_root(experiment.dataset_name, env_values),
        dataset_name=experiment.dataset_name,
        processor=processor,
        batch_size=BATCH_SIZE,
        num_workers=args.num_workers,
    )

    # --- Score Calculation ---
    logger.info("Starting score calculation loop...")
    scores, labels = calculate_scores(
        dataloader, eval_dicts, model, processor, experiment, device,
        object_first_token_indices
    )

    logger.info("Number of evaluated objects: %d, hallu: %d, non-hallu: %d", len(labels), sum(labels), len(labels) - sum(labels))


    # --- AUROC Calculation ---
    logger.info("Calculating AUROC scores...")
    roc_auc = {}
    for k, values in tqdm(scores.items(), desc="Calculating AUROC"):
        valid_labels = [lbl for i, lbl in enumerate(labels) if values[i] is not None]
        valid_values = [val for val in values if val is not None]

        if valid_values and len(set(valid_labels)) >= 2:
            roc_auc[k] = roc_auc_score(valid_labels, valid_values)

    roc_auc = dict(sorted(roc_auc.items(), key=lambda item: item[1], reverse=True))

    if roc_auc:
        max_auroc, max_key = max((v, k) for k, v in roc_auc.items())
        logger.info("Best AUROC: %.4f from %s", max_auroc, max_key)
    else:
        logger.warning("Could not compute any AUROC scores.")

    # --- Saving Results ---
    save_results(experiment, output_root_path, scores, labels, roc_auc)
    logger.info("Script finished successfully.")


if __name__ == "__main__":
    main()


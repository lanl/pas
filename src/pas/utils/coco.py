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
"""Dataset loading, CHAIR evaluation helpers, and DataLoader construction.

Supports COCO Val2014 and Pascal VOC 2012 datasets. Provides dataset classes,
collate functions, CHAIR evaluation wrappers, and token-level hallucination
labeling utilities used by the PAS scoring pipeline.
"""

import pickle
import json
from pathlib import Path
import pprint
import logging
import random
from collections.abc import Sequence
from typing import Iterable, Optional, Any, Mapping
from abc import ABC, abstractmethod

from tqdm.auto import tqdm
from pycocotools.coco import COCO
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import decode_image
from torchvision.transforms import CenterCrop
from torchvision.datasets import VOCDetection

from pas.evaluate.chair import CHAIR, caption_to_words
from pas.utils.llm import find_word_position, find_all_word_positions
from pas.utils.schemas import COCOSample, COCOSampleAdapter
from pas.utils.args import SUPPORTED_DATASETS_LITERAL

logger = logging.getLogger(__name__)


class PromptedDataset(Dataset, ABC):
    """Abstract base dataset for (image, prompt) pairs."""

    def __init__(self, data: Sequence[COCOSample]):
        super().__init__()
        self.data = data

    def __len__(self):
        return len(self.data)

    @abstractmethod
    def __getimage__(self, idx: int):
        pass

    def __getitem__(self, idx: int):
        return (idx, self.__getimage__(idx), self.data[idx].text.prompt)


class VOCPromptedDataset(PromptedDataset):
    """Pascal VOC dataset that pairs VOC images with text prompts."""

    def __init__(self, root, data: Sequence[COCOSample], year="2012", image_set="val", **kwargs):
        super().__init__(data)
        self.voc = VOCDetection(
            root=root,
            year=year,
            image_set=image_set,
            **kwargs,
        )

    def __getimage__(self, idx: int):
        image_id = self.data[idx].image.image_id
        return self.voc[image_id][0]


class COCOPromptedDataset(PromptedDataset):
    """COCO Val2014 dataset that pairs COCO images with text prompts."""

    def __init__(self, coco, images_root: Path, data: Sequence[COCOSample], transform=None):
        super().__init__(data)
        self.coco = coco
        self.images_root = images_root
        self.transform = transform

    def __getimage__(self, idx: int):
        image_id = self.data[idx].image.image_id
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = self.images_root / image_info["file_name"]
        image = decode_image(image_path, mode="RGB")
        if self.transform:
            image = self.transform(image)
        return image


class ImageTextCollator:
    """
    A collate function class for a dataset of (image, text) pairs.
    Initializes with a processor.
    """
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        """
        Processes a batch of (index, image, text) tuples.
        This method is called by the DataLoader.
        """
        # Unzip the batch into separate lists
        indices, images, texts = zip(*batch)

        # Use the processor to handle both image preprocessing and text tokenization.
        # The processor needs lists, so we convert the tuples from zip to lists.
        processed_batch = self.processor(
            text=list(texts),
            images=list(images),
            return_tensors="pt",
            padding=True,
        )

        # Add the indices back to the batch as a tensor
        processed_batch['index'] = torch.tensor(indices, dtype=torch.long)

        return processed_batch


_coco_val_2014 = None

def load_coco_val2014(coco_path: Path) -> COCO:
    """Load the COCO Val2014 instances annotation (cached singleton)."""
    global _coco_val_2014
    if _coco_val_2014 is None:
        _coco_val_2014 = COCO(coco_path / "annotations" / "instances_val2014.json")
    return _coco_val_2014


def get_random_coco_ids(coco: COCO, k: int, filter_objects: Optional[Iterable[str]], seed: int) -> list[int]:
    """Randomly sample *k* COCO image IDs, optionally filtering by object categories."""
    image_ids = list(coco.getImgIds())

    if filter_objects:
        evaluator = pickle.load(open("data/chair_coco.pkl", 'rb'))
        filter_objects = set(filter_objects)

        # verify the objects
        catIds = set(coco.getCatIds(catNms=filter_objects))
        if len(catIds) != len(filter_objects):
            raise ValueError(f"Some objects {filter_objects} are not found in the COCO dataset categories.")

        filtered_image_ids = []
        for image_id in image_ids:
            objects = evaluator.imid_to_objects[image_id]
            # check if all catIds are in the objects
            if filter_objects.issubset(objects):
                filtered_image_ids.append(image_id)
        image_ids = filtered_image_ids

    if len(image_ids) < k:
        logger.warning(f"Requested {k} samples, but only {len(image_ids)} available. Sampling all available images instead.")
        k = -1

    if k == -1:
        return image_ids
    random.seed(seed)
    return random.choices(image_ids, k=k)


def load_samples_json(data_path: str | Path) -> list[COCOSample]:
    """Load and validate a list of :class:`COCOSample` from a JSON file."""
    with open(data_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    return COCOSampleAdapter.validate_python(json_data)


def get_dataset_root(dataset_name: SUPPORTED_DATASETS_LITERAL, env_values: Mapping[str, str]) -> Path:
    """Resolve the filesystem root for a dataset from environment variables."""
    return {
        'coco': Path(env_values["COCO_PATH"]),
        'voc': Path(env_values["VOC_PATH"]),
    }[dataset_name]


def create_dataloader(
    data: str | Path | Sequence[COCOSample],
    root: Path,
    dataset_name: SUPPORTED_DATASETS_LITERAL,
    processor,
    batch_size: int,
    num_workers: int,
    dataset_kwargs: Optional[dict[str, Any]] = None,
):
    """Creates a DataLoader for the COCO val2014 dataset."""
    if isinstance(data, (str, Path)):
        data = load_samples_json(data)
    
    if dataset_name == 'coco':
        coco = load_coco_val2014(root)

        dataset = COCOPromptedDataset(
            coco,
            images_root=root / "val2014",
            data=data,
            **(dataset_kwargs or {}),
        )
    elif dataset_name == 'voc':
        dataset = VOCPromptedDataset(
            root=root,
            data=data,
            year="2012",
            image_set="val",
            **(dataset_kwargs or {}),
        )
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=num_workers > 0,
        collate_fn=ImageTextCollator(processor),
    )
    return dataloader


def load_evaluator(dataset_name: SUPPORTED_DATASETS_LITERAL, chair_pkl_root: Path) -> CHAIR:
    """Loads the CHAIR evaluator for the specified dataset."""
    if dataset_name == 'coco':
        chair_pkl_path = chair_pkl_root / "chair_coco.pkl"
    elif dataset_name == 'voc':
        chair_pkl_path = chair_pkl_root / "chair_voc.pkl"
    else:
        raise ValueError("Unsupported dataset for CHAIR evaluator: %s. Only 'coco' and 'voc' are supported." % dataset_name)

    logger.info("Loading CHAIR evaluator from %s...", chair_pkl_path)
    with open(chair_pkl_path, 'rb') as f:
        evaluator = pickle.load(f)
    return evaluator


def evaluate_chair_coco(
    evaluator: CHAIR,
    data: Optional[Iterable[dict[str, int | str]]]=None,
    image_ids: Optional[Iterable[int]]=None,
    captions: Optional[Iterable[str]]=None,
    json_path="/tmp/llava_chair.json"
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Evaluate COCO captions using CHAIR. Either `data` or both `image_ids` and `captions` must be provided."""

    if data is None and (image_ids is None or captions is None):
        raise ValueError("Either `data` or both `image_ids` and `captions` must be provided.")

    if data is None:
        assert image_ids is not None and captions is not None
        data = [{
            "image_id": image_id,
            "caption": caption,
        } for image_id, caption in zip(image_ids, captions, strict=True)]

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    chair_dicts = evaluator.compute_chair(json_path, "image_id", "caption")
    return chair_dicts['sentences'], chair_dicts['overall_metrics']


def add_chair_token_labels(eval_dict: list[dict[str, Any]], sequences: Sequence[Sequence[int]], processor, evaluator: CHAIR):
    """Annotate each eval dict with per-object token positions and hallucination labels.

    Modifies *eval_dict* in place, adding an ``object_mentions`` key to each entry
    that records the token index, word, and hallucination status of each detected object.
    """
    for eval_info, sequence in zip(tqdm(eval_dict), sequences):
        output_tokens = processor.tokenizer.convert_ids_to_tokens(sequence)
        
        SPECIAL_SPACE_CHAR = processor.tokenizer.tokenize("Please")[0][0]

        non_hallu_words = set(eval_info['mscoco_gt_words'])

        _, _, _, double_words, original_words = caption_to_words(evaluator, eval_info['caption'])

        assert len(original_words) == len(eval_info['words']), f"{len(original_words)=}, {len(eval_info['words'])=}"

        words_to_find, labels = [], []
        word_index = 0
        for word in eval_info['mscoco_generated_words']:
            while word_index < len(double_words) and evaluator.inverse_synonym_dict.get(double_words[word_index], None) != word:
                word_index += 1
            if word_index < len(double_words):
                org_word = original_words[word_index].replace(" ", SPECIAL_SPACE_CHAR)
                words_to_find.append(org_word)
                labels.append(False if word in non_hallu_words else True)
                word_index += 1
            else:
                raise ValueError(f"Word '{word}' not found in {double_words}")

        word_token_idxs = find_all_word_positions(output_tokens, words_to_find)
        object_mentions = [
            {
                "word": word,
                "hallucinated": label,
                "token_idx": token_idx - 1,  # we want the token before the word starts
            }
            for word, label, token_idx in zip(eval_info['mscoco_generated_words'], labels, word_token_idxs)
        ]

        eval_info['object_mentions'] = object_mentions
    return eval_dict


def find_first_mentions_and_prev(eval_dict: dict[str, Any]):
    """Find the first mention of each object and the object before it.

    Args:
        eval_dict (dict): The evaluation dictionary containing object mentions and token IDs.

    Returns:
        list[dict[str, Any]]: A list of dictionaries with information about each hallucinated object mention and the previous object.
    """
    object_mentions = eval_dict['object_mentions']
    mentioned_words = set()
    
    results: list[dict[str, Any]] = []
    prev_word, prev_pos = None, None
    for mention in object_mentions:
        if mention['word'] not in mentioned_words:
            mentioned_words.add(mention['word'])
            results.append({
                'word': mention['word'],
                'pos': mention['token_idx'],
                'hallucinated': mention['hallucinated'],
                'prev_word': prev_word,
                'prev_pos': prev_pos,
            })
        prev_word, prev_pos = mention['word'], mention['token_idx']

    assert len(set(eval_dict['mscoco_generated_words'])) == len(results), f"Expected {len(set(eval_dict['mscoco_generated_words']))} unique words, but found {len(results)} in results."

    return results

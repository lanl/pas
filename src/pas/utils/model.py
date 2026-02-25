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
"""Model loading, prompt construction, and token utilities for supported VLMs.

Provides a unified ``load_model`` interface for LLaVA, InstructBLIP, MiniGPT-4,
Shikra, and Cambrian, along with helpers for building model-specific prompts,
finding prompt boundaries in token sequences, and extracting captions.
"""

import os
import logging
from typing import Sequence, Optional
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import LlavaProcessor, LlavaForConditionalGeneration
from torchvision.transforms.functional import to_pil_image

from pas import constants
from pas.constants import MINIGPT4_IMAGE_TOKEN_LENGTH
from pas.utils.misc import window

logger = logging.getLogger(__name__)


def map_model_name_to_handle(model_name: str) -> str:
    """Map a short model name (e.g. ``llava-1.5-7b``) to its HuggingFace model ID."""
    is_offline_mode = bool(os.getenv("HF_HUB_OFFLINE"))

    if is_offline_mode:
        logger.info("Loading model in offline mode, using cache at %s", os.environ["HF_HUB_CACHE"])

    if model_name.startswith("llava-"):
        # note the -hf suffix
        if is_offline_mode:
            handle = os.environ["HF_HUB_CACHE"] + f"/{model_name}-hf"
        else:
            handle = f"llava-hf/{model_name}-hf"
    elif model_name.startswith("instructblip"):
        if is_offline_mode:
            handle = os.environ["HF_HUB_CACHE"] + f"/{model_name}"
        else:
            handle = f"Salesforce/{model_name}"
    else:
        handle = model_name

    return handle


def load_model(model_name: str, load_model=True, device_map='auto', **kwargs):
    """Load a VLM and its processor by name.

    Args:
        model_name: Short name (e.g. ``llava-1.5-7b``, ``instructblip-vicuna-13b``).
        load_model: If ``True``, instantiate model weights; otherwise return ``None``.
        device_map: Device placement strategy (passed to ``from_pretrained``).
        **kwargs: Additional keyword arguments forwarded to the model constructor.

    Returns:
        Tuple of ``(model, processor)``.
    """
    is_offline_mode = bool(os.getenv("HF_HUB_OFFLINE"))
    handle = map_model_name_to_handle(model_name)

    model = None
    model_class = None

    if model_name.startswith("llava-1.5"):
        processor = LlavaProcessor.from_pretrained(handle)
        model_class = LlavaForConditionalGeneration

    elif model_name.startswith("instructblip"):
        from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration as model_class
        processor = InstructBlipProcessor.from_pretrained(handle)

        # manually set the image token id
        processor.image_token_id = 32001

    elif model_name.startswith("minigpt4"):
        add_extended_models()
        from transformers import CLIPImageProcessor
        from spin.model_loader import ModelLoader

        minigpt4_image_processor = CLIPImageProcessor(
            size={'width': 224, 'height': 224},
            do_center_crop=False,
        )
        minigpt4 = ModelLoader('minigpt4', llava_size=None)
        minigpt4.tokenizer.add_special_tokens({'additional_special_tokens': ['<ImageHere>']}, replace_additional_special_tokens=False)
        processor = LlavaProcessor(minigpt4_image_processor, minigpt4.tokenizer)
        processor.image_token_id = 32000  # the token added above
        model = Minigpt4Wrapped(minigpt4)

    elif model_name.startswith("shikra"):
        add_extended_models()
        from spin.model_loader import ModelLoader

        shikra = ModelLoader('shikra', llava_size=None)
        processor = LlavaProcessor(shikra.image_processor, shikra.tokenizer)
        processor.image_token_id = 32000  # from pretrained shikra tokenizer
        model = ShikraWrapped(shikra)

    elif model_name.startswith("cambrian"):
        from cambrian.model.builder import load_pretrained_model

        tokenizer, cambrian, image_processor, context_len = load_pretrained_model(
            model_path=os.path.expanduser(f"nyu-visionx/{model_name}"),
            model_base=None,
            model_name=model_name,
            torch_dtype=kwargs.get("torch_dtype", torch.float16),
        )

        # see https://github.com/cambrian-mllm/cambrian/issues/20
        cambrian.get_model().get_vision_tower_aux_list()[-1].eval()

        model = cambrian
        processor = CambrianProcessor(tokenizer, image_processor)

    else:
        raise ValueError(f"Model {model_name} is not supported.")

    if load_model:
        if model is None:
            assert model_class is not None, "model is not loaded yet, and model_class is not set"
            model = model_class.from_pretrained(
                handle,
                dtype=torch.float16,
                device_map=device_map,
                low_cpu_mem_usage=True,
                local_files_only=is_offline_mode,
                **kwargs
            )

        try:
            logger.info("LM architecture is %s", model.config.text_config.architectures)
            logger.info("Name/path is %s", model.config.text_config._name_or_path)
        except AttributeError:
            logger.info("Cannot log LM architecture and name/path")
    else:
        model = None

    return model, processor


def build_prompt(query: str, model_name: str) -> str:
    """Wrap a user query in the model-specific prompt template.

    Args:
        query: The user's question or instruction.
        model_name: Short model name used to select the correct template.

    Returns:
        Fully formatted prompt string ready for tokenization.
    """
    if model_name.startswith("llava-1.5") or (model_name.startswith("llava") and "vicuna" in model_name):
        system_message = constants.SYSTEM_PROMPTS['llava_base']

        conversation = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": system_message}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": query}
                ]
            }
        ]

        # load the processor
        _, processor = load_model(model_name, load_model=False)

        # Apply the chat template
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        return prompt

    elif model_name.startswith("instructblip"):
        # instructblip does not have a system prompt
        return query

    elif model_name.startswith("minigpt4"):
        template = constants.TEMPLATES["minigpt4"]
        prompt = template.replace("<question>", query)
        return prompt
    
    elif model_name.startswith("shikra"):
        # following https://github.com/YUECHE77/SPIN/blob/34c0565c9bda5ee46a39c9be90e584605e22c72c/chair_eval.py#L106
        system_message = constants.SYSTEM_PROMPTS['shikra_base']
        template = constants.TEMPLATES["shikra"]
        prompt = template.replace("<question>", query)
        prompt = prompt.replace("<ImageHere>", constants.SHIKRA_IMAGE_PATCH_TOKEN * constants.SHIKRA_IMAGE_TOKEN_LENGTH)
        return system_message + prompt

    elif model_name.startswith("cambrian"):
        from cambrian.constants import DEFAULT_IMAGE_TOKEN
        from cambrian.conversation import conv_templates

        conv_mode = "vicuna_v1"

        qs = DEFAULT_IMAGE_TOKEN + '\n' + query
        conv = conv_templates[conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    raise ValueError(f"Model {model_name} is not supported for building prompt.")


def add_extended_models():
    """Add SPIN repository paths to ``sys.path`` for MiniGPT-4 / Shikra support."""
    import sys
    import os

    paths_to_add = [
        SPIN/REPO/ROOT/,
        SPIN/REPO/ROOT/PATH_HERE,
    ]

    # Ensure the path is absolute and normalized for cross-platform compatibility
    sys.path.extend(map(os.path.abspath, paths_to_add))


def find_prompt_end_idx(model_name: str, output_ids: Sequence[int]) -> int:
    """Return the index of the first generated (non-prompt) token.

    Dispatches to model-specific helpers that locate the assistant response
    boundary by matching known token-ID patterns.
    """
    if model_name.startswith("llava") or model_name.startswith("shikra") or model_name.startswith("cambrian"):
        return find_llava_prompt_end_idx(output_ids)
    elif model_name.startswith("instructblip"):
        return find_instructblip_prompt_end_idx(output_ids)
    elif model_name.startswith("minigpt4"):
        return find_minigpt4_prompt_end_idx(output_ids)
    else:
        raise ValueError(f"Model {model_name} is not supported for finding prompt end idx.")


def find_llava_prompt_end_idx(output_ids: Sequence[int]):
    """Returns the index of the first token that is not the prompt."""
    for j, seq in enumerate(window(output_ids, 5)):
        if seq == (319, 1799, 9047, 13566, 29901):  # _A SS IST ANT :
            return j + 5
    assert False, "Cannot find prompt end"


def find_instructblip_prompt_end_idx(output_ids: Sequence[int]):
    """Returns the index of the first token that is not the prompt."""
    sequence_to_find = (3529, 1371, 592, 8453, 278, 1967, 297, 9493, 29889)
    for j, seq in enumerate(window(output_ids, len(sequence_to_find))):
        if seq == sequence_to_find:
            return j + len(sequence_to_find)
    assert False, "Cannot find prompt end"


def find_minigpt4_prompt_end_idx(output_ids):
    seq_to_find = (835, 7900, 22137, 29901) # _### Ass istant :
    for j, seq in enumerate(window(output_ids, len(seq_to_find))):
        if seq == seq_to_find:
            return j + len(seq_to_find)
    assert False, "Cannot find prompt end"


def find_minigpt4_prompt_start_idx(output_ids: Sequence[int]):
    seq_to_find = (29950, 7889, 29901, 529, 25518, 29958)
    for j, seq in enumerate(window(output_ids, len(seq_to_find))):
        if seq == seq_to_find:
            return j - 2
    raise ValueError("Cannot find minigpt4 prompt start idx.")


def partition_tokens(output_ids: torch.Tensor, processor, prompt_end_idx: int, trunc_last=True):
    """Partition the output tokens to sys prompt, instruction, image, and output tokens."""
    if trunc_last:
        output_ids = output_ids[:-1]  # remove the last token since it does not have attention

    # image tokens
    image_token_mask = (output_ids == processor.image_token_id).cpu()

    # bos token
    bos_mask = (output_ids == processor.tokenizer.bos_token_id).cpu()
    assert bos_mask.sum() == 1, "There should be exactly one BOS token"

    # output tokens
    output_token_mask = torch.zeros_like(output_ids, dtype=torch.bool, device='cpu')
    output_token_mask[prompt_end_idx:] = True

    # prompt tokens are the remaining tokens
    prompt_token_mask = torch.ones_like(output_ids, dtype=torch.bool, device='cpu')
    prompt_token_mask[image_token_mask | output_token_mask | bos_mask] = False

    return bos_mask, image_token_mask, prompt_token_mask, output_token_mask


cnt_extract_errors = 0

def extract_caption_from_generation(model_name: str, output_ids: Sequence[int], processor) -> str:
    """Extract the caption from the generated output IDs based on the model type."""
    
    if model_name.startswith("minigpt4"):
        try:
            prompt_start_idx = find_minigpt4_prompt_start_idx(output_ids)
            return processor.decode(
                output_ids[:prompt_start_idx],
                skip_special_tokens=True,
            )
        except ValueError:
            global cnt_extract_errors
            cnt_extract_errors += 1
            return processor.decode(
                output_ids,
                skip_special_tokens=True,
            )
    elif model_name.startswith("cambrian"):
        return processor.tokenizer.decode(
            output_ids,
            skip_special_tokens=True,
        )
    else:
        prompt_end_idx = find_prompt_end_idx(model_name, output_ids)
        return processor.decode(
            output_ids[prompt_end_idx:],
            skip_special_tokens=True,
        )


class Minigpt4Wrapped(torch.nn.Module):
    """Wrapper around the MiniGPT-4 model to handle image token expansion.

    MiniGPT-4 uses a single ``<ImageHere>`` placeholder that must be expanded
    into 32 image embedding tokens before being passed to the LLM backbone.
    """

    def __init__(self, minigpt4_model, image_token_id=32000):
        super().__init__()
        self.minigpt4_model = minigpt4_model
        self.image_token_id = image_token_id
        self.config = SimpleNamespace(text_config=minigpt4_model.llm_model.config)

    def expand_image_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor):
        # first token of input_ids must be BOS
        # it is the processor's responsibility to ensure this
        
        # image_embeds has shape (batch_size, num_image_tokens, embed_dim)
        # attention_mask_image has shape (batch_size, num_image_tokens)
        image_embeds, attention_mask_image = self.minigpt4_model.vlm_model.encode_img(pixel_values)

        assert image_embeds.shape[-2] == MINIGPT4_IMAGE_TOKEN_LENGTH, \
            f"Expected image_embeds to have {MINIGPT4_IMAGE_TOKEN_LENGTH} tokens, but got {image_embeds.shape[-2]}"
        assert attention_mask_image.shape[-1] == MINIGPT4_IMAGE_TOKEN_LENGTH, \
            f"Expected attention_mask_image to have {MINIGPT4_IMAGE_TOKEN_LENGTH} tokens, but got {attention_mask_image.shape[-1]}"

        batch_size = input_ids.shape[0]
        
        # expand the image token in input_ids
        # also embed the expanded input_ids
        expanded_input_ids, expanded_attention_masks = [], []
        input_embeds = []

        for input_id, mask, image_embed in zip(input_ids, attention_mask, image_embeds, strict=True):
            image_token_mask = (input_id == self.image_token_id)
            assert image_token_mask.sum() == 1, "Each input must contain exactly one image token"
            image_token_index = image_token_mask.nonzero().item()

            expanded_ids = torch.cat([
                input_id[:image_token_index],
                torch.full((MINIGPT4_IMAGE_TOKEN_LENGTH,), self.image_token_id, dtype=input_id.dtype, device=input_id.device),
                input_id[image_token_index + 1:]
            ], dim=0)
            expanded_input_ids.append(expanded_ids)

            expanded_mask = torch.cat([
                mask[:image_token_index],
                torch.ones((MINIGPT4_IMAGE_TOKEN_LENGTH,), dtype=mask.dtype, device=mask.device),
                mask[image_token_index + 1:]
            ], dim=0)
            expanded_attention_masks.append(expanded_mask)

            embedded_input = torch.cat([
                self.minigpt4_model.vlm_model.embed_tokens(input_id[:image_token_index]),
                image_embed,
                self.minigpt4_model.vlm_model.embed_tokens(input_id[image_token_index + 1:])
            ], dim=0)
            input_embeds.append(embedded_input)

        expanded_input_ids = torch.stack(expanded_input_ids, dim=0)
        expanded_attention_masks = torch.stack(expanded_attention_masks, dim=0)
        inputs_embeds = torch.stack(input_embeds, dim=0)

        return inputs_embeds, expanded_input_ids, expanded_attention_masks

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor, **kwargs):
        inputs_embeds, expanded_input_ids, expanded_attention_masks = self.expand_image_tokens(
            input_ids, attention_mask, pixel_values
        )
        return self.minigpt4_model.llm_model(
            inputs_embeds=inputs_embeds,
            attention_mask=expanded_attention_masks,
            **kwargs
        )
    
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor, **generate_kwargs):
        inputs_embeds, expanded_input_ids, expanded_attention_masks = self.expand_image_tokens(
            input_ids, attention_mask, pixel_values
        )
        return self.minigpt4_model.llm_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=expanded_attention_masks,
            **generate_kwargs
        )

    def get_output_embeddings(self):
        return self.minigpt4_model.llm_model.get_output_embeddings()
    

class ShikraWrapped(torch.nn.Module):
    """Wrapper around the Shikra model to route image tensors correctly."""

    def __init__(self, shikra):
        super().__init__()
        self.shikra = shikra
        self.config = SimpleNamespace(text_config=shikra.llm_model.config)

    def forward(self, input_ids: torch.Tensor, pixel_values: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        return self.shikra.llm_model(
            input_ids=input_ids,
            images=pixel_values,
            **kwargs
        )

    def generate(self, input_ids: torch.Tensor, pixel_values: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        return self.shikra.llm_model.generate(
            input_ids=input_ids,
            images=pixel_values,
            **kwargs
        )
    
    def get_output_embeddings(self):
        return self.shikra.llm_model.get_output_embeddings()


class CambrianProcessor:
    """Custom processor for the Cambrian model that handles image token expansion."""

    def __init__(self, tokenizer, image_processor):
        from cambrian.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN

        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.image_token = DEFAULT_IMAGE_TOKEN
        self.image_token_id = IMAGE_TOKEN_INDEX

    def expand_image_tokens(self, inputs, final_size: int):
        result = []
        for input_ids in inputs:
            image_token_mask = (input_ids == self.image_token_id)
            assert image_token_mask.sum() == 1, "Each input must contain exactly one image token"

            image_token_pos = image_token_mask.nonzero().item()
            num_image_tokens = final_size - len(input_ids) + 1

            expanded_ids = torch.cat([
                input_ids[:image_token_pos],
                torch.full((num_image_tokens,), self.image_token_id, dtype=input_ids.dtype, device=input_ids.device),
                input_ids[image_token_pos + 1:]
            ])
            result.append(expanded_ids)

        return torch.stack(result, dim=0)


    def __call__(self, text: Sequence[str], images: Sequence[torch.Tensor | Image.Image], padding: bool = True, return_tensors: Optional[str] = None):
        from cambrian.mm_utils import tokenizer_image_token, process_images
        
        assert len(text) == len(images), "The number of texts must be equal to the number of images."
        assert len(text) == 1, "Only batch size of 1 is supported for Cambrian."
    
        if isinstance(images[0], torch.Tensor):
            images = [to_pil_image(img) for img in images]

        image_size = [image.size for image in images]
        image_tensor = process_images(images, self.image_processor, None)

        input_ids = torch.stack([
            tokenizer_image_token(
                t, 
                self.tokenizer, self.image_token_id, return_tensors=return_tensors
            ) for t in text
        ])

        return {
            "inputs": input_ids,
            "images": image_tensor,
            "image_sizes": image_size,
        }
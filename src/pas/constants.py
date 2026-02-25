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
"""Shared prompt templates and token constants for supported models."""

SYSTEM_PROMPTS = {
    # see https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/conversation.py#L242
    "llava_base": (
        "A chat between a curious human and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the human's questions."
    ),
    "shikra_base": (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions."
    ),
}

USER_PROMPTS = {
    # follows PAI and SPIN
    "base": "Please help me describe the image in detail.",
    # OPERA actually uses "Please describe this image in detail."
    # It seems exact wording does not matter much.
}

# see https://github.com/YUECHE77/SPIN/blob/main/constants.py
TEMPLATES = {
    "minigpt4": "###Human: <Img><ImageHere></Img> <question> ###Assistant:",
    "shikra": "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:",
}

MINIGPT4_IMAGE_TOKEN_LENGTH = 32
SHIKRA_IMAGE_TOKEN_LENGTH = 256
SHIKRA_IMAGE_PATCH_TOKEN = "<im_patch>"

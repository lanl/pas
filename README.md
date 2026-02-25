# PAS: Prelim Attention Score for Detecting Object Hallucinations in Large Vision-Language Models

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3-green" alt="License"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/CVPR-2026-red" alt="CVPR 2026"></a>
  <a href="https://arxiv.org/abs/2511.11502"><img src="https://img.shields.io/badge/arXiv-2511.11502-b31b1b" alt="arXiv"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &bull;
  <a href="#installation">Installation</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#supported-models">Supported Models</a> &bull;
  <a href="#results">Results</a> &bull;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/method_overview.png" width="85%" alt="PAS Method Overview">
</p>

## Overview

Large Vision-Language Models (LVLMs) often hallucinate objects by effectively ignoring the image and instead relying on previously generated output (prelim) tokens. We quantify this phenomenon using mutual information analysis and propose **PAS (Prelim Attention Score)** — a lightweight, training-free signal computed from attention weights over prelim tokens. PAS requires no extra computational passes and operates during inference, achieving state-of-the-art object-hallucination detection across multiple models and datasets, enabling real-time filtering and intervention.

[[Paper]](https://arxiv.org/abs/2511.11502)

## Installation

### Requirements

- Python 3.10 – 3.12
- CUDA-compatible GPU (recommended)
- [Poetry](https://python-poetry.org/) package manager

### Setup

```bash
git clone https://github.com/lanl/PAS.git
cd PAS
poetry install
```

Copy the environment template and fill in your dataset paths:

```bash
cp .env.example .env
# Edit .env with your COCO and Pascal VOC dataset paths
```

### Model-Specific Setup

| Model | Setup |
|---|---|
| **LLaVA-1.5** (7B / 13B) | No additional setup — loaded directly from HuggingFace. |
| **InstructBLIP** (7B / 13B) | No additional setup — loaded directly from HuggingFace. |
| **MiniGPT-4** / **Shikra** | Requires [SPIN](https://github.com/YUECHE77/SPIN) repository. See below. |
| **Cambrian-13B** | Requires separate model weights. See [Cambrian repo](https://github.com/cambrian-mllm/cambrian). |

<details>
<summary><strong>MiniGPT-4 / Shikra setup</strong></summary>

1. Clone the [SPIN](https://github.com/YUECHE77/SPIN) repository and download model weights per their instructions.
2. Set `SPIN_REPO_PATH` in your `.env` file to point to the SPIN repo root.
3. Install this repository with Poetry inside the SPIN environment.

</details>

## Quickstart

PAS evaluation follows a **three-stage pipeline**:

### 1. Sample Images

Randomly sample images and generate model-specific prompts:

```bash
python scripts/gen_samples_random.py \
  --dataset coco \
  --exp_name coco_llava_7b \
  --model llava-1.5-7b \
  --num_samples 5000 \
  --output_root experiments/
```

### 2. Generate Captions

Run the target VLM to produce captions (greedy decoding):

```bash
python scripts/captioning.py \
  --exp_name coco_llava_7b \
  --batch_size 16 \
  --device cuda \
  --num_workers 1 \
  --output_root experiments/
```

For alternative decoding strategies (beam search, top-k, top-p):

```bash
python scripts/captioning_decode.py \
  --exp_name coco_llava_7b \
  --do_sample --top_p 0.9 \
  --batch_size 16 --device cuda \
  --output_root experiments/
```

### 3. Compute Hallucination Scores

Evaluate CHAIR metrics and compute AUROC for PAS and baselines:

```bash
python scripts/compute_scores.py coco_llava_7b \
  --device cuda \
  --output_root experiments/
```

### Standalone CHAIR Evaluation

If you already have captions as JSON, you can run CHAIR directly:

```bash
python scripts/chair.py \
  --cap_file /path/to/captions.json \
  --save_path ./results/chair_output.json
```

The CHAIR evaluator is cached in `data/` for faster re-runs. If the cache is missing, it will be rebuilt automatically using `COCO_PATH/annotations` from your `.env`.

## Supported Models

| Model | HuggingFace ID | Additional Setup |
|---|---|---|
| LLaVA-1.5-7B | `llava-hf/llava-1.5-7b-hf` | None |
| LLaVA-1.5-13B | `llava-hf/llava-1.5-13b-hf` | None |
| InstructBLIP-Vicuna-7B | `Salesforce/instructblip-vicuna-7b` | None |
| InstructBLIP-Vicuna-13B | `Salesforce/instructblip-vicuna-13b` | None |
| MiniGPT-4 | Via SPIN | [SPIN repo](https://github.com/YUECHE77/SPIN) required |
| Shikra | Via SPIN | [SPIN repo](https://github.com/YUECHE77/SPIN) required |
| Cambrian-13B | `nyu-visionx/cambrian-13b` | [Cambrian repo](https://github.com/cambrian-mllm/cambrian) required |

## Results

### Hallucination Detection (AUROC %)

Comparison of PAS against baseline hallucination detection methods across three VLMs and two datasets:

| Method | LLaVA-1.5-7B (COCO) | LLaVA-1.5-7B (VOC) | MiniGPT-4 (COCO) | MiniGPT-4 (VOC) | Shikra (COCO) | Shikra (VOC) | Avg. |
|---|---|---|---|---|---|---|---|
| NLL | 56.5 | 64.0 | 62.1 | 73.0 | 54.3 | 63.1 | 62.2 |
| Entropy | 71.7 | 64.3 | 69.8 | 62.9 | 71.4 | 64.4 | 67.4 |
| IC | 75.1 | 64.6 | 76.4 | 67.7 | 76.0 | 71.3 | 71.9 |
| GLSim | 64.1 | 69.4 | 63.6 | 62.0 | 67.8 | 66.6 | 65.6 |
| SVAR | 81.5 | 82.9 | 88.0 | 84.5 | 71.9 | 72.9 | 80.3 |
| **PAS (Ours)** | **84.2** | **85.1** | **85.6** | **85.4** | **84.5** | **85.3** | **85.0** |

### Robustness Across Decoding Strategies (LLaVA-1.5-7B, COCO, AUROC %)

| Method | Greedy | Beam Search | Top-k | Nucleus |
|---|---|---|---|---|
| NLL | 56.5 | 55.7 | 58.3 | 59.9 |
| Entropy | 71.6 | 71.9 | 74.0 | 75.3 |
| IC | 75.1 | 73.0 | 76.7 | 77.9 |
| GLSim | 64.1 | 65.8 | 65.5 | 65.4 |
| SVAR | 81.5 | 81.3 | 79.9 | 80.4 |
| **PAS (Ours)** | **84.2** | **84.0** | **83.5** | **84.0** |

> Please refer to our [paper](https://arxiv.org/abs/2511.11502) for full results including ablation studies and additional models.

## Repository Structure

```
PAS/
├── scripts/              # CLI entry points for the 3-stage pipeline
│   ├── gen_samples_random.py    # Stage 1: sample images
│   ├── captioning.py            # Stage 2: generate captions (greedy)
│   ├── captioning_decode.py     # Stage 2: generate captions (configurable decoding)
│   ├── compute_scores.py        # Stage 3: compute CHAIR + PAS scores
│   ├── chair.py                 # Standalone CHAIR evaluation
│   └── prelim_induce_logits.py  # Experimental logit-based scoring
├── src/pas/              # Core library
│   ├── constants.py             # Prompt templates and token constants
│   ├── experiments.py           # Experiment data management
│   ├── evaluate/                # CHAIR evaluator
│   └── utils/                   # Model loading, data processing, attention analysis
├── data/                 # Cached CHAIR evaluator pickles (auto-generated)
├── assets/               # Figures and diagrams
├── .env.example          # Environment configuration template
├── pyproject.toml        # Project dependencies (Poetry)
└── LICENSE               # BSD-3 License
```

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@inproceedings{hoangxuan2026pas,
  title     = {PAS: Prelim Attention Score for Detecting Object Hallucinations in Large Vision-Language Models},
  author    = {Hoang-Xuan, Nhat and Vu, Minh and Thai, My T. and Bhattarai, Manish},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Acknowledgements

<!-- TODO: Add acknowledgements for funding, compute resources, and related works -->

We thank the authors of [SPIN](https://github.com/YUECHE77/SPIN), [LLaVA](https://github.com/haotian-liu/LLaVA), and [Cambrian](https://github.com/cambrian-mllm/cambrian) for making their code publicly available.

## License

This project is open-source under the BSD-3 License. See [LICENSE](LICENSE) for details.

**LANL Open Source Release**: O5069 — *PAS: Prelim Attention Score for Detecting Object Hallucinations in Large Vision-Language Models*

© 2026. Triad National Security, LLC. All rights reserved.

# LLM Engineering Lab

A personal practice lab for avoiding cAtAsTrOpHiC FoRgEtTiNg! of all my ML education over the years, and learning new methods too: language-model training, post-training, inference, and evaluation through small, hands-on exercises in Python and PyTorch.

This repository is a work in progress. The initial scaffold includes exercise specifications, TODO implementations, acceptance tests, and notebooks. Results are published only after experiments have actually been run.

## Exercises — recommended learning order

Follow the rows from top to bottom. Exercise IDs are stable; MoE (11) is intentionally placed immediately after the decoder-only transformer (03).

| Exercise ID | Exercise | Status |
|---|---|---|
| 01 | [Neural-network training loop](01_training_loop/README.md) · [Notebook](01_training_loop/neural_network_training_loop.ipynb) | Completed in Colab |
| 02 | [Multi-head attention](02_multi_head_attention/README.md) | Not started |
| 03 | [Small decoder-only transformer](03_transformer/README.md) | Not started |
| 11 | [Mixture-of-Experts (MoE) from scratch](11_moe/README.md) | Not started |
| 04 | [Autoregressive decoding](04_autoregressive_decoding/README.md) | Not started |
| 05 | [LoRA from scratch](05_lora/README.md) | Not started |
| 06 | [Simplified GRPO objective](06_grpo/README.md) | Not started |
| 07 | [Verifiable RL environment and rewards](07_rl_environment/README.md) | Not started |
| 08 | [Distributed training](08_distributed_training/README.md) | Not started |
| 09 | [Batched inference and performance](09_inference_engine/README.md) | Not started |
| 10 | [Model evaluation and error analysis](10_evaluation/README.md) | Not started |

[Exercise 09](09_inference_engine/README.md) includes a follow-on [serving benchmark](09_inference_engine/benchmarks/README.md) for vLLM and SGLang.

## Setup

Python 3.11+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

Use CPU for correctness tests. For GPU exercises, install the PyTorch build suited to your hardware. Each folder includes a notebook that can be uploaded into Google Colab.

## Completion workflow

1. Solve the exercise in a blank notebook or the starter module.
2. Pass the acceptance tests. Initial TODO tests are intentionally strict expected failures; remove their marker when implemented.
3. Add edge cases and compare with a reference implementation where applicable.
4. Publish actual measurements, hardware, seeds, configuration, and limitations.
5. Explain the algorithm and trade-offs without relying on a coding assistant.

No restricted datasets, employer code, credentials, or checkpoints belong in this repository.

# 05 — LoRA from scratch

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/05_lora/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Return nn.Module wrapping a frozen nn.Linear with trainable low-rank factors. Define the update as (alpha/rank) B A, initializing one factor to zero. Preserve base bias and shape.

## Experiment / extensions
Compare full fine-tuning vs LoRA trainable parameter count and evaluation loss. Verify gradients only flow to adapters.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 05_lora/test_lora.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `lora.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

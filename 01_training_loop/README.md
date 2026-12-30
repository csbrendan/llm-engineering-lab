# 01 — Neural-network training loop

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/01_training_loop/neural_network_training_loop.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Return the example-weighted mean training loss as a float. Implement training mode, forward pass, loss, backpropagation, optimizer update and zeroing gradients. Add a validation loop using eval mode and no_grad.

## Experiment / extensions
Train a tiny classifier on synthetic separable data; record loss, accuracy and reproducible seed. Explain gradient accumulation and handling incomplete batches.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 01_training_loop/test_training.py -q
```

Use `neural_network_training_loop.ipynb` for a standalone Colab coding session. Copy your completed implementation into `training.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

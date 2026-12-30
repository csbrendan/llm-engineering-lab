# 01 — Neural-network training loop

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/01_training_loop/neural_network_training_loop.ipynb)

**Status: completed in Colab.** The [notebook](neural_network_training_loop.ipynb) includes the training loop, a passing acceptance check, and a held-out validation run.

## Exercise
Return the example-weighted mean training loss as a float. Implement training mode, forward pass, loss, backpropagation, optimizer update and zeroing gradients. Add a validation loop using eval mode and no_grad.

## Experiment / extensions
Train a tiny classifier on synthetic separable data; record loss, accuracy and reproducible seed. Explain gradient accumulation and handling incomplete batches.

## Definition of done
- [x] Implement the training loop in the notebook.
- [x] Pass the notebook acceptance check.
- [ ] Port the implementation to `training.py` and enable the local pytest acceptance check.
- [ ] Add an edge-case or numerical correctness test.
- [x] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
Use the Colab badge above and run all cells to reproduce the acceptance check and validation experiment. The local module is still a starter. After porting the implementation, run `python -m pytest 01_training_loop/test_training.py -q` from the repository root.

## Results
The saved CPU Colab run trained a linear classifier for five epochs with SGD, a learning rate of 0.2, a batch size of 16, and random seed 42. It used 192 synthetic examples for training and 65 for validation. The target is whether the first of two input features is positive.

| Checkpoint | Training loss | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| Before training | — | 0.934 | 41.5% |
| After epoch 5 | 0.213 | 0.198 | 100.0% |

The loss is the example-weighted mean cross-entropy. The validation run includes a final batch of one example, and the notebook checks that held-out loss decreases. The result measures this small synthetic task.

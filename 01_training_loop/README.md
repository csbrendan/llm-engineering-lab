# 01 — Neural-network training loop

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/01_training_loop/neural_network_training_loop.ipynb)

**Status: completed in Colab.** The [notebook](neural_network_training_loop.ipynb) includes the training loop, a passing acceptance check, and a held-out validation run.

## Advanced exercise: custom MLP

**Status: starter.** [Advanced training-loop notebook](advanced_training_loop.ipynb) — define the hidden/output layers, ReLU, dropout and forward pass; then run the provided training and validation checks in one code cell.

[![Open advanced exercise in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/01_training_loop/advanced_training_loop.ipynb)

## Exercise
Return the example-weighted mean training loss as a float. Implement training mode, forward pass, loss, backpropagation, optimizer update and zeroing gradients. Add a validation loop using eval mode and no_grad.

## Experiment / extensions
Train a tiny classifier on synthetic separable data; record loss, accuracy and reproducible seed. Explain gradient accumulation and handling incomplete batches.

## Completed in Colab

- [x] Implement and annotate the training loop.
- [x] Pass the notebook acceptance check.
- [x] Implement and annotate validation with evaluation mode and gradient tracking disabled.
- [x] Run and document the seeded experiment, including loss and accuracy on held-out examples.

## Optional follow-ups

- Port the loop to `training.py` and enable its pytest check to run the same acceptance test from a local checkout.
- Add a numerical test that compares the reported mean loss with a hand-calculated result for two unequal batches. The validation run already exercises an incomplete batch.
- Rebuild the loop in a blank notebook and explain the training and validation steps aloud for interview practice.

## Run
Use the Colab badge above and run all cells to reproduce the acceptance check and validation experiment. The local module is still a starter. After porting the implementation, run `python -m pytest 01_training_loop/test_training.py -q` from the repository root.

## Results
The saved CPU Colab run trained a linear classifier for five epochs with SGD, a learning rate of 0.2, a batch size of 16, and random seed 42. It used 192 synthetic examples for training and 65 for validation. The target is whether the first of two input features is positive.

| Checkpoint | Training loss | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| Before training | — | 0.934 | 41.5% |
| After epoch 5 | 0.213 | 0.198 | 100.0% |

The loss is the example-weighted mean cross-entropy. The validation run includes a final batch of one example, and the notebook checks that held-out loss decreases. The result measures this small synthetic task.

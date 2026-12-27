# 08 — Distributed training

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/08_distributed_training/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Compute an example-weighted global metric via all-reduce of sums and counts when torch.distributed is initialized; otherwise compute locally. Return a float; raise ValueError when global count is zero. Then build torchrun DDP training and compare against single-process updates.

## Experiment / extensions
Run two CPU processes first; then use GPU DDP and investigate FSDP. Report effective batch size, communication overhead and throughput.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 08_distributed_training/test_distributed.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `distributed.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

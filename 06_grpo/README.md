# 06 — Simplified GRPO objective

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/06_grpo/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Accept rewards [B,G], return detached group-normalized advantages using population standard deviation and epsilon. Then implement a masked clipped policy-ratio objective with frozen old log-probs; document omitted KL and rollout details.

## Experiment / extensions
Use verifiable synthetic rewards. Plot outcome reward over runs; check zero-variance groups, clipping and masks. Do not claim this simplified objective reproduces full GRPO.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 06_grpo/test_grpo.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `grpo.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

# 04 — Autoregressive decoding

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/04_autoregressive_decoding/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Return [B,T+max_new_tokens] integer IDs, preserving input. Temperature 0 means greedy and positive temperature means sampling. Add optional top-k, EOS, and KV cache only after correctness.

## Experiment / extensions
Compare cached and uncached greedy outputs; measure prefill and decode separately with accelerator synchronization.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 04_autoregressive_decoding/test_decoding.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `decoding.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

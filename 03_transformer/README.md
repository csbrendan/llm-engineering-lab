# 03 — Small decoder-only transformer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/03_transformer/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Return an nn.Module mapping integer token IDs [B,T] to logits [B,T,V]. Implement token/position embeddings, pre-norm attention and MLP blocks, residuals, and causal masking.

## Experiment / extensions
Train on a synthetic next-token task. Report validation loss and parameter count. Verify no future-token leakage.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 03_transformer/test_transformer.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `transformer.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

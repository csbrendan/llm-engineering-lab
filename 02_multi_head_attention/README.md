# 02 — Multi-head attention

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/02_multi_head_attention/multihead_attention.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Accept tensors [B,H,T,D]. Compute scaled dot-product logits, optional causal mask (self-attention, square T), softmax and weighted values. Implement projections and head splitting in a follow-up.

## Experiment / extensions
Compare with torch.nn.functional.scaled_dot_product_attention; verify shape, causal invariance and backward gradients.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 02_multi_head_attention/test_attention.py -q
```

Use `multihead_attention.ipynb` for a standalone Colab coding session. Copy your completed implementation into `attention.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

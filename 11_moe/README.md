# 11 — Mixture-of-Experts (MoE) from scratch

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/11_moe/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise

Build a sparse, token-routed MoE feed-forward layer in PyTorch. Use it to replace the dense MLP in Exercise 03's decoder-only transformer. No specialized MoE library is needed.

- Implement a learned linear router (with bias) from `d_model` to `n_experts` and independent two-layer MLP experts (Linear → GELU → Linear).
- For each token, softmax over all E experts, choose the top k, and renormalize the selected weights to sum to one.
- Dispatch only selected tokens to each expert; combine weighted expert outputs and scatter/add them back into their original positions. Do not evaluate every expert on every token.
- Return the output, an unscaled differentiable balancing loss, and routing statistics. For N tokens, use the assignment fraction f_i = count_i / (N*k) and mean full-router probability p_i; the auxiliary loss is E * sum_i(f_i*p_i). Treat assignment fractions as constants for gradient purposes.
- Support k=1, k=E, and experts receiving no tokens. Reject invalid dimensions, empty inputs, and k outside [1,E]. Use no token dropping in the core exercise.

### Interface

`build_moe(d_model, hidden_dim, n_experts=4, top_k=2)` returns an nn.Module with an accessible `router` (nn.Linear) and `experts` (nn.ModuleList). Forward takes floating inputs [B,T,D] and returns `(y, aux_loss, stats)`, where y has the same shape, aux_loss is a scalar tensor, and stats contains `expert_counts` [E] (integer counts, including zero for unused experts). Each expert accepts a 2-D token batch [M,D]. Counts sum to B*T*k.

## Experiment / extensions

- Train tiny dense and MoE decoder-only models on the same synthetic next-token task, with identical data, seeds, training steps, and attention architecture. Start with E=4, k=2. Match active MLP compute approximately by adjusting the dense MLP width; report total and active parameter counts separately (including shared parameters and router overhead).
- Sweep k=1 vs k=2 and auxiliary coefficient (e.g., 0, 0.01, 0.1). Log held-out loss, per-expert token fractions, max expert load / mean load, number of unused experts, tokens/s, and peak GPU memory if available. Include the router and dispatch costs; fewer active parameters do not guarantee faster execution.
- Explain why renormalized top-1 weights give no task-loss gradient through the selected weight; investigate an alternative top-1 gate as an extension.
- Stretch: add a shared expert, capacity limits or router z-loss; then simulate expert parallelism with two CPU processes or run two GPUs using all-to-all token dispatch and return. Compare with the single-device layer and report communication and imbalance overhead. Keep this optional; a production-scale cluster is not required.

## Reading

[Hugging Face — The Ultimate MoE Training Handbook](https://huggingface-moe-blogpost.hf.space/): focus on Chapter 3 (routing, balancing, dispatch and performance); read Chapter 4 for serving and RL implications. Adapt ideas to the small lab rather than copying the cluster recipe.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs, especially sparse compute vs total memory, router collapse and expert parallelism.

## Run
From the repository root:

```bash
python -m pytest 11_moe/test_moe.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `moe.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

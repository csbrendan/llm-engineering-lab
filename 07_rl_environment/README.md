# 07 — Verifiable RL environment and rewards

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/07_rl_environment/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Score a synthetic hidden-bit task. Actions are 'ask', 'commit:0', 'commit:1', or invalid. Each ask costs ask_cost. First valid commit gets +1 if correct or -1 otherwise; no commit or invalid action gets -1. Stop at first terminal action; retain prior costs.

## Experiment / extensions
Enumerate short action sequences. Compare a guessing policy and information-gathering policy. Verify invalid exits cannot refund accumulated costs.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 07_rl_environment/test_environment.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `environment.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

# 10 — Model evaluation and error analysis

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/10_evaluation/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Return dict with accuracy and slice_accuracy mapping slice name to accuracy; reject unequal lengths and empty inputs. Start with classification and extend to parsing errors, abstentions, confidence intervals and paired baseline comparisons.

## Experiment / extensions
Compare two policies on identical held-out prompts, report denominators and slice-level errors, and keep raw predictions separate from aggregate metrics.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Run
From the repository root:

```bash
python -m pytest 10_evaluation/test_evaluation.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `evaluation.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

# 09 — Batched inference and performance

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csbrendan/llm-engineering-lab/blob/main/09_inference_engine/exercise.ipynb)

**Status: not implemented.** Starter scaffold; no results are claimed.

## Exercise
Return dict with p50_ms, p95_ms (nearest-rank percentile), and tokens_per_second. Validate nonempty nonnegative latencies and positive wall time. Then build an async queue-based batched server with deadlines and request IDs.

## Experiment / extensions
Measure TTFT, end-to-end latency and throughput at different concurrency and batch sizes. Report percentiles, workload and warmup separately.

## Definition of done
- [ ] Implement the starter function without copying a solution.
- [ ] Pass acceptance tests (remove the intentional xfail marker once implemented).
- [ ] Add an edge-case or numerical correctness test.
- [ ] Run and document the experiment, including configuration and actual results.
- [ ] Reimplement the key algorithm in a blank notebook and explain the trade-offs.

## Optional follow-on — Benchmark a serving engine

After completing the batched inference exercise, use the [benchmark harness](benchmarks/README.md) to measure time to first visible content, end-to-end latency, and throughput on an OpenAI-compatible vLLM or SGLang endpoint. Start with the single-request baseline, then follow the [measurement methodology](benchmarks/docs/methodology.md) and [DGX Spark experiment plan](benchmarks/docs/dgx-spark.md). Record serving-engine measurements using the [benchmark results template](benchmarks/results/README.md).

## Run
From the repository root:

```bash
python -m pytest 09_inference_engine/test_inference.py -q
```

Use `exercise.ipynb` for a standalone Colab coding session. Copy your completed implementation into `inference.py`, then run the tests.

## Results
Not run. Record date, hardware, seed, versions, metrics, and limitations here.

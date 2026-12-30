# LLM Inference Benchmarks

Reproducible experiments on LLM serving systems, initially targeting NVIDIA DGX Spark and OpenAI-compatible vLLM and SGLang endpoints. This is the serving-engine follow-on to [Exercise 09 — Batched inference and performance](../README.md).

**Status:** benchmark harness implemented; real GPU experiments are planned. No accelerator performance results are claimed yet.

## Research questions

| Experiment | Question | Status |
|---|---|---|
| Single-request baseline | How does prompt length affect time to first content? | Planned |
| Concurrency sweep | Where does throughput saturate and tail latency rise? | Planned |
| vLLM vs SGLang | How do engines compare on identical model and workload? | Planned |
| Prefix caching | How does shared-prefix reuse affect prefill latency? | Planned |
| Quantization | What are memory, throughput, latency and quality trade-offs? | Planned |
| Multi-GPU inference | What changes with tensor parallelism and communication? | Planned |
| Speculative decoding | How do acceptance and draft overhead affect throughput? | Planned |

## Quick start

Python 3.11+; the streaming client uses only the standard library. Start your own inference server separately, following its version-specific instructions. Use the model ID advertised by that server. Run these commands from the root of the LLM Engineering Lab repository.

```bash
cd 09_inference_engine/benchmarks
python -m unittest discover -s tests -v
python -m benchmarks.run --engine vllm --model YOUR_SERVED_MODEL_ID --concurrency 1 --requests 20 --output runs/vllm-c1.json
```

Set `OPENAI_API_KEY` as an environment variable only if your authorized server requires it. No key, endpoint URL, prompt or generated text is written to the result file.

For SGLang, use its own endpoint and `--engine sglang`. If a server version cannot return SSE usage, add `--no-stream-usage`; exact output-token throughput will be unavailable, not approximated.

## Metrics

- Time to first nonempty visible content (TTFT proxy), p50/p95/p99.
- End-to-end request latency and successful requests per second.
- Aggregate output-token throughput **only** when all successful requests report token usage.
- Observed content-chunk gaps, **not** true inter-token latency.
- Request errors and token-accounting coverage.

See [methodology](docs/methodology.md), [DGX Spark experiment plan](docs/dgx-spark.md), [planned runs](configs/experiment-matrix.json) and [result template](results/README.md).

The driver is closed-loop: a completed request releases a worker for the next request. It does not model a fixed arrival rate or measure server-internal queue, token or GPU timings. Prefix caching, quantization, parallelism and speculative decoding are controlled in the server configuration, not automatically toggled by this client.

Only use authorized endpoints; avoid confidential prompts, credentials, machine identifiers and employer data in public artifacts.

# DGX Spark experiment plan

Begin with one node, one supported model, and one inference engine at a time. Do not launch competing GPU workloads while collecting baselines. Confirm installed engine releases, CUDA/driver compatibility, model availability and aarch64 support using the official engine documentation before launching.

## Stage 1 — Baseline

Run concurrency 1 for short and long synthetic prompts, then sweep concurrency 1, 2, 4, 8 and 16 with 100+ requests per setting after the smoke test. Stop increasing concurrency if failures or unacceptable tail latency emerge. Repeat each setting three times.

## Stage 2 — Cross-engine comparison

Use the same model revision, precision, GPU resources, context limit and decoding settings with vLLM and SGLang. Note any default differences, especially prefix caching and scheduler configuration. Plot TTFT and output throughput against concurrency.

## Stage 3 — GPU and serving analysis

Collect GPU/accelerator memory telemetry, utilization, power and thermal observations where supported. On unified-memory systems distinguish reported GPU allocation, system memory and peak process memory; don't treat them as interchangeable. Record the exact telemetry tool and sampling interval.

## Stage 4 — Advanced experiments

Compare prefix-cache hit/miss workloads, supported quantization formats and speculative decoding. Use real measurements and quality checks. Only attempt multi-node serving after the network, backend support and single-node baseline are verified; record topology, communication backend and software versions.

## Reference documentation

- vLLM: https://docs.vllm.ai/
- SGLang: https://docs.sglang.ai/

No server-specific command is assumed; record the actual command for the version you run.

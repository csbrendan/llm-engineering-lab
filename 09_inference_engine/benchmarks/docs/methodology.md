# Measurement methodology

1. Hold model checkpoint and revision, tokenizer, prompt workload, decoding parameters, output cap, backend version, hardware, precision and context limits constant when comparing engines.
2. Record server launch settings, GPU count, interconnect, software versions and thermal/power conditions. Sanitize hostnames, addresses and tokens.
3. Warm up before timed runs. Use at least three repetitions per configuration and report each run, median and variation. Alternate backend order to reduce thermal bias.
4. Start with 20 requests for validation; increase to at least hundreds for stable tail estimates. Report sample counts; p99 from tiny samples is not reliable.
5. Synthetic prompt length is measured in words in the configuration, not tokens. Report actual server-reported token counts; use a pinned tokenizer for exact-length workloads in an extension.
6. TTFT means time from starting the HTTP request to first nonempty visible content, including network and scheduling. Reasoning-only chunks are excluded. Chunks may contain multiple tokens, so chunk gaps are not token-level ITL or TPOT.
7. End-to-end latency is from request start through SSE [DONE]. The client treats truncated streams as failed. A request may succeed without visible text, in which case TTFT is absent.
8. Successful output tokens divided by full timed wall duration includes client overhead and failures; if any successful request lacks usage, aggregate token throughput is null. Error counts are always reported.
9. Closed-loop concurrency is not an open-loop request arrival process. Use a separate arrivals-based driver for load/SLO studies.
10. Do not compare quantized models on latency alone: evaluate a pinned quality workload as well. Do not report speedups without the raw baseline and matching settings.

## Extensions
- Token-level server metrics and prefill/decode profiling.
- GPU telemetry with synchronized sampling and unified-memory caveats.
- Fixed-rate arrivals and SLO goodput.
- Explicit cold-cache vs warm-cache workload.
- Exact token-length prompts and paired quality evaluations.

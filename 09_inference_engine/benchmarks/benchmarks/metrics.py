"""Aggregate successful requests without inventing unavailable token counts."""
import math

def percentile(values, p):
    if not 0 < p <= 100:
        raise ValueError("p must be in (0, 100]")
    if not values:
        return None
    return sorted(values)[math.ceil(len(values)*p/100)-1]

def summarize(records, wall_s):
    if wall_s <= 0:
        raise ValueError("wall_s must be positive")
    ok = [r for r in records if r["status"] == "ok"]
    failed = len(records) - len(ok)
    def distribution(key):
        vals = [r[key] for r in ok if r.get(key) is not None]
        return {"count":len(vals), "p50":percentile(vals,50),
                "p95":percentile(vals,95), "p99":percentile(vals,99)}
    counts = [r.get("completion_tokens") for r in ok]
    complete = bool(ok) and all(c is not None for c in counts)
    total = sum(counts) if complete else None
    return {
        "requests":len(records), "successful_requests":len(ok),
        "failed_requests":failed, "wall_seconds":wall_s,
        "successful_requests_per_second":len(ok)/wall_s,
        "completion_tokens_accounted_requests":sum(c is not None for c in counts),
        "completion_tokens":total,
        "output_tokens_per_second":total/wall_s if total is not None else None,
        "ttft_ms":distribution("ttft_ms"),
        "e2e_ms":distribution("e2e_ms"),
        "observed_content_chunk_gap_ms":distribution("mean_content_chunk_gap_ms"),
    }

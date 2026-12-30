"""Closed-loop streaming workload driver; use only servers you control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import time
from .metrics import summarize
from .stream import stream_request

def make_prompt(index, words, seed):
    rng = random.Random(seed+index)
    vocab = ["river","stone","garden","ocean","cloud","forest","bridge","mountain","light","train"]
    # Distinct early prefix reduces accidental shared-prefix cache hits.
    context = " ".join(rng.choice(vocab) for _ in range(words))
    return f"Example {seed}-{index}. Write a detailed description of this synthetic sequence: {context}"

def run(args):
    def request(i):
        return stream_request(args.base_url,args.model,make_prompt(i,args.prompt_words,args.seed),
                              args.max_tokens,args.timeout,i,not args.no_stream_usage)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        warmup = list(pool.map(request,range(-args.warmup,0)))
        if any(r["status"] != "ok" for r in warmup):
            raise RuntimeError("Warmup failed; check server, model ID and stream compatibility")
        start = time.perf_counter()
        records = list(pool.map(request,range(args.requests)))
        wall = time.perf_counter()-start
    return {"schema_version":1, "timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "engine":args.engine,"model":args.model,
            "workload":{"mode":"closed_loop","concurrency":args.concurrency,"requests":args.requests,
                        "warmup_requests":args.warmup,"prompt_words":args.prompt_words,
                        "max_output_tokens":args.max_tokens,"seed":args.seed,
                        "include_usage":not args.no_stream_usage},
            "client":{"python":platform.python_version(),"architecture":platform.machine()},
            "summary":summarize(records,wall),"records":records}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url",default="http://127.0.0.1:8000/v1")
    p.add_argument("--model",required=True)
    p.add_argument("--engine",required=True,choices=["vllm","sglang","other"])
    p.add_argument("--concurrency",type=int,default=1)
    p.add_argument("--requests",type=int,default=20)
    p.add_argument("--warmup",type=int,default=4)
    p.add_argument("--prompt-words",type=int,default=128)
    p.add_argument("--max-tokens",type=int,default=128)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--timeout",type=float,default=120)
    p.add_argument("--no-stream-usage",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if min(a.requests,a.concurrency,a.prompt_words,a.max_tokens,a.timeout)<=0 or a.warmup<0:
        p.error("positive workload values required; warmup may be zero")
    if a.output.exists():
        p.error("output already exists; choose a new filename")
    result = run(a)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result["summary"],indent=2))
    return 1 if result["summary"]["failed_requests"] else 0

if __name__ == "__main__":
    raise SystemExit(main())

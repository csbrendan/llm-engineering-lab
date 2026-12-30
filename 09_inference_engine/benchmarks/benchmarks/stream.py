"""OpenAI-compatible chat-completions SSE client (standard library only)."""
import json
import os
import time
import urllib.request

def iter_sse_data(lines):
    """Yield SSE data events, honoring multi-line data and blank delimiters."""
    data = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n") if isinstance(raw, bytes) else raw.rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)

def stream_request(base_url, model, prompt, max_tokens, timeout, request_id, include_usage=True):
    body = {"model":model, "messages":[{"role":"user","content":prompt}],
            "max_tokens":max_tokens, "temperature":0, "stream":True}
    if include_usage:
        body["stream_options"] = {"include_usage":True}
    headers = {"Content-Type":"application/json", "Accept":"text/event-stream"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    request = urllib.request.Request(base_url.rstrip("/")+"/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
    started = time.perf_counter()
    first = last = None
    gaps = []
    chunks = 0
    usage = {}
    done = False
    finish_reason = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for data in iter_sse_data(response):
                now = time.perf_counter()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError("server returned streaming error")
                if isinstance(event.get("usage"), dict):
                    usage.update(event["usage"])
                for choice in event.get("choices") or []:
                    if choice.get("index",0) != 0:
                        continue
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    content = (choice.get("delta") or {}).get("content")
                    if isinstance(content,str) and content:
                        if first is None:
                            first = now
                        if last is not None:
                            gaps.append((now-last)*1000)
                        last = now
                        chunks += 1
        if not done:
            raise RuntimeError("SSE stream ended without [DONE]")
        return {"request_id":request_id, "status":"ok", "finish_reason":finish_reason,
                "ttft_ms":None if first is None else (first-started)*1000,
                "e2e_ms":(time.perf_counter()-started)*1000,
                "mean_content_chunk_gap_ms":sum(gaps)/len(gaps) if gaps else None,
                "content_chunks":chunks, "prompt_tokens":usage.get("prompt_tokens"),
                "completion_tokens":usage.get("completion_tokens")}
    except Exception as exc:
        # Keep logs free of request bodies, server messages and secrets.
        return {"request_id":request_id,"status":"error","error_type":type(exc).__name__,
                "e2e_ms":(time.perf_counter()-started)*1000}

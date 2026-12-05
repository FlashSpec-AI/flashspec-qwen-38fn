"""Small OpenAI SSE health and throughput probe, using the standard library."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.request import Request, urlopen


def get(base, path):
    with urlopen(base.rstrip("/") + path, timeout=15) as response:
        return json.load(response)


def sample(base, model, timeout):
    body = dict(model=model, messages=[dict(role="user", content="Explain binary search with Python code.")],
                max_tokens=256, temperature=1.0, top_p=0.95, top_k=20, stream=True,
                stream_options={"include_usage": True})
    request = Request(base.rstrip("/") + "/v1/chat/completions",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    tokens = None
    done = False
    with urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = time.monotonic() - start
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
    if not done or first is None or tokens is None or tokens <= 0:
        raise RuntimeError("Incomplete SSE response or missing token usage")
    return tokens, first


def run(base, concurrency, duration):
    with urlopen(base.rstrip("/") + "/health", timeout=15) as response:
        assert response.status == 200
    model = get(base, "/v1/models")["data"][0]["id"]
    start = time.monotonic()
    deadline = start + duration

    def worker():
        rows = []
        while time.monotonic() < deadline:
            # Drain each dispatched request; report elapsed including the drain.
            rows.append(sample(base, model, timeout=max(120, duration)))
        return rows

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = [row for group in pool.map(lambda _: worker(), range(concurrency)) for row in group]
    elapsed = time.monotonic() - start
    tokens = sum(row[0] for row in rows)
    return dict(model=model, concurrency=concurrency, completed=len(rows),
                completion_tokens=tokens, elapsed_including_drain_s=elapsed,
                output_tokens_per_s=tokens / elapsed,
                mean_ttft_s=sum(row[1] for row in rows) / len(rows),
                scope="synthetic smoke probe; not a reproduction of the research workload")

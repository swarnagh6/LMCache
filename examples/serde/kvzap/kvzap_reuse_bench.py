# SPDX-License-Identifier: Apache-2.0
"""Measure KV reuse from L2 against recomputation on a live vLLM + LMCache stack.

For each of ``--num-prompts`` unique prompts the script runs:

1. ``recompute``: first request. Nothing is cached, so vLLM prefills the
   whole prompt. LMCache stores the KV to L1 and, through the L2 adapter's
   serde (``kvzap_heuristic``), to L2.
2. Waits until the LMCache store controllers are idle, clears L1 through
   ``POST /cache/clear`` and checks that L1 is empty. L2 keeps the pruned
   chunks.
3. ``l2_reuse``: same request. LMCache misses L1, loads the pruned chunks
   from L2, scatters them back (pruned tokens zero-filled) and vLLM prefills
   only the uncached tail.
4. ``l1_reuse`` (unless ``--skip-l1``): same request again, served from L1.

TTFT is measured from request send to the first streamed token. vLLM must
run with ``--no-enable-prefix-caching`` so repeats are not served from GPU
memory. The hit tokens of every request are read from vLLM's
``vllm:external_prefix_cache_hits_total`` counter, so a ``l2_reuse`` row with
zero hits is a recomputation, not a reuse.

Results are written as one JSON line per request plus a summary.

Example::

    python examples/serde/kvzap/kvzap_reuse_bench.py \\
        --model Qwen/Qwen2.5-32B-Instruct --prompt-tokens 8192 \\
        --num-prompts 8 --l2-path /mnt/drives/nvme1n1/bm_offload_data \\
        --output /tmp/kvzap_results.jsonl
"""

# Standard
from pathlib import Path
from typing import Any, Optional
import argparse
import http.client
import json
import random
import statistics
import time
import urllib.parse
import urllib.request

_WORDS = (
    "river engine signal harvest copper lantern orbit meadow cipher granite "
    "falcon ledger quartz tundra voyage beacon cobalt prairie summit vector "
    "harbor ember canyon glacier momentum relay saddle timber violet zenith "
    "archive breeze crystal dynamo fossil grove horizon island jasmine kernel"
).split()
# Older vLLM exports the counter without the ``_total`` suffix.
_HIT_METRICS = (
    "vllm:external_prefix_cache_hits_total",
    "vllm:external_prefix_cache_hits",
)


def _http_json(method: str, url: str, body: Optional[dict[str, Any]] = None) -> Any:
    """Send a JSON request and return the decoded JSON response."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def _external_hit_tokens(vllm_url: str) -> Optional[float]:
    """Return vLLM's cumulative external prefix-cache hit tokens, if exported."""
    with urllib.request.urlopen(f"{vllm_url}/metrics", timeout=30) as resp:
        text = resp.read().decode()
    totals: dict[str, float] = {}
    for line in text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in _HIT_METRICS:
            totals[name] = totals.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    for name in _HIT_METRICS:
        if name in totals:
            return totals[name]
    return None


def _sum_status_field(status: Any, field: str) -> Optional[int]:
    """Sum ``field`` over every nested dict of a ``/status`` response.

    Returns:
        The sum, or None if no dict carries ``field``.
    """
    if isinstance(status, dict):
        values = [] if field not in status else [int(status[field])]
        children = list(status.values())
    elif isinstance(status, list):
        values, children = [], status
    else:
        return None
    for child in children:
        found = _sum_status_field(child, field)
        if found is not None:
            values.append(found)
    return sum(values) if values else None


def _store_backlog(status: Any) -> int:
    """Sum in-flight and pending store work across all store controllers."""
    return (_sum_status_field(status, "in_flight_task_count") or 0) + (
        _sum_status_field(status, "pending_keys_count") or 0
    )


def _wait_store_idle(lmcache_url: str, timeout: float) -> None:
    """Wait until every store controller reports no pending or in-flight work.

    Raises:
        TimeoutError: If stores are still running after ``timeout`` seconds.
    """
    deadline = time.monotonic() + timeout
    idle_polls = 0
    # Two consecutive idle reads: the counters can both read zero between a
    # controller popping keys and submitting the store.
    while idle_polls < 2:
        if time.monotonic() > deadline:
            raise TimeoutError("LMCache L2 stores did not finish")
        backlog = _store_backlog(_http_json("GET", f"{lmcache_url}/status"))
        idle_polls = idle_polls + 1 if backlog == 0 else 0
        time.sleep(0.25)


def _clear_l1(lmcache_url: str) -> None:
    """Clear LMCache L1 and verify no object survived.

    Raises:
        RuntimeError: If L1 still holds objects, which would turn the next
            ``l2_reuse`` request into an L1 hit, or the count is missing.
    """
    _http_json("POST", f"{lmcache_url}/cache/clear", {"force": False})
    status = _http_json("GET", f"{lmcache_url}/status")
    remaining = _sum_status_field(status, "total_object_count")
    if remaining is None:
        raise RuntimeError("LMCache /status has no L1 total_object_count")
    if remaining:
        raise RuntimeError(f"L1 still holds {remaining} objects after clear")


def _make_prompt(rng: random.Random, num_words: int, tag: str) -> str:
    """Return a random-word document whose first words are unique to ``tag``."""
    body = " ".join(rng.choice(_WORDS) for _ in range(num_words))
    return f"Document {tag}. {body}\n\nSummarize the document above in three sentences."


def _count_tokens(vllm_url: str, model: str, prompt: str) -> int:
    """Return the prompt's token count from vLLM's ``/tokenize`` endpoint."""
    return int(
        _http_json("POST", f"{vllm_url}/tokenize", {"model": model, "prompt": prompt})[
            "count"
        ]
    )


def _stream_completion(
    vllm_url: str, model: str, prompt: str, max_tokens: int
) -> dict[str, Any]:
    """Send a streaming completion; return TTFT, latency, text and usage."""
    parsed = urllib.parse.urlparse(vllm_url)
    if parsed.hostname is None:
        raise ValueError(f"--vllm-url has no host: {vllm_url}")
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=600)
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    start = time.perf_counter()
    conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"vLLM returned {resp.status}: {resp.read()[:500]!r}")
    ttft: Optional[float] = None
    text: list[str] = []
    usage: dict[str, Any] = {}
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - start
                text.append(choice["text"])
    latency = time.perf_counter() - start
    conn.close()
    return {
        "ttft_s": ttft,
        "latency_s": latency,
        "text": "".join(text),
        "prompt_tokens": usage.get("prompt_tokens"),
    }


def _dir_bytes(path: Optional[Path]) -> Optional[int]:
    """Return the total size of files under ``path``, or None without a path."""
    if path is None:
        return None
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _run_request(
    args: argparse.Namespace, prompt_id: int, mode: str, prompt: str
) -> dict[str, Any]:
    """Run one measured request and return its result row."""
    hits_before = _external_hit_tokens(args.vllm_url)
    result = _stream_completion(args.vllm_url, args.model, prompt, args.max_tokens)
    hits_after = _external_hit_tokens(args.vllm_url)
    hit_tokens = (
        None
        if hits_before is None or hits_after is None
        else int(hits_after - hits_before)
    )
    row = {"prompt_id": prompt_id, "mode": mode, "hit_tokens": hit_tokens, **result}
    ttft = "none" if result["ttft_s"] is None else f"{result['ttft_s']:.3f}s"
    print(
        f"[prompt {prompt_id}] {mode:<9} ttft={ttft} "
        f"prompt_tokens={result['prompt_tokens']} hit_tokens={hit_tokens}",
        flush=True,
    )
    return row


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-mode TTFT and the reuse validity checks."""
    summary: dict[str, Any] = {}
    for mode in ("recompute", "l2_reuse", "l1_reuse"):
        ttfts = [r["ttft_s"] for r in rows if r["mode"] == mode and r["ttft_s"]]
        if ttfts:
            summary[mode] = {
                "n": len(ttfts),
                "ttft_mean_s": statistics.mean(ttfts),
                "ttft_median_s": statistics.median(ttfts),
                "ttft_max_s": max(ttfts),
            }
    if "recompute" in summary and "l2_reuse" in summary:
        summary["l2_speedup_vs_recompute"] = (
            summary["recompute"]["ttft_mean_s"] / summary["l2_reuse"]["ttft_mean_s"]
        )
    l2_rows = [
        r
        for r in rows
        if r["mode"] == "l2_reuse"
        and r["hit_tokens"] is not None
        and r["prompt_tokens"]
    ]
    if l2_rows:
        # Below 1 because the trailing partial chunk is always recomputed; near
        # 0 means the L2 fetch failed and the row measured recomputation.
        summary["l2_reuse_hit_fraction"] = statistics.mean(
            r["hit_tokens"] / r["prompt_tokens"] for r in l2_rows
        )
    # Non-zero means stale cache entries served the "recompute" rows.
    summary["recompute_rows_with_hits"] = sum(
        1 for r in rows if r["mode"] == "recompute" and r["hit_tokens"]
    )
    cold = {r["prompt_id"]: r["text"] for r in rows if r["mode"] == "recompute"}
    warm = [r for r in rows if r["mode"] == "l2_reuse"]
    if warm:
        summary["l2_output_matches_recompute"] = sum(
            r["text"] == cold[r["prompt_id"]] for r in warm
        ) / len(warm)
    return summary


def main() -> None:
    """Run the reuse-vs-recompute benchmark."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--vllm-url", default="http://localhost:8000")
    parser.add_argument("--lmcache-url", default="http://localhost:8080")
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--l2-path", type=Path, help="fs adapter base_path, to report stored bytes"
    )
    parser.add_argument("--store-timeout", type=float, default=300.0)
    parser.add_argument("--skip-l1", action="store_true")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="unmeasured short requests sent first, to exclude engine warmup",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.vllm_url = args.vllm_url.rstrip("/")
    args.lmcache_url = args.lmcache_url.rstrip("/")

    rng = random.Random(args.seed)
    probe = _make_prompt(rng, 1000, "probe")
    tokens_per_word = _count_tokens(args.vllm_url, args.model, probe) / 1000
    num_words = int(args.prompt_tokens / tokens_per_word)

    for i in range(args.warmup):
        _stream_completion(
            args.vllm_url, args.model, _make_prompt(rng, 64, f"warmup-{i}"), 4
        )
    _wait_store_idle(args.lmcache_url, args.store_timeout)

    rows: list[dict[str, Any]] = []
    l2_bytes_start = _dir_bytes(args.l2_path)
    for prompt_id in range(args.num_prompts):
        prompt = _make_prompt(rng, num_words, f"{args.seed}-{prompt_id}")
        rows.append(_run_request(args, prompt_id, "recompute", prompt))
        _wait_store_idle(args.lmcache_url, args.store_timeout)
        _clear_l1(args.lmcache_url)
        rows.append(_run_request(args, prompt_id, "l2_reuse", prompt))
        if not args.skip_l1:
            rows.append(_run_request(args, prompt_id, "l1_reuse", prompt))

    summary = _summarize(rows)
    l2_bytes_end = _dir_bytes(args.l2_path)
    if l2_bytes_start is not None and l2_bytes_end is not None:
        stored_tokens = sum(
            r["prompt_tokens"] or 0 for r in rows if r["mode"] == "recompute"
        )
        summary["l2_bytes_written"] = l2_bytes_end - l2_bytes_start
        summary["l2_bytes_per_prompt_token"] = (
            summary["l2_bytes_written"] / stored_tokens if stored_tokens else None
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
        out.write(json.dumps({"summary": summary}) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Reproducible streaming inference benchmark for llama.cpp /completion."""
import argparse
import concurrent.futures
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import random
import statistics
import threading
import time
import urllib.request

PROMPTS = [
    "Explain why cache memory can reduce latency in a computer.",
    "Give three reasons to monitor a distributed storage system.",
    "Explain the difference between throughput and response time.",
    "Describe how a container differs from a virtual machine.",
    "Explain why batching can increase the throughput of a service.",
    "Describe two ways to detect a performance regression.",
]
@dataclasses.dataclass
class Sample:
    request_id: int
    concurrency: int
    ttft_ms: float
    latency_ms: float
    output_tokens: int
    input_tokens: int
    engine_prefill_ms: float
    engine_decode_ms: float
    engine_decode_tps: float

def percentile(values, q):
    """Nearest-rank percentile; n must be nonzero."""
    if not values or not 0 < q <= 1:
        raise ValueError("nonempty values and percentile in (0,1] required")
    return sorted(values)[math.ceil(q * len(values)) - 1]

def stream_request(endpoint, prompt, request_id, concurrency, output_tokens, timeout=120):
    body = {"prompt": prompt, "n_predict": output_tokens, "temperature": 0,
            "seed": 42, "stream": True, "cache_prompt": False,
            "ignore_eos": True, "return_tokens": True}
    request = urllib.request.Request(endpoint.rstrip("/") + "/completion",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = None
    final = None
    # TTFT estimates client-visible arrival of the first emitted token/content;
    # it includes HTTP/queuing/prefill. No whitespace trimming.
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if not event.get("stop") and (event.get("tokens") or event.get("content")) and first is None:
                first = time.perf_counter()
            if event.get("stop"):
                final = event
    end = time.perf_counter()
    if first is None or final is None:
        raise RuntimeError("Incomplete stream or missing first token")
    timing = final.get("timings", {})
    n = timing.get("predicted_n", final.get("tokens_predicted"))
    i = timing.get("prompt_n", final.get("tokens_evaluated"))
    if not isinstance(n, int) or n <= 0 or not isinstance(i, int) or i <= 0:
        raise RuntimeError("Server did not provide reliable token counts")
    if n != output_tokens:
        raise RuntimeError(f"Expected {output_tokens} output tokens, received {n}")
    return Sample(request_id, concurrency, (first-start)*1000, (end-start)*1000,
                  n, i, float(timing["prompt_ms"]), float(timing["predicted_ms"]),
                  float(timing["predicted_per_second"]))

def summarize(samples, elapsed):
    if not samples or elapsed <= 0:
        raise ValueError("No successful samples")
    return {
        "requests": len(samples), "elapsed_s": elapsed,
        "requests_per_s": len(samples)/elapsed,
        "aggregate_output_tokens_per_s": sum(s.output_tokens for s in samples)/elapsed,
        **{f"{metric}_p{p}": percentile([getattr(s, metric) for s in samples], p/100)
           for metric in ("ttft_ms","latency_ms") for p in (50,95,99)},
        "median_engine_decode_tps": statistics.median(s.engine_decode_tps for s in samples),
    }

class ResourceSampler:
    """Optional process CPU/RSS sampling with psutil; not host-wide utilization."""
    def __init__(self, pid):
        self.pid = pid
        self.done = threading.Event()
        self.rows = []
        self.error = None
    def __enter__(self):
        if self.pid is None:
            return self
        import psutil
        self.proc = psutil.Process(self.pid)
        self.proc.cpu_percent(None)
        def sample():
            try:
                while not self.done.wait(.25):
                    self.rows.append((self.proc.cpu_percent(None), self.proc.memory_info().rss))
            except psutil.Error as exc:
                self.error = type(exc).__name__
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self
    def __exit__(self, *args):
        self.done.set()
        if self.pid is not None:
            self.thread.join()
    def summary(self):
        return {"sample_count": len(self.rows),
                "mean_process_cpu_percent": statistics.mean(r[0] for r in self.rows) if self.rows else None,
                "peak_observed_rss_mib": max(r[1] for r in self.rows)/2**20 if self.rows else None,
                "sampling_error": self.error}

def run(args):
    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    configs = [int(x) for x in args.concurrency.split(",")]
    if not configs or min(configs)<1 or args.requests<max(configs) or args.tokens<1:
        raise ValueError("Use positive concurrency and at least one request per worker")
    # Same prompt sequence for every scenario. No external data.
    order = list(range(args.requests))
    random.Random(42).shuffle(order)
    prompts = [PROMPTS[i % len(PROMPTS)] + f" Example number {i}." for i in order]
    all_samples, results = [], []
    for c in configs:
        # Exclude warm-up from results; warm every configured worker.
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            list(pool.map(lambda j: stream_request(args.endpoint, "Describe a warm-up experiment "+str(j), -1, c, args.tokens),range(c)))
        failures = []
        with ResourceSampler(args.server_pid) as sampler:
            started = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
                futures = [pool.submit(stream_request,args.endpoint,p,i,c,args.tokens) for i,p in enumerate(prompts)]
                samples = []
                for i,f in enumerate(futures):
                    try:
                        samples.append(f.result())
                    except Exception as e:
                        failures.append({"request_id": i,"type":type(e).__name__,"message":str(e)})
            elapsed = time.perf_counter()-started
        result = {"concurrency": c, "attempts": args.requests,"failures": failures,
                  "resources":sampler.summary(), "metrics":summarize(samples, elapsed) if samples else None}
        results.append(result)
        all_samples.extend(samples)
        print(json.dumps(result), flush=True)
    metadata = {"timestamp_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
                "python":platform.python_version(),"os":platform.system()+" "+platform.release(),
                "logical_cpus":os.cpu_count(),"engine":args.engine,"model":args.model,
                "model_sha256":args.model_sha256,"device":args.device,
                "server_threads":args.server_threads,"server_slots":args.server_slots,
                "server_context":args.server_context,"output_tokens":args.tokens,
                "prompt_seed":42,"workload_sha256":hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                "prompt_cache_requested":False,"scenarios":results}
    (out/"summary.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    with (out/"requests.csv").open("w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=[f.name for f in dataclasses.fields(Sample)])
        writer.writeheader()
        writer.writerows(dataclasses.asdict(s) for s in all_samples)
    return 1 if any(r["failures"] for r in results) else 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint",default="http://127.0.0.1:18091")
    p.add_argument("--output",required=True)
    p.add_argument("--concurrency",default="1,2,4")
    p.add_argument("--requests",type=int,default=24)
    p.add_argument("--tokens",type=int,default=40)
    p.add_argument("--server-pid",type=int)
    p.add_argument("--model",required=True)
    p.add_argument("--model-sha256",required=True)
    p.add_argument("--engine",required=True)
    p.add_argument("--device",required=True)
    p.add_argument("--server-threads",type=int,required=True)
    p.add_argument("--server-slots",type=int,required=True)
    p.add_argument("--server-context",type=int,required=True)
    return run(p.parse_args())

if __name__=="__main__":
    raise SystemExit(main())

# AI Inference Performance Lab

**A practical, reproducible LLM serving benchmark: concurrency, latency, throughput, and CPU telemetry.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![Inference](https://img.shields.io/badge/Inference-llama.cpp-green) ![Validation](https://img.shields.io/badge/Validation-144%2F144%20requests-success)

> Provenance: an AI-assisted portfolio demonstration for Jules Alfani, December 2026. The initial implementation, documentation and measured experiments were produced with AI assistance. Not employer work, an assessment submission, independently authored code, or a production deployment. Results are real runs, not synthetic latency estimates. This release is CPU-only: no NVIDIA GPU, CUDA or distributed-training performance is claimed.

## Engineering question

How does increasing simultaneous language-model requests affect aggregate throughput and tail latency when CPU resources remain constant?

The lab exercises an actual quantized language model, captures streamed responses over HTTP and records request-level timings, exact output token counts and sampled process resource usage. The Python client is standard-library-only, except optional psutil telemetry.

## Measured results

**Platform:** Intel Core i7-12700H (14 physical cores / 20 logical processors), Windows, 32 GB RAM. CPU-only, llama.cpp b13837 (commit 46974534e), SmolLM2-135M-Instruct Q4_K_M, 8 inference threads, 4 slots, 4096-token total context. 24 requests per scenario, 40 output tokens per request. Requests use the same deterministic prompt set in each scenario; per-scenario warmup excluded; prompt cache disabled in request parameters. No model weights or executable binaries are committed.

| Concurrent requests | Run 1 output tok/s | Run 2 output tok/s | Run 1 TTFT P50 (ms) | Run 2 TTFT P50 (ms) | Run 1 E2E P99 (ms) | Run 2 E2E P99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 114.9 | 108.0 | 50.8 | 51.8 | 408.1 | 417.6 |
| 2 | 134.4 | 129.7 | 90.2 | 94.0 | 785.1 | 823.0 |
| 4 | 195.9 | 187.4 | 161.8 | 163.0 | 875.2 | 894.1 |

**144/144 measured requests succeeded** across two sweeps (1→2→4, then 4→2→1). Each successful request generated exactly 40 tokens. Four client tests passed natively and during the Docker image build.

![Measured throughput and latency by concurrency](benchmark-results.svg)

**Interpretation:** four simultaneous requests increased aggregate output throughput by about 70–73% relative to a single request, while P99 end-to-end response latency more than doubled. The direction repeated in the reverse-order run. Server process CPU averaged about 7.9–8.0 logical-core equivalents; measured peak resident memory was about 272–283 MiB. The result is consistent with concurrent batching improving total output rate while sharing compute and scheduling across requests. It does not isolate the exact bottleneck. For a hypothetical 600 ms P99 SLO only concurrency 1 passed in both small samples. A reliable operational SLO needs many more samples and controlled load, power, background activity and repeated trials.

**Limitations:** nearest-rank P99 with n=24 is the maximum observation, not a production tail estimate. Closed-loop load (workers submit another request when free) is not an open-loop arrival-rate benchmark. The model is deliberately tiny for local practice and is not a benchmark of model accuracy, large-model inference, GPU performance, or datacenter capacity. CPU% and RSS are sampled process metrics, not system totals or GPU memory. Results vary across machines and conditions.

## Architecture

```mermaid
flowchart LR
  P[Deterministic prompts] --> W[Python concurrent workers]
  W -->|HTTP streaming /completion| S[llama.cpp local server]
  S --> M[SmolLM2 Q4_K_M]
  S -->|SSE tokens and timings| W
  R[Optional process telemetry] --> J[JSON summary + CSV raw requests]
  W --> J
  J --> A[Latency/throughput analysis]
```

## Reproduce on Windows

Requires Python 3.11+ and a Windows x64 machine. Run from the repo root:

```powershell
powershell -File setup-windows.ps1
python -m unittest -v
python run_local.py --output results/my-run --threads 8
python run_local.py --output results/my-repeat --threads 8 --concurrency 4,2,1
```

The setup script retrieves pinned, checksum-verified public model and server assets into ignored folders and installs optional psutil into a local folder, not system-wide. The launcher binds to localhost and shuts down its own inference process when finished. Each run creates a fresh result directory and reports failed requests; failed requests are not silently omitted from attempts. Raw generated text is not stored.

## Docker and CI

```bash
docker build -t inference-lab .
docker run --rm --network none --entrypoint python inference-lab -m unittest -v
```

The image packages the benchmark client, not the model server. For inference, use a compatible llama.cpp endpoint; pass endpoint, model checksum, actual device, thread/slot/context settings and output directory to `benchmark.py --help`. The Docker image build and four local unit tests were verified. CI definition targets Windows/Linux and Python 3.11/3.12; remote CI status is separate from actual model benchmark results.

## Evidence and interview practice

- [Run 1 summary](cpu-run-1-summary.json) and [raw requests](cpu-run-1-requests.csv)
- [Run 2 summary](cpu-run-2-summary.json) and [raw requests](cpu-run-2-requests.csv)
- [Hands-on walkthrough and interview questions](WALKTHROUGH.md)

**Next phase, not yet implemented:** run the same experiment on a real NVIDIA GPU; capture VRAM, GPU utilization and timeline profiles; benchmark larger models under an explicit latency SLO. Use CUDA, vLLM, NVIDIA AIPerf and Nsight Systems when compatible GPU hardware is available. Do not claim results until tested.

## Upstream resources

- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [Pinned llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13837)
- [SmolLM2 original model](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [GGUF quantization](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) (Apache-2.0 model license)
- [NVIDIA AIPerf metric definitions](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference)

Only original demo code and measurement summaries from public synthetic prompts are published. Third-party models and binaries retain their respective licenses; they are downloaded separately.

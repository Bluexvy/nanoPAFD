# nanoPAF

nanoPAF is a single-node inference engine for studying **prefill, decode attention, and mixture-of-experts (MoE) execution on separate GPUs**. Two attention workers can decode at different layers while sharing one persistent MoE kernel over NVLink.

The default **1P2A1F** configuration uses four GPUs. Pass three device IDs to run **1P1A1F** as a baseline. Both layouts use one process per GPU with tensor and expert parallelism set to 1.

**Validation status.** The three-worker and four-worker CPU paths have passed numerical tests. The CUDA library builds for SM80 and SM90 with CUDA 12.6. Physical NVLink transfers, GPU numerical accuracy, full-checkpoint generation, and performance still need hardware validation.

## Quick start on CPU

Use Python 3.10 or later. Run these commands from the repository root in a virtual environment with the appropriate PyTorch build for your system.

```bash
python -m pip install -e '.[test]'
python examples/smoke.py
OMP_NUM_THREADS=1 python -m pytest -q -rs
```

The smoke test runs without a checkpoint. It generates two tokens from a 128-token prompt, then generates three tokens for each of 96 short requests. Expect **48 requests per attention worker**. The printed token IDs come from random weights.

The CPU backend uses a small two-layer Qwen2MoE model with top-4 routing and a gated shared expert. It uses shared memory and a pipe per attention worker to test scheduling and numerical correctness. On Windows, [smoke.ps1](smoke.ps1) runs the example in WSL if you already have Ubuntu-24.04 and a Python environment at `~/.cache/nanopaf/venv` with the project installed.

## Architecture

The CPU-side `LLMEngine` uses `spawn` to start the workers. Device IDs follow the order **P, A0, A1, F**. In the three-GPU layout the order is **P, A0, F**.

| Worker | Default GPU | Responsibilities | BF16 weights |
| --- | --- | --- | ---: |
| P | 0 | Run the full model on each prompt, write KV directly into the assigned A's cache, and sample the first token | 26.67 GiB |
| A0 | 1 | Run decode attention, route tokens, add residuals, and sample subsequent tokens | 1.92 GiB |
| A1 | 2 | Run the same decode loop independently with its own KV pool and output slots | 1.92 GiB |
| F | 3 | Execute routed and shared experts for both A workers in one persistent CUDA grid | 24.75 GiB |

The GPU backend targets [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B). Its [model configuration](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/main/config.json) has 24 layers, a hidden size of 2,048, and 16 KV heads. Each layer routes a token to four of 60 experts and applies a separate sigmoid gate to the shared expert. The router computes the softmax in FP32 over all 60 experts and preserves the original probabilities of the top four.

Each A owns a paged KV cache. A 256-token page holds keys and values across all 24 layers and occupies 48 MiB. The default `--pages 128` reserves **6 GiB per A**. Allow additional memory for activations, CUDA contexts, and temporary buffers.

### How two attention workers share F

1. The engine balances batches by reserved pages and request count. Each request stays on one A for its entire lifetime.
2. P alternates between the two queues at prompt boundaries when both have work. A page number is local to its owner, so P selects the destination by worker and page number.
3. By default each A waits for its own batch's first tokens and KV entries. With continuous scheduling, A can start a ready subset and admit more requests between decode steps.
4. F polls workers in round-robin order and tracks four independent slot generations. With merging enabled, two already-ready 48-row requests for the same layer share a single 96-row plan. F reads both packets in place, reuses one 5,384 KiB workspace, and returns each result to its original slot.
5. Each A drains its outstanding calls and sends `STOP`. F acknowledges each worker independently and exits after the last one stops. All workers detach imported CUDA IPC mappings before the owners free their allocations.

## Build the NVLink backend

Use a single Linux host with a consistent `CUDA_VISIBLE_DEVICES` order across processes. The selected GPUs must support BF16 and CUDA IPC, have compute capability 8.0 or higher, and have pairwise NVLink connectivity. F requires cooperative kernel launches. Each A and F pair needs native peer atomics in both directions.

Start with CUDA-enabled PyTorch, a compatible CUDA toolkit with NVCC, CMake 3.22 or later, and Triton. The default attention backend uses FlashAttention 2.

```bash
nvidia-smi topo -m
python -m pip install -e '.[test]' packaging ninja
python -m pip install 'flash-attn>=2.6,<3' --no-build-isolation
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;90"
cmake --build build -j 2
python -m nanopaf.preflight --devices 0 1 2 3 --prefill-moe triton
```

**Rebuild the native library when upgrading to ABI v3**, including for the three-GPU baseline. Adjust `CMAKE_CUDA_ARCHITECTURES` for your hardware. The source checkout uses `build/libnanopaf.so` by default. Set `NANOPAF_LIBRARY` to select a different build. Keep `CUDA_LAUNCH_BLOCKING` unset for the persistent kernel.

The Python bindings use `ctypes` and check the ABI version and buffer sizes at startup. Zero-copy KV views depend on the private PyTorch API `torch._C._construct_storage_from_data_pointer`. The topology check maps visible CUDA ordinals to PCI addresses before reading the NVLink matrix from `nvidia-smi`.

## Validate on GPU

After installing the dependencies above, use the [validation script](scripts/validate.sh) on the target server. It builds for SM90 by default, checks dependencies, pairwise NVLink, available memory and optional checkpoint headers, then runs single-GPU and multi-GPU tests. A skipped required hardware test fails the stage.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
MODEL=/models/Qwen1.5-MoE-A2.7B
bash scripts/validate.sh 4 "$MODEL"
```

Omit the path to exercise communication and kernels without model files. Use `bash scripts/validate.sh 3` for three GPUs or `bash scripts/validate.sh cpu` for the CPU suite. Set `CUDA_ARCHS` to override the build target. Preflight reports lower bounds on memory usage. Real execution also needs memory for activations and the runtime.

### Run individual stages

The first two checks use random weights. Set `MODEL` to a local Hugging Face directory containing `config.json` and either `model.safetensors` or the original shards with `model.safetensors.index.json`. Text generation also requires the tokenizer files. The repository does not include model weights.

```bash
# 1. Compare the persistent MoE kernel against PyTorch on one GPU.
NANOPAF_GPU_TEST=1 python -m pytest -q tests/test_persistent.py tests/test_grouped_moe.py::test_grouped_cuda_graph

# 2. Exercise both KV pools, four slots, staggered shutdown, and attention.
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NANOPAF_NVLINK_TEST=4
python -m pytest -q -rs tests/test_nvlink.py tests/test_attention.py

# 3. Compare the first two greedy tokens for 128- and 256-token prompts.
MODEL=/models/Qwen1.5-MoE-A2.7B
NANOPAF_CHECKPOINT="$MODEL" python -m pytest -q tests/test_checkpoint.py
NANOPAF_CHECKPOINT="$MODEL" NANOPAF_OPTIMIZED=1 python -m pytest -q tests/test_checkpoint.py
```

The checkpoint test shuts down the workers before recomputing each step with the full model on GPU 0. Nearly tied logits can change the greedy choice in BF16. The test reports the logit gap on a mismatch.

For the three-GPU baseline, pass `--devices 0 1 2` to preflight and generation, and set `CUDA_VISIBLE_DEVICES=0,1,2` and `NANOPAF_NVLINK_TEST=3` for checks 2 and 3.

## Generate text

```bash
python examples/generate.py "$MODEL" --devices 0 1 2 3 \
  --prompt 'The capital of France is' \
  --prompt 'The capital of Japan is' \
  --max-tokens 16
```

One prompt streams text as tokens arrive. Multiple prompts print results in input order with each request's assigned worker. To isolate attention issues, pass `--attention torch`. CUDA IPC and the persistent F kernel remain active.

### Scheduling and kernel options

The defaults keep the reference prefill and batch admission behavior. Test each option independently before combining them.

| Flag | Engine option | Effect |
| --- | --- | --- |
| `--continuous` | `continuous=True` | Decode ready sequences while P is still running. Release completed sequences' pages immediately and refill from pending inputs in FIFO order. |
| `--min-decode-rows 24` | `min_decode_rows=24` | With continuous scheduling, group new arrivals while more local prompts are outstanding. Existing decodes keep running and the final short group always starts. Default 1. |
| `--merge` | `merge=True` | Combine two ready F calls only when their layer matches and the total is at most 128 rows. F never waits for a match. |
| `--prefill-moe triton` | `prefill_moe="triton"` | Keep P's expert grouping on the GPU and run grouped projections with fused gate/up and SwiGLU. The shared expert still uses PyTorch. |
| `--microbatch 24` | `microbatch=24` | Allow two independent 24-row microbatches on each A for 96 equal-length inputs across two workers. |
| `--stats` | `engine.last_stats` | Report the F counters after the call drains. |

A defers each FFN wait until the result is needed for the next layer. As long as the active requests stay the same, A reuses the page table and sampled IDs on device, advances positions and lengths, and recomputes the physical write slots. A membership change rebuilds the metadata.

F tracks up to 96 row groups in three 32-bit words. A CTA can check these words for ready down projections without scanning every group. Each ready group has a separate 16-bit work mask. A successful atomic claim grants one CTA exclusive ownership of one down tile. The [host tests](tests/host/) exercise the same request planner and tile allocation code using C++17 and C++20 respectively. GPU synchronization still requires the hardware tests above.

### Python API

Run this example as a Python script. The main guard prevents spawned workers from starting another engine.

```python
from nanopaf import LLMEngine, SamplingParams

if __name__ == "__main__":
    params = SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True)
    with LLMEngine("/models/Qwen1.5-MoE-A2.7B", pages=128, microbatch=48) as engine:
        for index, token in engine.stream([list(range(128))], params):
            print(index, token)

        outputs = engine.generate([[100, 101], [200, 201, 202]], params)
        print(outputs)
        print(engine.last_assignment)  # Input index to attention worker
        print(engine.last_stats)
```

`stream` yields pairs of input index and generated token ID. `generate` returns the generated IDs grouped by input, excluding prompt tokens. The engine accepts one call at a time. Consume each stream fully before reusing the engine. Closing a stream early shuts down the engine to prevent stale replies from reaching a later call.

### Trace a 128-token prompt through the second generated token

1. The engine sends `RESERVE` to the assigned A. It reserves enough pages for `prompt_length + max_tokens - 1` positions. P receives the prompt and the destination page IDs.
2. P computes causal attention from local Q, K, and V. Each layer writes rotated keys and unmodified values through the IPC mapping. The 128 positions occupy 24 MiB in total. Reading the first sampled token on the host completes earlier KV writes on the same CUDA stream.
3. P sends `FIRST(y1)` to the engine and `KV_READY` to A. The engine forwards `SEED(y1)`. A acknowledges the cache with `KV_ACK` and accepts the seed and cache notification in either order. The cache still contains 128 positions.
4. A processes `y1` at position 128. On physical page 9, the write slot is `9 * 256 + 128 = 2432`. A appends KV once and runs attention with a context length of 129.
5. At each layer, A retains the residual and sends normalized activations, INT32 expert IDs, and BF16 routing probabilities to F. F combines the routed and shared outputs and writes directly into A's output slot. A adds the residual once.
6. After layer 24, A samples `y2`. The sequence now has 130 tokens and 129 cached positions because `y2` has yet to run through attention.

## Benchmark and profile

Use the same prompts and token counts when comparing layouts. This example measures a fixed burst of 96 requests, with one warmup and three measured runs per configuration. Run the hardware checks first.

```bash
args=(--model "$MODEL" --devices 0 1 2 3 --batch-size 96 --prompt-len 128
      --max-tokens 16 --microbatch 24 --warmup 1 --repeat 3 --seed 42)
python -m benchmarks.bench_inference "${args[@]}" --json .benchmarks/baseline.json
python -m benchmarks.bench_inference "${args[@]}" --merge --continuous --min-decode-rows 24 --prefill-moe triton \
  --json .benchmarks/optimized.json
python -m benchmarks.compare .benchmarks/baseline.json .benchmarks/optimized.json
```

The [benchmark](benchmarks/bench_inference.py) generates deterministic token IDs and uses greedy sampling with EOS ignored. It records input and output digests, per-worker assignments, versions, generated tokens/s, and p50/p95/p99 for time to first token, inter-token latency, and time per output token. These are parent-observed times. Throughput includes stream draining and a final counter snapshot. Model startup and warmup are excluded. The [comparison tool](benchmarks/compare.py) checks workload identity and F counters, prints a summary, and exits with an error if greedy output IDs differ.

F counts incoming microbatch calls (`moe_calls`), combined pairs (`merged_pairs`), processed token rows across layers (`total_rows`) and executed plans (`batches`). Expect `batches = moe_calls - merged_pairs`. With this 24-layer model, 96 requests generating 16 tokens each account for `96 × 15 × 24 = 34,560` F rows. The first generated token comes from P. Counter snapshots use one control packet after each generation call.

To separate scheduling effects, compare the same workload with `--continuous --min-decode-rows 1` and `--continuous --min-decode-rows 24`. Compare TTFT, inter-token gaps, and F calls together. A small threshold can start decode early but issue many small expert batches. A larger threshold may delay the second token. The best setting depends on prompt lengths and throughput on P.

Add `--nvtx` to mark benchmark runs, P attention and MoE, and A attention, submission and result waits for a CUDA profiler. Host ranges describe work submission. Inspect the GPU timeline for overlap. Use `python -m benchmarks.bench_inference --backend cpu --batch-size 8 --prompt-len 16 --max-tokens 4 --merge --continuous` to check the reporting pipeline without CUDA.

## Code guide

| Files | What to look for |
| --- | --- |
| [llm_engine.py](nanopaf/engine/llm_engine.py), [scheduler.py](nanopaf/engine/scheduler.py) | Admission, worker queues, timeouts, and lifecycle |
| [bootstrap.py](nanopaf/workers/bootstrap.py), [forward.py](nanopaf/workers/forward.py) | IPC handle exchange, prefill, and decode microbatches |
| [qwen2_moe.py](nanopaf/models/qwen2_moe.py), [loader.py](nanopaf/models/loader.py) | Weight partitioning, shard loading, and reference math |
| [grouped_moe.py](nanopaf/layers/grouped_moe.py), [request_scheduler.cuh](csrc/scheduler/request_scheduler.cuh) | GPU routing on P and opportunistic request merging on F |
| [attention.py](nanopaf/layers/attention.py), [store_kvcache.py](nanopaf/layers/store_kvcache.py) | Paged attention and Triton KV writes |
| [af.py](nanopaf/communication/af.py), [runtime.cu](csrc/runtime.cu) | Slot tickets, IPC buffers, submission, waits, and residuals |
| [protocol.cuh](csrc/protocol.cuh), [persistent.cu](csrc/moe/persistent.cu) | Packet layout, cooperative grid, generation counters, and shutdown |
| [tile_scheduler.cuh](csrc/scheduler/tile_scheduler.cuh), [tiles.cuh](csrc/moe/tiles.cuh) | Expert grouping, tile readiness, BF16 WMMA, and output reduction |

## Current limits

- P processes whole prompts. Continuous scheduling operates within one submitted call. Requests cannot be added from a second caller. Chunked prefill, prefix caching, and multi-node execution remain open work.
- Each A can have two microbatches in flight, each with at most 128 rows. F schedules them on the GPU without per-layer host commands. Merge frequency depends on arrival timing. Starting decode earlier can produce smaller batches.
- The default Torch prefill path reads routing counts on the host once per layer. Python launches the attention operations on A.
- The WMMA kernel has yet to be tuned. Grid synchronization can be expensive for small batches. Measure latency, throughput, and bandwidth on the target hardware.

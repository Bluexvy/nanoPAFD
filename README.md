# nanoPAF

nanoPAF is a single-node inference engine for studying **prefill, decode attention, and mixture-of-experts (MoE) execution on separate GPUs**. Two attention workers can decode at different layers while sharing one persistent MoE kernel over NVLink.

The default **1P2A1F** configuration uses four GPUs. Pass three device IDs to run **1P1A1F** as a baseline. Both layouts use one process per GPU with tensor and expert parallelism set to 1.

**Validation status.** The three-worker and four-worker CPU paths have passed numerical tests. CUDA 12.6 builds the portable SM80/SM90 kernels and the Hopper SM90a kernel. Physical NVLink transfers, GPU numerical accuracy, full-checkpoint generation, and performance still need hardware validation.

See the [roadmap](ROADMAP.md) for the H200 validation plan and proposed work on multi-token verification, KV rollback and speculative decoding under shared F load.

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
| P | 0 | Process uncached prompt chunks, write KV into the assigned A's cache, and sample once at the end | 26.67 GiB |
| A0 | 1 | Run decode attention, route tokens, add residuals, and sample subsequent tokens | 1.92 GiB |
| A1 | 2 | Run the same decode loop independently with its own KV pool and output slots | 1.92 GiB |
| F | 3 | Execute routed and shared experts for both A workers in one persistent CUDA grid | 24.75 GiB |

The GPU backend targets [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B). Its [model configuration](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/main/config.json) has 24 layers, a hidden size of 2,048, and 16 KV heads. Each layer routes a token to four of 60 experts and applies a separate sigmoid gate to the shared expert. The router computes the softmax in FP32 over all 60 experts and preserves the original probabilities of the top four.

Each A owns a paged KV cache. A 256-token page holds keys and values across all 24 layers and occupies 48 MiB. The default `--pages 128` reserves **6 GiB per A**. Allow additional memory for activations, CUDA contexts, and temporary buffers.

### How two attention workers share F

1. The engine assigns physical page numbers within each A's pool. It considers free capacity, prefix hits and decoder load. A request stays on the selected A for its lifetime.
2. P alternates between decoders and packs chunks for the same KV pool into one forward pass. A short request can finish prefill while a longer prompt still has work left.
3. The parent schedules at most one outstanding decode step per A. It grows, reclaims or reassigns pages between steps, with no cross-decoder barrier. Shared pages stay pinned until the last reader retires.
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

**Rebuild the native library for 0.5.0 before enabling CUDA Graphs.** The wire layout remains ABI v3. Graph replay requires two new native entry points for relative slot tickets. Adjust `CMAKE_CUDA_ARCHITECTURES` for your hardware. The source checkout uses `build/libnanopaf.so` by default. Set `NANOPAF_LIBRARY` to select a different build. Keep `CUDA_LAUNCH_BLOCKING` unset for the persistent kernel.

The Python bindings use `ctypes` and check the ABI version and buffer sizes at startup. Zero-copy KV views depend on the private PyTorch API `torch._C._construct_storage_from_data_pointer`. The topology check maps visible CUDA ordinals to PCI addresses before reading the NVLink matrix from `nvidia-smi`.

### Choose the F kernel

With NVCC 12.1 or later, a fresh build targeting `90` or `80;90` includes a separate `sm_90a` kernel for H100/H200. Use `-DNANOPAF_HOPPER=ON` to enable it in an existing build directory or `OFF` for a WMMA-only build. Keep the ordinary CUDA architecture list for the rest of the library. F passes 96 tensor maps as [large kernel parameters](https://developer.nvidia.com/blog/cuda-12-1-supports-large-kernel-parameters/), which require an R530 or newer driver compatible with the installed CUDA toolkit.

| `NANOPAF_F_KERNEL` | F worker behavior |
| --- | --- |
| `auto` (default) | Use Hopper on compute capability 9.0 when built, otherwise use WMMA. |
| `wmma` | Force the existing BF16 WMMA implementation. |
| `hopper` | Require the SM90a implementation. Fail preflight on incompatible hardware or a missing build. |

Preflight prints the selected kernel. A failed Hopper launch propagates the error. Both backends use the same IPC packets, 5,384 KiB global workspace and request scheduler.

For each Hopper CTA, warps 4–7 gather activations and one lane issues two TMA weight loads per K step. Warps 0–3 form a single WGMMA consumer group. The two shared-memory stages each hold 16 KiB of weights and up to 6 KiB of activations. The CTA uses 45 KiB including barriers and padding. Each stage becomes readable when both the activation gather and TMA transfers finish. The consumer releases it after WGMMA completes.

The kernel computes `Yᵀ = W Xᵀ` with 64 output channels along the fixed M axis. The N axis covers 8, 16, 32 or 48 tokens. Routed groups retain a 16-row limit. The shared expert processes up to 48 rows per group, so 48 tokens require one shared group on Hopper and three on WMMA. The epilogue writes token-major results directly, including the original top-k slot order for routed outputs.

## Validate on GPU

After installing the dependencies above, use the [validation script](scripts/validate.sh) on the target server. It builds for SM90 by default, checks dependencies, pairwise NVLink, available memory and optional checkpoint headers, then runs single-GPU and multi-GPU tests. A skipped required hardware test fails the stage.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
MODEL=/models/Qwen1.5-MoE-A2.7B
bash scripts/validate.sh 4 "$MODEL"
```

Omit the path to exercise communication and kernels without model files. Use `bash scripts/validate.sh 3` for three GPUs or `bash scripts/validate.sh cpu` for the CPU suite. Set `CUDA_ARCHS` to override the build target. Preflight reports lower bounds on memory usage. Real execution also needs memory for activations and the runtime.

On SM90, the single-GPU loopback in automatic mode forces both implementations in separate processes and checks each against the same seeded PyTorch reference. This includes 17 + 31 and 48 + 48 merges, distinct layer weights, and partial tiles. Select `NANOPAF_F_KERNEL=wmma` to validate a deliberately WMMA-only build. The remaining tests use the selected backend.

### Run individual stages

The first two checks use random weights. Set `MODEL` to a local Hugging Face directory containing `config.json` and either `model.safetensors` or the original shards with `model.safetensors.index.json`. Text generation also requires the tokenizer files. The repository does not include model weights.

```bash
# 1. Compare the persistent MoE kernel against PyTorch on one GPU.
NANOPAF_GPU_TEST=1 python -m pytest -q tests/test_persistent.py tests/test_grouped_moe.py::test_grouped_cuda_graph

# 2. Exercise both KV pools, four slots, staggered shutdown, and attention.
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NANOPAF_NVLINK_TEST=4
python -m pytest -q -rs tests/test_nvlink.py tests/test_attention.py

# 3. Compare the first four greedy tokens for 128-, 256- and 258-token prompts.
MODEL=/models/Qwen1.5-MoE-A2.7B
NANOPAF_CHECKPOINT="$MODEL" python -m pytest -q tests/test_checkpoint.py
NANOPAF_CHECKPOINT="$MODEL" NANOPAF_OPTIMIZED=1 python -m pytest -q tests/test_checkpoint.py
```

The optimized checkpoint run uses 128-token chunks, then extends the 256-token prompt by two tokens. It checks page growth, reuse of the full page and at least two decode graph replays in the second call. The test shuts down the workers before recomputing each step with the full model on GPU 0. Nearly tied logits can change the greedy choice in BF16. The test reports the logit gap on a mismatch.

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

In 0.5.0, packed prefill, dynamic KV growth, prefix caching and continuous batching are enabled by default. For fixed-wave admission with full decode reservations use `--no-dynamic-kv --no-continuous --no-prefix-cache`. The P batch budget always applies.

| Flag | Engine option | Effect |
| --- | --- | --- |
| `--chunk-size 512` | `chunk_size=512` | Limit each request to 512 uncached tokens per P turn. Zero removes this per-request cap. |
| `--max-num-batched-tokens 2048` | `max_num_batched_tokens=2048` | Bound total tokens in each P forward and the number of rows in each A step. |
| `--max-num-seqs 256` | `max_num_seqs=256` | Limit admitted rows per decoder and sequences per packed P batch. Each A also respects the two-microbatch limit. |
| `--dynamic-kv` | `dynamic_kv=True` | Start with prompt pages and append decode pages on demand. `--no-dynamic-kv` reserves through the last possible decode input. |
| `--cuda-graph` | `cuda_graph=True` | Opt into graph replay on A. Requires NVLink, FlashAttention and the rebuilt native library. |
| `--prefix-cache` | `prefix_cache=True` | Reuse full 256-token prompt pages within and across calls on the same engine. Disable with `--no-prefix-cache`. |
| `--continuous` | `continuous=True` | Decode ready sequences while P is still running. Release completed sequences' references and refill from pending inputs in FIFO order. Disable with `--no-continuous`. |
| `--min-decode-rows 24` | `min_decode_rows=24` | With continuous scheduling, group new arrivals while more local prompts are outstanding. Existing decodes keep running and the final short group always starts. Default 1. |
| `--merge` | `merge=True` | Combine two ready F calls only when their layer matches and the total is at most 128 rows. F never waits for a match. |
| `--prefill-moe triton` | `prefill_moe="triton"` | Keep P's expert grouping on the GPU and run grouped projections with fused gate/up and SwiGLU. The shared expert still uses PyTorch. |
| `--microbatch 24` | `microbatch=24` | Allow two independent 24-row microbatches on each A for 96 equal-length inputs across two workers. |
| `--stats` | `engine.last_stats` | Report prompt tokens, reused tokens, computed tokens, chunks and F counters after the call drains. |

### How chunking and prefix sharing interact

For two 600-token prompts sharing their first 512 tokens on a single A, the first request computes 512 + 88 positions with the default chunk size. The second pins the same first two pages and computes its own 88-token suffix. Together they use 688 prefill positions on a cold cache and 176 on a warm cache. Each A has its own index. If requests land on different decoders, each needs its own copy.

- P uses absolute RoPE positions and a causal mask aligned to the end of the KV history. After the first chunk, attention reads preceding pages through the NVLink mapping. Only the final chunk computes logits and samples.
- A cache key combines the parent page and all 256 token IDs in the page. Concurrent matches wait for the producer's final `PREFILLED` row, which follows completion of all its KV writes. Partial pages and decode tails are private. A prompt ending exactly on a page boundary replays the last page to obtain logits.
- Shared pages count once toward occupied capacity. Free pages are used first, followed by least-recently-used unpinned pages. No extra KV pool is allocated for reuse.
- Placement favors the longest match among eligible workers in the same microbatch tier. A worker with an open first microbatch takes priority over filling another worker's second microbatch.

### Packed prefill and KV pressure

P takes at most one chunk per request in a turn. For example, three cold prompts of 128, 256 and 128 tokens fit in one 512-token budget. Their projections and MoE computations run together. FlashAttention uses separate cumulative query and key lengths to isolate the sequences. On a mixed batch with earlier KV, it also receives a block table. The Torch reference applies each sequence's own attention mask. Unfinished requests rotate to the back of the queue.

The KV pool itself has a fixed size. A 128-token prompt allowing 2,048 new tokens initially pins one page and can grow to nine. The maximum length of a single request must still fit on one A. At a page boundary, runnable neighbors get a chance to finish before preemption. If every row is blocked and P has completed its writes, the engine parks the newest request on that A and releases its references until the oldest can grow.

After the survivors drain, parked requests resume on their original A. P reconstructs KV from uncached prompt tokens and all generated tokens except the latest. That last token remains the pending decode input. Recompute never resamples or re-emits previous output. Only token IDs are saved on the host.

### Decode and CUDA Graphs

A defers each FFN wait until the result is needed for the next layer. Eager execution reuses device page tables and sampled IDs while membership, page assignments and lengths advance as expected. New pages, restarts and membership changes refresh metadata.

With `--cuda-graph`, each A uses the first real decode step of a row count for warmup. The next step captures and replays embedding, attention, routing, native A–F submissions and waits, residual additions and logits. Sampling stays outside the graph. Each replay refreshes IDs, lengths and physical page numbers. Device kernels derive ping/pong slots and generations from the current call count so intervening control packets cannot cause stale waits. Each A retains up to four exact row counts. Capture and recapture incur overhead, so check the replay counter alongside latency.

F tracks up to 96 row groups in three 32-bit words. Each ready group has a 16-bit work mask. A successful atomic claim grants one CTA exclusive ownership of one down tile. Once all gate/up tiles have been issued, idle CTA leaders keep polling for late down tiles. Each group stays pending until a CTA claims its last down tile. A grid barrier ensures all down projections have finished before the combine step.

The [host tests](tests/host/) exercise the same request planner and tile allocation code using C++17 and C++20 respectively. They delay the final gate/up tile of a group to verify that other CTAs can share the remaining work. GPU synchronization still requires the hardware tests above.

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

`stream` yields pairs of input index and generated token ID. `generate` returns the generated IDs grouped by input, excluding prompt tokens. Consume each stream fully before reusing the engine. Closing a stream early shuts down the engine to prevent stale replies from reaching a later call.

For online arrivals, use `add_request` and `step` from one controller. This example submits a second prompt after receiving the first token. Requests can have different temperatures, EOS policies and generation limits.

```python
from nanopaf import LLMEngine, SamplingParams

if __name__ == "__main__":
    prefix = list(range(128)) * 4
    with LLMEngine(backend="cpu", pages=8) as engine:
        first = engine.add_request(prefix + [5], SamplingParams(max_tokens=8))
        print(engine.step())
        second = engine.add_request(prefix + [9], SamplingParams(max_tokens=3))
        print("Cancellation accepted", engine.cancel_request(first))
        while not engine.is_finished():
            for request_id, token in engine.step():
                print(request_id, token)
        print(engine.last_stats)
```

`step()` processes pending admissions and returns a list of `(request_id, token_id)` pairs when an event produces tokens. It can return an empty list when the last request retires. Drain until `is_finished()` before calling `generate` or `stream`. Online IDs increase across calls. During an online session, `last_assignment` retains active placements and up to one full wave of recently retired IDs.

`cancel_request(id)` returns true once for an active or queued online request and suppresses subsequent tokens immediately. A cancelled prefix writer stays active while other requests need its pages. When its last reader leaves, the engine removes any cancelled writers that are still waiting along the dependency chain and asks P to stop any work already dispatched for them. In-flight pages stay pinned until the worker acknowledges cancellation or reports completion. Keep calling `step()` until the remaining work drains.

### Trace a 128-token prompt through the second generated token

1. On a cold cache the engine assigns one page on the selected A and sends P the prompt and physical page ID. Other requests for that A may share the forward pass.
2. P computes causal attention from local Q, K, and V. Each layer writes rotated keys and unmodified values through the IPC mapping. The 128 positions occupy 24 MiB in total. Reading the first sampled token on the host completes earlier KV writes on the same CUDA stream.
3. P returns a final `PREFILLED` row with `y1`. The engine publishes any complete prefix pages and sends A a `DECODE` batch with the sampled ID, length and page table. The cache still contains 128 positions.
4. A processes `y1` at position 128. On physical page 9, the write slot is `9 * 256 + 128 = 2432`. A appends KV once and runs attention with a context length of 129.
5. At each layer, A retains the residual and sends normalized activations, INT32 expert IDs, and BF16 routing probabilities to F. F combines the routed and shared outputs and writes directly into A's output slot. A adds the residual once.
6. After layer 24, A samples `y2`. The sequence now has 130 tokens and 129 cached positions because `y2` has yet to run through attention.

## Benchmark and profile

Use the same prompts and token counts when comparing layouts. This example measures a fixed burst of 96 requests, with one warmup and three measured runs per configuration. Run the hardware checks first.

```bash
args=(--model "$MODEL" --devices 0 1 2 3 --batch-size 96 --prompt-len 128
      --max-tokens 16 --microbatch 24 --warmup 1 --repeat 3 --seed 42)
python -m benchmarks.bench_inference "${args[@]}" --no-continuous --no-prefix-cache --chunk-size 0 \
  --json .benchmarks/baseline.json
python -m benchmarks.bench_inference "${args[@]}" --merge --continuous --min-decode-rows 24 --prefill-moe triton \
  --json .benchmarks/optimized.json
python -m benchmarks.compare .benchmarks/baseline.json .benchmarks/optimized.json
```

The [benchmark](benchmarks/bench_inference.py) generates deterministic token IDs and uses greedy sampling with EOS ignored. It records input and output digests, per-worker assignments, versions, generated tokens/s, and p50/p95/p99 for time to first token, inter-token latency, and time per output token. These are parent-observed times. Throughput includes stream draining and a final counter snapshot. Model startup and warmup are excluded. The [comparison tool](benchmarks/compare.py) checks workload identity, prefill accounting and F counters, prints a summary, and exits with an error if greedy output IDs differ.

Use a longer prompt to exercise cache reuse. Every run reuses the same token IDs. With zero warmups and two repeats the first run starts cold and the second can reuse cached pages. Inspect each run's `engine_stats` separately. The comparison table pools both runs.

```bash
args=(--backend cpu --batch-size 8 --prompt-len 600 --shared-prefix 512
      --max-tokens 4 --microbatch 2 --pages 6 --warmup 0 --repeat 2)
python -m benchmarks.bench_inference "${args[@]}" --no-continuous --no-prefix-cache --chunk-size 0 \
  --json .benchmarks/plain.json
python -m benchmarks.bench_inference "${args[@]}" --chunk-size 128 --json .benchmarks/shared.json
python -m benchmarks.compare .benchmarks/plain.json .benchmarks/shared.json
```

For complete requests, `prompt_tokens = cached_tokens + prefill_tokens`. A partial cancellation can leave an unprocessed suffix. `prefill_chunks` counts original request slices, while `prefill_batches` counts packed turns including recomputation. `max_prefill_batch_tokens` records the largest turn. The engine separately reports `page_growths`, `peak_pages` (maximum pinned pages on any one A), `preemptions`, `recompute_tokens`, `cancelled` and `graph_replays`.

To force a page shortage, run three 255-token prompts on one A with three pages. Compare the output IDs and F rows against full reservation.

```bash
args=(--backend cpu --devices 0 1 2 --batch-size 3 --prompt-len 255 --max-tokens 4
      --max-num-batched-tokens 512 --max-num-seqs 3 --pages 3 --no-prefix-cache --warmup 0 --repeat 1)
python -m benchmarks.bench_inference "${args[@]}" --no-dynamic-kv --json .benchmarks/fixed.json
python -m benchmarks.bench_inference "${args[@]}" --json .benchmarks/pressure.json
python -m benchmarks.compare .benchmarks/fixed.json .benchmarks/pressure.json
```

F counts incoming microbatch calls (`moe_calls`), combined pairs (`merged_pairs`), processed token rows across layers (`total_rows`) and executed plans (`batches`). Expect `batches = moe_calls - merged_pairs`. With this 24-layer model, 96 requests generating 16 tokens each account for `96 × 15 × 24 = 34,560` F rows. The first generated token comes from P. Counter snapshots use one control packet after each generation call.

To separate scheduling effects, compare the same workload with `--continuous --min-decode-rows 1` and `--continuous --min-decode-rows 24`. Compare TTFT, inter-token gaps, and F calls together. A small threshold can start decode early but issue many small expert batches. A larger threshold may delay the second token. The best setting depends on prompt lengths and throughput on P.

Add `--nvtx` to mark benchmark runs, P attention and MoE, and A attention, submission and result waits for a CUDA profiler. Host ranges describe work submission. Inspect the GPU timeline for overlap. Use `python -m benchmarks.bench_inference --backend cpu --batch-size 8 --prompt-len 16 --max-tokens 4 --merge --continuous` to check the reporting pipeline without CUDA.

### Compare F kernels on H100 or H200

After GPU validation, keep all workload and scheduling options fixed and change only the F backend. The JSON report records the actual selection in `environment.f_kernel`. These measurements cover the full engine. Use GPU profiling to isolate the F kernel.

```bash
for kernel in wmma hopper; do
  NANOPAF_F_KERNEL="$kernel" python -m benchmarks.bench_inference \
    --model "$MODEL" --devices 0 1 2 3 --batch-size 96 --microbatch 48 \
    --prompt-len 128 --max-tokens 16 --warmup 1 --repeat 3 --seed 42 \
    --no-prefix-cache --merge --json ".benchmarks/f-$kernel.json"
done
python -m benchmarks.compare .benchmarks/f-wmma.json .benchmarks/f-hopper.json
```

## Code guide

| Files | What to look for |
| --- | --- |
| [llm_engine.py](nanopaf/engine/llm_engine.py), [scheduler.py](nanopaf/engine/scheduler.py) | Admission, worker queues, timeouts, and lifecycle |
| [prefix_cache.py](nanopaf/engine/prefix_cache.py), [prefill_worker.py](nanopaf/workers/prefill_worker.py) | Prefix indexing, page references, eviction and chunk rotation |
| [batched_prefill.py](nanopaf/workers/batched_prefill.py), [forward.py](nanopaf/workers/forward.py) | Packed prefill, ragged attention, graph capture and replay |
| [bootstrap.py](nanopaf/workers/bootstrap.py), [forward.py](nanopaf/workers/forward.py) | IPC handle exchange, prefill, and decode microbatches |
| [qwen2_moe.py](nanopaf/models/qwen2_moe.py), [loader.py](nanopaf/models/loader.py) | Weight partitioning, shard loading, and reference math |
| [grouped_moe.py](nanopaf/layers/grouped_moe.py), [request_scheduler.cuh](csrc/scheduler/request_scheduler.cuh) | GPU routing on P and opportunistic request merging on F |
| [attention.py](nanopaf/layers/attention.py), [store_kvcache.py](nanopaf/layers/store_kvcache.py) | Paged attention and Triton KV writes |
| [af.py](nanopaf/communication/af.py), [runtime.cu](csrc/runtime.cu) | Slot tickets, IPC buffers, submission, waits, and residuals |
| [protocol.cuh](csrc/protocol.cuh), [persistent.cu](csrc/moe/persistent.cu), [service.cuh](csrc/moe/service.cuh) | Packet layout, F kernel selection, cooperative grid and shutdown |
| [tile_scheduler.cuh](csrc/scheduler/tile_scheduler.cuh), [tiles.cuh](csrc/moe/tiles.cuh) | Expert grouping, tile readiness, BF16 WMMA, and output reduction |
| [hopper/](csrc/moe/hopper/) | Tensor maps, TMA pipeline, warp specialization, transposed BF16 WGMMA and epilogue |

## Current limits

- P packs chunks targeting a single A at a time. Cache reuse is local to each A and each engine lifetime. Continuation chunks incur remote KV reads. Multi-node transport is outside this implementation.
- Online admission uses a single controller. The engine does not provide a concurrent HTTP server or thread-safe access from multiple callers.
- Each A can have two microbatches in flight, each with at most 128 rows. F schedules them on the GPU without per-layer host commands. Merge frequency depends on arrival timing. Starting decode earlier can produce smaller batches.
- The Torch prefill path reads routing counts on the host once per layer. The parent exchanges control messages with each A once per decode step. Measure that overhead on the target host.
- The Hopper and WMMA kernels need measurements on the target GPU. Larger shared groups reduce repeated weight loads but expose fewer parallel down tiles. Check latency and throughput across batch sizes and routing distributions.

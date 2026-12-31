# nanoPAF roadmap

**When can two independent attention workers share one MoE GPU and still improve the time users wait for tokens?** Keep 1P2A1F as the primary layout and 1P1A1F as the control. Measure the time saved by batching experts against the extra time spent on KV transfers, A–F communication and F queues.

The [current engine](README.md#architecture) has packed prefill, per-A paged KV, continuous decode, two slots per A and opportunistic same-layer merging on F. The [Hopper backend](csrc/moe/hopper/) adds TMA, warp-specialized WGMMA and a transposed GEMM for small token counts. Both WMMA and Hopper build locally. GPU numerical accuracy, multi-GPU behavior and performance still need hardware validation. **All speculative decoding work below is proposed.**

## P0 · Establish the hardware baseline

Start on four NVLink-connected H200s or H100s with the Qwen1.5-MoE-A2.7B checkpoint. Record the commit, checkpoint revision, GPU topology, driver, toolkit, PyTorch version and selected F kernel with each run.

1. Follow [GPU validation](README.md#validate-on-gpu). Check each F implementation against PyTorch, including partial tiles and merges of 17 + 31 and 48 + 48 rows. Check 1P1A1F and 1P2A1F with real KV transfers, independent shutdown and CUDA Graph replay. Compare generated IDs against full-model recomputation. Investigate skipped hardware checks or mismatches before timing.
2. Run the [paired kernel benchmark](README.md#compare-f-kernels-on-h100-or-h200). Keep prompts, seed, output length and scheduling fixed. Compare output digests and F counters first. Save both JSON reports. For 96 requests and 16 output tokens, P produces the first token and F handles `96 × 15 × 24 = 34,560` rows.
3. Change one factor at a time. Sweep A microbatch size (8, 16, 24, 32, 48), merge off/on, then one versus two A workers. Report total and per-GPU output tokens/s, TTFT, ITL and TPOT percentiles. Include F calls, merged pairs, executed plans and rows per plan. Check `batches = moe_calls - merged_pairs`. The two layouts use different GPU counts.

Use Nsight Systems with `--nvtx` to locate gaps between P completion, A submission, F service and A resumption. Use Nsight Compute on an isolated F workload to check memory traffic, barrier stalls and Tensor Core use. With 48 rows, Hopper can form one shared-expert group instead of three. Check whether fewer weight loads offset the loss of parallel down-projection tiles.

**Decision.** Keep WMMA available for rollback. Publish the workload and latency distribution with any speedup. If the bottleneck is outside F, profile remote KV reads on P, A scheduling gaps and transfer overlap before changing more GEMM code.

## P1 · Verify multiple tokens safely

Start with a deterministic n-gram drafter on A. This exercises the target verification path without training another model. Keep ordinary greedy decode as the reference and fallback.

- In the [scheduler](nanopaf/engine/scheduler.py), reserve temporary KV space for each pending input and its draft. In the [attention worker](nanopaf/workers/attention_worker.py), pack variable-length queries with causal masks and positions isolated by request. Send ordinary routed rows through the existing A–F protocol.
- Accept the longest matching draft prefix. Emit a target correction at the first mismatch or a target bonus token after a full match, subject to EOS and output limits. Return multiple tokens per step through the [engine](nanopaf/engine/llm_engine.py).
- Commit only the KV positions needed for the next step. Keep speculative pages out of the [shared prefix cache](nanopaf/engine/prefix_cache.py). Do not release pages until outstanding writes finish. Restore draft state on rejection or cancellation.

**Example.** Begin with 128 cached positions and pending token `y1`. Verify `[y1, d1, d2, d3]`. If the first two drafts match and the third fails, emit `[d1, d2, c3]`. Keep 131 cached positions through `d2`. The correction `c3` becomes the next pending input and overwrites the rejected position.

**Acceptance tests.** Match ordinary greedy output token for token for no, partial and full acceptance. Cover page crossings, shared prefixes, early EOS, cancellation, memory pressure and two As at different layers. Keep random sampling disabled for this path until probability-correct acceptance and residual sampling are tested.

## P1 · Budget verification rows

Charge one row for the pending token and one per draft token. Try a separate budget of 64 rows per A for 24 active requests per worker.

| Requests per A | Drafts each | Target rows per A |
| ---: | ---: | ---: |
| 4 | 3 | 16 |
| 8 | 2 | 24 |
| 12 | 1 | 24 |
| **24** | | **64** |

Two ready packets at the same layer could fill the current 128-row F plan. With top-4 routing this means 512 routed assignments across 60 experts. Actual per-expert counts depend on routing. Keep either A free to proceed alone. Compare no speculation, fixed draft length and an adaptive budget on identical input sequences.

## P2 · Test a learned drafter and F-aware scheduling

1. Add a replaceable drafter on each A. Evaluate a DSpark-style model only after obtaining or training weights compatible with the target. Account for feature transfers from P, memory for both draft copies, and feature rollback during verification. Keep the four-GPU layout.
2. Estimate how often each proposed prefix survives verification. Start with the acceptance history, then evaluate a confidence head. Increase draft length only if expected additional output justifies the measured draft and verification time.
3. Test whether recent F queue delay, expert skew, same-layer merge opportunities and available KV pages improve the decision. Reduce the budget under contention and return to ordinary decode when acceptance is poor. Measure the overhead of collecting these signals.

**Success criterion.** Improve committed output tokens per wall-clock second within a fixed tail-latency and memory budget. Count rejected work in elapsed time and exclude discarded drafts from output. Compare against tuned colocated and P/D baselines on the same GPU budget, model, precision and request trace before attributing gains to P/A/F separation.

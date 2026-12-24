"""Check arrival-based metrics with deterministic, interleaved token events."""
from dataclasses import dataclass
import json

import pytest

from benchmarks import bench_inference as bench
from benchmarks.compare import compare
from examples import generate
from nanopaf import ModelConfig, SamplingParams


@dataclass
class _Runtime:
    model: ModelConfig = ModelConfig.tiny()
    backend: str = "cpu"


class _Engine:
    runtime = _Runtime()

    def __init__(self):
        self.inputs = []
        self.last_stats = {}

    def stream(self, prompts, params):
        assert params.ignore_eos and params.temperature == 0
        self.inputs.append([list(row) for row in prompts])
        yield 0, 3
        yield 1, 4
        if params.max_tokens > 1:
            yield 1, 5
            yield 0, 6
            yield 0, 7
            yield 1, 8
        self.last_assignment = {1: "A1", 0: "A0"}
        self.last_stats.update(moe_calls=len(self.inputs))


def _run(scale=1, max_tokens=3):
    times = (0, 5, 9, 40) if max_tokens == 1 else (0, 5, 9, 13, 25, 37, 37, 40)
    clock = iter(t * scale * 1_000_000 for t in times).__next__
    return bench.measure(_Engine(), [[1], [2]], SamplingParams(max_tokens, ignore_eos=True), clock)


def test_metrics_measure_each_request_and_include_drain():
    report = _run().report()
    assert report["assignment"] == ["A0", "A1"]
    assert report["requests_per_worker"] == {"A0": 1, "A1": 1}
    assert report["generated_tokens_per_s"] == 150  # 6 tokens / 40ms including 3ms drain
    assert report["ttft_ms"]["p50"] == 7
    assert report["ttft_ms"]["p95"] == pytest.approx(8.8)
    # Gaps are [20, 12] on A0 and [4, 24] on A1. Per-request TPOTs are 16 and 14.
    assert report["itl_ms"]["count"] == 4
    assert report["itl_ms"]["p50"] == 16
    assert report["itl_ms"]["p95"] == pytest.approx(23.4)
    assert report["tpot_ms"]["count"] == 2
    assert report["tpot_ms"]["p50"] == 15
    assert report["tpot_ms"]["p99"] == pytest.approx(15.98)


def test_pooled_samples_and_ratio_of_totals():
    summary = bench.summarize([_run(), _run(scale=2)])
    assert summary["generated_tokens"] == 12
    assert summary["generated_tokens_per_s"] == 100  # 12 / 120ms
    assert summary["ttft_ms"]["p50"] == 9.5  # median of 5, 9, 10, 18
    assert summary["itl_ms"]["count"] == 8


def test_one_token_has_no_decode_latency():
    report = _run(max_tokens=1).report()
    for key in ("itl_ms", "tpot_ms"):
        assert report[key]["count"] == 0
        assert report[key]["p99"] is None
    json.dumps(report, allow_nan=False)


def test_warmup_excluded_fixed_workload_and_frozen_stats():
    engine = _Engine()
    args = bench.parse_args(["--batch-size", "2", "--prompt-len", "5", "--max-tokens", "3",
                             "--seed", "7", "--warmup", "1", "--repeat", "2"])
    report = bench.benchmark(engine, args)
    assert engine.inputs == [bench.make_prompts(2, 5, 128, 7)] * 3
    assert [r["engine_stats"]["moe_calls"] for r in report["runs"]] == [2, 3]
    assert report["summary"]["generated_tokens"] == 12
    assert len({r["output_sha256"] for r in report["runs"]}) == 1
    json.dumps(report, allow_nan=False)


def test_incomplete_stream_cannot_report_throughput():
    with pytest.raises(RuntimeError, match="expected 4"):
        _run(max_tokens=4)


def test_shared_prefix_generation_and_workload_metadata():
    assert bench.make_prompts(2, 5, 128, 7) == [[82, 38, 101, 12, 18], [24, 93, 14, 54, 9]]
    identical = bench.make_prompts(2, 5, 128, 7, shared_prefix=5)
    assert identical[0] == identical[1] and identical[0] is not identical[1]
    args = bench.parse_args(["--batch-size", "2", "--prompt-len", "5", "--max-tokens", "3",
                             "--seed", "7", "--warmup", "0", "--repeat", "1", "--shared-prefix", "3"])
    engine = _Engine()
    report = bench.benchmark(engine, args)
    assert engine.inputs == [[[82, 38, 101, 12, 18], [82, 38, 101, 24, 93]]]
    assert report["workload"]["shared_prefix"] == 3


@pytest.mark.parametrize("parse_args,base", [(bench.parse_args, []), (generate.parse_args, ["model"])])
def test_scheduling_flags(parse_args, base):
    args = parse_args(base)
    assert args.continuous and args.prefix_cache and args.chunk_size == 512
    assert args.dynamic_kv and not args.cuda_graph
    assert (args.max_num_batched_tokens, args.max_num_seqs) == (2048, 256)
    args = parse_args(base + ["--no-continuous", "--no-prefix-cache", "--chunk-size", "0",
                              "--no-dynamic-kv", "--max-num-batched-tokens", "77", "--max-num-seqs", "5"])
    assert not args.continuous and not args.prefix_cache and args.chunk_size == 0
    assert not args.dynamic_kv and (args.max_num_batched_tokens, args.max_num_seqs) == (77, 5)
    for flags in (["--chunk-size", "-1"], ["--no-continuous", "--min-decode-rows", "2"],
                  ["--max-num-batched-tokens", "0"], ["--max-num-seqs", "-1"]):
        with pytest.raises(SystemExit):
            parse_args(base + flags)


@pytest.mark.parametrize("parse_args,base", [(bench.parse_args, ["--model", "model"]),
                                              (generate.parse_args, ["model"])])
def test_cuda_graph_only_accepts_flash(parse_args, base):
    assert parse_args(base + ["--cuda-graph"]).cuda_graph
    with pytest.raises(SystemExit):
        parse_args(base + ["--cuda-graph", "--attention", "torch"])


@pytest.mark.parametrize("args", [["--repeat", "0"], ["--warmup", "-1"], ["--backend", "nvlink"],
                                  ["--cuda-graph"], ["--model", "model", "--backend", "cpu", "--cuda-graph"],
                                  ["--shared-prefix", "-1"], ["--prompt-len", "2", "--shared-prefix", "3"]])
def test_invalid_benchmark_args(args):
    with pytest.raises(SystemExit):
        bench.parse_args(args)


def test_compare_requires_identical_inputs_and_checks_counters():
    from copy import deepcopy
    engine = _Engine()
    args = bench.parse_args(["--batch-size", "2", "--prompt-len", "5", "--max-tokens", "3",
                             "--warmup", "0", "--repeat", "1"])
    report = bench.benchmark(engine, args)
    report["runtime"]["path"] = None
    report["runs"][0]["engine_stats"] = dict(total_rows=8, moe_calls=4, batches=3, merged_pairs=1)
    variant = deepcopy(report)
    reports = [("ref", report), ("opt", variant)]
    assert compare(reports)[1][-10:] == ["-"] * 7 + ["4.0", "1.0", "yes"]
    variant["runs"][0]["output_sha256"] = "different"
    assert compare(reports)[1][-1] == "NO"
    variant["runs"][0]["engine_stats"]["total_rows"] = 7
    with pytest.raises(ValueError, match="counters"):
        compare(reports)
    variant["workload"]["prompt_sha256"] = "different"
    with pytest.raises(ValueError, match="prompts"):
        compare(reports)


def test_compare_prefill_reuse_and_chunk_counts():
    args = bench.parse_args(["--batch-size", "2", "--prompt-len", "320", "--max-tokens", "3",
                             "--shared-prefix", "256", "--warmup", "0", "--repeat", "2"])
    report = bench.benchmark(_Engine(), args)
    report["runtime"].update(path=None, chunk_size=128, prefix_cache=True)
    for i, run in enumerate(report["runs"]):
        hits = 256 * (i + 1)
        run["engine_stats"] = dict(total_rows=8, moe_calls=4, batches=3, merged_pairs=1,
                                   prompt_tokens=640, cached_tokens=hits, prefill_tokens=640 - hits,
                                   prefill_chunks=4 - i * 2)
    assert compare([("run", report)])[0][-5:-3] == ["60.0%", "3.0"]
    stats = report["runs"][0]["engine_stats"]
    for field, value in (("prompt_tokens", 320), ("cached_tokens", -1), ("prefill_tokens", 128),
                         ("prefill_chunks", 2), ("prefill_chunks", None)):
        old = stats[field]
        stats[field] = value
        with pytest.raises(ValueError, match="prefill counters"):
            compare([("run", report)])
        stats[field] = old


def test_compare_scheduling_metrics_and_budget_limits():
    args = bench.parse_args(["--batch-size", "2", "--prompt-len", "256", "--max-tokens", "3",
                             "--warmup", "0", "--repeat", "2"])
    report = bench.benchmark(_Engine(), args)
    runtime = report["runtime"]
    runtime.update(path="model", backend="nvlink", attention="flash", chunk_size=0,
                   max_num_batched_tokens=192, max_num_seqs=2, dynamic_kv=True, cuda_graph=True)
    # The token budget still splits prompts with no per-request chunk cap.
    for i, run in enumerate(report["runs"]):
        run["engine_stats"] = dict(total_rows=8, moe_calls=4, batches=3, merged_pairs=1,
                                   prompt_tokens=512, cached_tokens=0, prefill_tokens=512,
                                   prefill_chunks=4, prefill_batches=3 + i,
                                   max_prefill_batch_tokens=192 - 16 * i,
                                   preemptions=i, recompute_tokens=100 * i,
                                   graph_replays=2 + i, cancelled=0)
    assert compare([("run", report)])[0][6:11] == ["3.5", "192", "0.5", "50.0", "2.5"]
    stats = report["runs"][1]["engine_stats"]
    for key, value in (("prefill_batches", 3), ("max_prefill_batch_tokens", 193),
                       ("recompute_tokens", -1), ("preemptions", 0), ("cancelled", 1),
                       ("graph_replays", 5), ("prefill_batches", None)):
        old = stats[key]
        stats[key] = value
        with pytest.raises(ValueError, match="scheduling counters"):
            compare([("run", report)])
        stats[key] = old
    for key in ("dynamic_kv", "cuda_graph"):
        runtime[key] = False
        with pytest.raises(ValueError, match="scheduling counters"):
            compare([("run", report)])
        runtime[key] = True

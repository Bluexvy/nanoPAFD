"""Check arrival-based metrics with deterministic, interleaved token events."""
from dataclasses import dataclass
import json

import pytest

from benchmarks import bench_inference as bench
from benchmarks.compare import compare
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


@pytest.mark.parametrize("args", [["--repeat", "0"], ["--warmup", "-1"], ["--backend", "nvlink"]])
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
    assert compare(reports)[1][-3:] == ["4.0", "1.0", "yes"]
    variant["runs"][0]["output_sha256"] = "different"
    assert compare(reports)[1][-1] == "NO"
    variant["runs"][0]["engine_stats"]["total_rows"] = 7
    with pytest.raises(ValueError, match="counters"):
        compare(reports)
    variant["workload"]["prompt_sha256"] = "different"
    with pytest.raises(ValueError, match="prompts"):
        compare(reports)

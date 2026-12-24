"""Time a simultaneous burst of requests using a single warm LLMEngine.

Run from the repository root with python -m benchmarks.bench_inference --help.
Timings are measured at the parent process as it consumes the token stream.
"""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
from random import Random
import re
from time import perf_counter_ns

import nanopaf
import torch

from nanopaf import LLMEngine, SamplingParams


METRICS = {
    "generated_tokens_per_s": "Total generated tokens / summed stream duration, including drain.",
    "ttft_ms": "First token arrival minus common batch submission, including queue time.",
    "itl_ms": "All gaps between consecutive arrivals within the same request.",
    "tpot_ms": "Per request (last arrival - first arrival) / (generated tokens - 1).",
    "percentiles": "Linear interpolation at (n - 1) * p on pooled samples across measured runs.",
    "scope": "Parent wall clock. No startup, prompt creation, warmup, reporting or shutdown.",
}


def make_prompts(batch_size, prompt_len, vocab_size, seed):
    rng = Random(seed)
    return [[rng.randrange(vocab_size) for _ in range(prompt_len)] for _ in range(batch_size)]


def _digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@dataclass
class Run:
    elapsed_ns: int
    arrivals_ns: list[list[int]]
    assignment: list[str]
    engine_stats: dict
    output_sha256: str

    def report(self):
        return {
            **summarize([self]),
            "assignment": self.assignment,  # indexed by request, independent of completion order
            "requests_per_worker": dict(Counter(self.assignment)),
            "engine_stats": self.engine_stats,
            "output_sha256": self.output_sha256,
        }


def measure(engine, prompts, params, clock=perf_counter_ns):
    arrivals = [[] for _ in prompts]
    outputs = [[] for _ in prompts]
    start = clock()
    for i, token in engine.stream(prompts, params):
        now = clock()
        if not 0 <= i < len(prompts):
            raise RuntimeError(f"unexpected request index {i}")
        arrivals[i].append(now - start)
        outputs[i].append(token)
    elapsed = clock() - start  # the generator has drained and published its final stats
    for i, row in enumerate(arrivals):
        if len(row) != params.max_tokens:
            raise RuntimeError(f"request {i} returned {len(row)} tokens, expected {params.max_tokens}")
    return Run(elapsed, arrivals, [engine.last_assignment[i] for i in range(len(prompts))],
               dict(engine.last_stats), _digest(outputs))


def _distribution_ms(values_ns):
    values = sorted(x / 1_000_000 for x in values_ns)
    n = len(values)
    if n == 0:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    result = {"count": n, "mean": sum(values) / n}
    for p in (50, 95, 99):
        i, fraction = divmod((n - 1) * p, 100)
        lo, hi = values[i], values[min(i + 1, n - 1)]
        result[f"p{p}"] = lo + (hi - lo) * fraction / 100
    return result


def summarize(runs):
    elapsed_s = sum(run.elapsed_ns for run in runs) / 1e9
    requests = [row for run in runs for row in run.arrivals_ns]
    tokens = sum(map(len, requests))
    return {
        "elapsed_s": elapsed_s,
        "requests": len(requests),
        "generated_tokens": tokens,
        "generated_tokens_per_s": tokens / elapsed_s,
        "ttft_ms": _distribution_ms(row[0] for row in requests),
        "itl_ms": _distribution_ms(b - a for row in requests for a, b in zip(row, row[1:])),
        "tpot_ms": _distribution_ms(
            (row[-1] - row[0]) / (len(row) - 1) for row in requests if len(row) > 1
        ),
    }


def _environment(runtime):
    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "torch_cuda": torch.version.cuda}
    for package in ("nanopaf", "triton", "flash-attn", "safetensors"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    # Editable installs may retain the old distribution version across git pulls.
    project = Path(nanopaf.__file__).resolve().parents[1] / "pyproject.toml"
    if project.is_file():
        source = re.search(r'^version\s*=\s*"([^"]+)"', project.read_text(encoding="utf-8"), re.M)
        if source:
            versions["nanopaf_distribution"] = versions["nanopaf"]
            versions["nanopaf"] = source.group(1)
    result = {"versions": versions, "platform": platform.platform()}
    if runtime.backend == "nvlink":
        result["cuda_visible_devices"] = os.getenv("CUDA_VISIBLE_DEVICES")
        result["gpu_names"] = [torch.cuda.get_device_name(d) for d in runtime.devices]
    return result


def benchmark(engine, args):
    prompts = make_prompts(args.batch_size, args.prompt_len, engine.runtime.model.vocab_size, args.seed)
    params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, ignore_eos=True)
    runs = []
    for phase, count in (("warmup", args.warmup), ("measure", args.repeat)):
        for i in range(count):
            scope = (torch.cuda.nvtx.range(f"nanoPAF/{phase}/{i}") if args.nvtx else nullcontext())
            with scope:
                run = measure(engine, prompts, params)
            if phase == "measure":
                runs.append(run)
    return {
        "environment": _environment(engine.runtime),
        "runtime": asdict(engine.runtime),
        "workload": {"batch_size": args.batch_size, "prompt_len": args.prompt_len,
                     "seed": args.seed, "prompt_sha256": _digest(prompts), **asdict(params),
                     "warmup": args.warmup, "repeat": args.repeat, "nvtx": args.nvtx},
        "metrics": METRICS,
        "summary": summarize(runs),
        "runs": [r.report() for r in runs],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--backend", choices=("cpu", "nvlink"), help="defaults to nvlink with --model, else cpu")
    parser.add_argument("--model", help="local Qwen1.5-MoE-A2.7B checkpoint for nvlink")
    parser.add_argument("--devices", nargs="+", type=int, default=(0, 1, 2, 3), help="P A0 [A1] F")
    parser.add_argument("--batch-size", type=int, default=96, help="simultaneous requests per run")
    parser.add_argument("--prompt-len", type=int, default=128, help="input tokens per request")
    parser.add_argument("--max-tokens", type=int, default=16, help="exact greedy output length, ignoring EOS")
    parser.add_argument("--microbatch", type=int, default=48, help="rows per A microbatch")
    parser.add_argument("--pages", type=int, default=128, help="KV pages per A")
    parser.add_argument("--seed", type=int, default=42, help="fixed prompt and engine seed")
    parser.add_argument("--warmup", type=int, default=1, help="untimed runs")
    parser.add_argument("--repeat", type=int, default=3, help="measured runs")
    parser.add_argument("--attention", choices=("torch", "flash"), help="override backend default")
    parser.add_argument("--prefill-moe", choices=("torch", "triton"), default="torch", help="P expert backend")
    parser.add_argument("--merge", action="store_true", help="enable F-side merging")
    parser.add_argument("--continuous", action="store_true", help="enable continuous batching")
    parser.add_argument("--min-decode-rows", type=int, default=1, help="group new arrivals during prefill")
    parser.add_argument("--nvtx", action="store_true", help="mark parent batches and P/A worker operations")
    parser.add_argument("--json", type=Path, metavar="FILE", help="also save the JSON report here")
    args = parser.parse_args(argv)
    args.backend = args.backend or ("nvlink" if args.model else "cpu")
    if args.backend == "nvlink" and not args.model:
        parser.error("--backend nvlink requires --model")
    if args.backend == "cpu" and args.nvtx:
        parser.error("--nvtx requires --backend nvlink")
    if args.warmup < 0 or min(args.batch_size, args.prompt_len, args.max_tokens, args.repeat) < 1:
        parser.error("use positive batch, lengths and repeat count, and nonnegative warmup")
    return args


def main():
    args = parse_args()
    with LLMEngine(args.model, backend=args.backend, devices=args.devices, seed=args.seed,
                   pages=args.pages, microbatch=args.microbatch, attention=args.attention,
                   prefill_moe=args.prefill_moe, merge=args.merge, continuous=args.continuous,
                   nvtx=args.nvtx, min_decode_rows=args.min_decode_rows) as engine:
        report = benchmark(engine, args)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

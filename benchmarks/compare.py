"""Compare benchmark reports for the same model, prompts and sampling settings."""
import argparse
import json
from pathlib import Path


def signature(report):
    runtime, work = report["runtime"], report["workload"]
    return (runtime["model"], runtime["path"], runtime["backend"],
            *(work[k] for k in ("batch_size", "prompt_len", "prompt_sha256", "max_tokens",
                                "temperature", "ignore_eos", "seed")))


def compare(reports):
    first = reports[0][1]
    reference = first["runs"][0]["output_sha256"]
    base_rate = first["summary"]["generated_tokens_per_s"]
    rows = []
    for label, report in reports:
        if signature(report) != signature(first):
            raise ValueError(f"{label}: different model, backend, prompts or sampling parameters")
        summary, work, runs = report["summary"], report["workload"], report["runs"]
        expected = work["batch_size"] * (work["max_tokens"] - 1) * report["runtime"]["model"]["num_hidden_layers"]
        for run in runs:
            stats = run["engine_stats"]
            if (stats["total_rows"] != expected or
                    stats["batches"] + stats["merged_pairs"] != stats["moe_calls"]):
                raise ValueError(f"{label}: inconsistent F counters")
        matched = all(r["output_sha256"] == reference for r in runs)
        calls = sum(r["engine_stats"]["moe_calls"] for r in runs)
        pairs = sum(r["engine_stats"]["merged_pairs"] for r in runs)
        rate = summary["generated_tokens_per_s"]
        p95 = [summary[k]["p95"] for k in ("ttft_ms", "itl_ms", "tpot_ms")]
        rows.append([label, f"{rate:.1f}", f"{rate/base_rate:.2f}x",
                     *["-" if v is None else f"{v:.2f}" for v in p95],
                     f"{calls/len(runs):.1f}", f"{pairs/len(runs):.1f}", "yes" if matched else "NO"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="baseline first, then variants")
    args = parser.parse_args()
    try:
        rows = compare([(path.stem, json.loads(path.read_text(encoding="utf-8"))) for path in args.reports])
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print("| report | tokens/s | relative | TTFT p95 ms | ITL p95 ms | TPOT p95 ms | calls/run | pairs/run | same IDs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    if any(row[-1] == "NO" for row in rows):
        raise SystemExit("Greedy outputs differ. Inspect numerical parity before interpreting performance.")


if __name__ == "__main__":
    main()

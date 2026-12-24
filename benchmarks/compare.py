"""Compare benchmark reports for the same model, prompts and sampling settings."""
import argparse
import json
from pathlib import Path


def signature(report):
    runtime, work = report["runtime"], report["workload"]
    return (runtime["model"], runtime["path"], runtime["backend"],
            *(work[k] for k in ("batch_size", "prompt_len", "prompt_sha256", "max_tokens",
                                "temperature", "ignore_eos", "seed")))


def prefill_metrics(label, report):
    runs, work = report["runs"], report["workload"]
    fields = ("prompt_tokens", "cached_tokens", "prefill_tokens", "prefill_chunks")
    if not any(key in run["engine_stats"] for run in runs for key in fields):
        return "-", "-"  # Reports from versions before prefill accounting.
    batch, length = work["batch_size"], work["prompt_len"]
    chunk_size = report["runtime"].get("chunk_size")
    reused = chunks = 0
    for run in runs:
        stats = run["engine_stats"]
        if any(type(stats.get(key)) is not int or stats[key] < 0 for key in fields):
            raise ValueError(f"{label}: missing or invalid prefill counters")
        total, hits, computed, count = (stats[key] for key in fields)
        if (total != batch * length or hits + computed != total or not batch <= count <= computed
                or (chunk_size == 0 and "max_num_batched_tokens" not in report["runtime"] and count != batch)
                or (chunk_size and count * chunk_size < computed)
                or (hits and report["runtime"].get("prefix_cache") is False)):
            raise ValueError(f"{label}: inconsistent prefill counters")
        reused += hits
        chunks += count
    return f"{reused / (batch * length * len(runs)):.1%}", f"{chunks / len(runs):.1f}"


def scheduling_metrics(label, report):
    runs, work, runtime = report["runs"], report["workload"], report["runtime"]
    fields = ("prefill_batches", "max_prefill_batch_tokens", "preemptions",
              "recompute_tokens", "graph_replays", "cancelled")
    if "max_num_batched_tokens" not in runtime and not any(
            key in run["engine_stats"] for run in runs for key in fields):
        return ["-"] * 5  # Earlier reports have no batch or replay accounting.
    budget, limit = runtime.get("max_num_batched_tokens"), runtime.get("max_num_seqs")
    if any(type(n) is not int or n < 1 for n in (budget, limit)):
        raise ValueError(f"{label}: invalid scheduling limits")
    decode_tokens = work["batch_size"] * (work["max_tokens"] - 1)
    peak = 0
    for run in runs:
        stats = run["engine_stats"]
        if any(type(stats.get(k)) is not int or stats[k] < 0
               for k in (*fields, "prefill_tokens", "prefill_chunks")):
            raise ValueError(f"{label}: missing or invalid scheduling counters")
        turns, largest, preemptions, extra, replays, cancelled = (stats[k] for k in fields)
        tokens = stats["prefill_tokens"] + extra
        # Every P turn does at least one token of work. One reaches the reported peak.
        if (not turns or not 1 <= largest <= budget
                or not largest + turns - 1 <= tokens <= largest * turns
                or turns * limit < stats["prefill_chunks"]
                or (extra and not preemptions) or (preemptions and not runtime.get("dynamic_kv"))
                or replays > decode_tokens or (replays and not runtime.get("cuda_graph"))
                or cancelled):
            raise ValueError(f"{label}: inconsistent scheduling counters")
        peak = max(peak, largest)

    def average(key):
        return f"{sum(r['engine_stats'][key] for r in runs) / len(runs):.1f}"

    return [average("prefill_batches"), str(peak), average("preemptions"),
            average("recompute_tokens"), average("graph_replays")]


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
                     *scheduling_metrics(label, report), *prefill_metrics(label, report),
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
    print("| report | tokens/s | relative | TTFT p95 ms | ITL p95 ms | TPOT p95 ms | "
          "P batches/run | P peak tokens | preemptions/run | recomputed tokens/run | graph replays/run | "
          "prompt tokens reused | chunks/run | calls/run | pairs/run | same IDs |")
    print("|---|" + "---:|" * 14 + "---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    if any(row[-1] == "NO" for row in rows):
        raise SystemExit("Greedy outputs differ. Inspect numerical parity before interpreting performance.")


if __name__ == "__main__":
    main()

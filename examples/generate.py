"""Tokenize a local checkpoint and stream greedy or temperature-sampled text."""
import argparse

from nanopaf import LLMEngine, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="local HF Qwen1.5-MoE-A2.7B directory")
    parser.add_argument("--prompt", action="append", help="repeat for independent requests")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--devices", type=int, nargs="+", default=(0, 1, 2, 3),
                        metavar="ID", help="CUDA IDs in P A0 [A1] F order")
    parser.add_argument("--pages", type=int, default=128)
    parser.add_argument("--attention", choices=("flash", "torch"), default="flash")
    parser.add_argument("--microbatch", type=int, default=48)
    parser.add_argument("--merge", action="store_true", help="merge already-ready same-layer A calls")
    parser.add_argument("--continuous", action="store_true", help="admit and release between decode steps")
    parser.add_argument("--min-decode-rows", type=int, default=1, help="group new arrivals during prefill")
    parser.add_argument("--prefill-moe", choices=("torch", "triton"), default="torch")
    parser.add_argument("--stats", action="store_true", help="print F counters after generation")
    args = parser.parse_args()

    from transformers import AutoTokenizer, TextStreamer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = args.prompt or ["The capital of France is"]
    tokens = [tokenizer.encode(prompt) for prompt in prompts]
    params = SamplingParams(args.max_tokens, args.temperature)
    import torch
    with LLMEngine(args.model, devices=args.devices, pages=args.pages, attention=args.attention,
                   microbatch=args.microbatch, merge=args.merge, continuous=args.continuous,
                   prefill_moe=args.prefill_moe, min_decode_rows=args.min_decode_rows) as llm:
        if len(tokens) == 1:
            streamer = TextStreamer(tokenizer, skip_special_tokens=True)
            for _, token in llm.stream(tokens, params):
                streamer.put(torch.tensor([token]))
            streamer.end()
        else:
            for i, ids in enumerate(llm.generate(tokens, params)):
                print(f"[{i} / {llm.last_assignment[i]}] {tokenizer.decode(ids, skip_special_tokens=True)}")
        if args.stats:
            print(llm.last_stats)


if __name__ == "__main__":
    main()

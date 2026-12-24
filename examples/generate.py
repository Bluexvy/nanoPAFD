"""Tokenize a local checkpoint and stream greedy or temperature-sampled text."""
import argparse

from nanopaf import LLMEngine, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="local HF Qwen1.5-MoE-A2.7B directory")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--devices", type=int, nargs=3, default=(0, 1, 2), metavar=("P", "A", "F"))
    parser.add_argument("--pages", type=int, default=128)
    parser.add_argument("--attention", choices=("flash", "torch"), default="flash")
    args = parser.parse_args()

    from transformers import AutoTokenizer, TextStreamer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    streamer = TextStreamer(tokenizer, skip_special_tokens=True)
    tokens = tokenizer.encode(args.prompt)
    params = SamplingParams(args.max_tokens, args.temperature)
    import torch
    with LLMEngine(args.model, devices=args.devices, pages=args.pages, attention=args.attention) as llm:
        for _, token in llm.stream([tokens], params):
            streamer.put(torch.tensor([token]))
        streamer.end()


if __name__ == "__main__":
    main()

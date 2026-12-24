"""Deterministic 1P2A1F exercise. No checkpoint or GPU needed."""
from collections import Counter

from nanopaf import LLMEngine, SamplingParams


def main():
    prompts = [[i % 128 for i in range(128)]]
    with LLMEngine(backend="cpu", pages=64, microbatch=48) as engine:
        for index, token in engine.stream(prompts):
            print(f"prompt {index} -> {token}", flush=True)
        outputs = engine.generate([[i, 1, 2] for i in range(96)], SamplingParams(max_tokens=3))
        print("Requests per decoder", dict(Counter(engine.last_assignment.values())))
        print(f"{len(outputs)} sequences x {len(outputs[0])} generated tokens, first = {outputs[0]}")


if __name__ == "__main__":
    main()

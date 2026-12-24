"""Optional full checkpoint check, deterministic greedy decoding vs local recompute."""
import os

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from nanopaf import LLMEngine, ModelConfig, SamplingParams
from nanopaf.models import QwenMoE


def _causal(layer, q, k, v):
    return scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True
    ).transpose(0, 1)


@pytest.mark.gpu
@pytest.mark.skipif(not os.getenv("NANOPAF_CHECKPOINT"), reason="needs local checkpoint and NVLink GPUs")
@torch.inference_mode()
def test_two_tokens_against_full_recompute():
    path = os.environ["NANOPAF_CHECKPOINT"]
    devices = (0, 1, 2) if os.getenv("NANOPAF_NVLINK_TEST") == "3" else (0, 1, 2, 3)
    # A0 decodes inside page zero. A1 appends the first token on a fresh page.
    prompts = [list(range(100, 228)), list(range(500, 756))]
    opt = os.getenv("NANOPAF_OPTIMIZED") == "1"
    with LLMEngine(path, devices=devices, pages=3, merge=opt, continuous=opt,
                   prefill_moe="triton" if opt else "torch") as engine:
        results = engine.generate(prompts, SamplingParams(max_tokens=2, ignore_eos=True))
        assert engine.last_stats["total_rows"] == 48
    assert len(results) == len(prompts)

    # Reuse GPU0 only after all workers and IPC handles have exited.
    config = ModelConfig.from_pretrained(path)
    ref = QwenMoE(config, "P", "cuda:0", torch.bfloat16)
    ref.load_weights(path)
    for request, (prompt, actual) in enumerate(zip(prompts, results)):
        assert len(actual) == 2
        for i in range(2):
            ids = torch.tensor(prompt + actual[:i], device=ref.device)
            positions = torch.arange(len(ids), device=ref.device)
            h = ref.embed(ids)
            for layer in range(config.num_hidden_layers):
                r, x, experts, probs = ref.attend(layer, h, positions, _causal)
                h = r + ref.experts(layer, x, experts, probs)
            logits = ref.logits(h[-1:])[0]
            best = logits.argmax().item()
            assert actual[i] == best, (
                f"request {request} token {i+1}: split={actual[i]}, recompute={best}, "
                f"logit gap={(logits[best] - logits[actual[i]]).item()}"
            )

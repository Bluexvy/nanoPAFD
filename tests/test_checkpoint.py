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
@pytest.mark.skipif(not os.getenv("NANOPAF_CHECKPOINT"), reason="needs local checkpoint and three GPUs")
@torch.inference_mode()
def test_two_tokens_against_full_recompute():
    path = os.environ["NANOPAF_CHECKPOINT"]
    prompt = [i + 100 for i in range(128)]
    with LLMEngine(path, pages=2) as engine:
        actual, = engine.generate([prompt], SamplingParams(max_tokens=2, ignore_eos=True))

    # Reuse GPU0 only after P/A/F and all IPC handles have exited.
    config = ModelConfig.from_pretrained(path)
    ref = QwenMoE(config, "P", "cuda:0", torch.bfloat16)
    ref.load_weights(path)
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
            f"token {i+1}: split={actual[i]}, recompute={best}, "
            f"logit gap={(logits[best] - logits[actual[i]]).item()}"
        )

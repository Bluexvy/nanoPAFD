import json

import pytest
import torch
from torch.nn import functional as F

from nanopaf.config import ModelConfig
from nanopaf.models import QwenMoE


def _causal(layer, q, k, v):
    groups = q.size(1) // k.size(1)
    return F.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.repeat_interleave(groups, dim=1).transpose(0, 1),
        v.repeat_interleave(groups, dim=1).transpose(0, 1),
        is_causal=True,
    ).transpose(0, 1)


def _forward(attn, ffn, tokens):
    h = attn.embed(tokens)
    for layer in range(attn.config.num_hidden_layers):
        r, x, ids, probs = attn.attend(layer, h, torch.arange(len(tokens)), _causal)
        assert ids.dtype == torch.int32 and probs.dtype == h.dtype
        assert all(t.is_contiguous() for t in (x, ids, probs))
        h = r + ffn.experts(layer, x, ids, probs)
    return attn.logits(h)


def test_full_checkpoint_partition_without_storage():
    # Catch accidental duplication of all 60 experts on A or embeddings on F.
    counts = {}
    for role in "PAF":
        model = QwenMoE(ModelConfig(), role, "meta", torch.bfloat16)
        counts[role] = sum(t.numel() for _, t in model.named_weights())
    assert counts == {"P": 14_315_784_192, "A": 1_028_179_968, "F": 13_287_604_224}


def test_role_partition_and_wire_layout():
    c = ModelConfig.tiny()
    p, a, f = [QwenMoE(c, role, "cpu", torch.float32) for role in "PAF"]
    for model in (p, a, f):
        model.init_random(9527)
    aw = dict(a.named_weights())
    fw = dict(f.named_weights())
    assert not aw.keys() & fw.keys()
    assert aw.keys() | fw.keys() == dict(p.named_weights()).keys()
    assert "model.layers.0.mlp.shared_expert_gate.weight" in fw
    assert "model.layers.0.mlp.gate.weight" in aw

    h, i, s, e = c.hidden_size, c.moe_intermediate_size, c.shared_expert_intermediate_size, c.num_experts
    weights = f.expert_weights(0)
    assert all(t.is_contiguous() for t in weights)
    assert [tuple(t.shape) for t in weights] == [
        (e, 2 * i, h), (e, h, i), (2 * s, h), (h, s), (1, h)
    ]
    tokens = torch.arange(9)
    torch.testing.assert_close(_forward(a, f, tokens), _forward(p, p, tokens), rtol=0, atol=0)


def test_role_selects_only_required_shards(tmp_path):
    save = pytest.importorskip("safetensors.torch").save_file
    c = ModelConfig.tiny()
    a = QwenMoE(c, "A", "cpu", torch.float32)
    a.init_random(5)
    params = {name: tensor.clone() for name, tensor in a.named_weights()}
    save(params, tmp_path / "a.safetensors")
    mapping = dict.fromkeys(params, "a.safetensors")
    mapping["model.layers.0.mlp.shared_expert_gate.weight"] = "absent.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
    a.init_random(10)
    a.load_weights(tmp_path)
    for name, value in a.named_weights():
        torch.testing.assert_close(value, params[name])
    del mapping["model.norm.weight"]
    index.write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
    with pytest.raises(ValueError, match="model.norm.weight"):
        a.load_weights(tmp_path)


@torch.inference_mode()
def test_huggingface_split_logits(tmp_path):
    """Local random Qwen2MoE checkpoint. No downloads or CUDA required."""
    hf = pytest.importorskip("transformers")
    c = ModelConfig.tiny()
    cfg = hf.Qwen2MoeConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size,
        num_attention_heads=c.num_attention_heads, num_key_value_heads=c.num_key_value_heads,
        num_hidden_layers=c.num_hidden_layers, num_experts=c.num_experts,
        num_experts_per_tok=c.num_experts_per_tok, moe_intermediate_size=c.moe_intermediate_size,
        shared_expert_intermediate_size=c.shared_expert_intermediate_size,
        norm_topk_prob=c.norm_topk_prob, tie_word_embeddings=c.tie_word_embeddings,
        rope_theta=c.rope_theta, rms_norm_eps=c.rms_norm_eps,
        max_position_embeddings=c.max_position_embeddings,
    )
    torch.manual_seed(197)
    ref = hf.Qwen2MoeForCausalLM(cfg).eval()
    ref.save_pretrained(tmp_path, safe_serialization=True)
    a, f = [QwenMoE(c, role, "cpu", torch.float32) for role in "AF"]
    a.load_weights(tmp_path)
    f.load_weights(tmp_path)
    tokens = torch.arange(11)
    expected = ref(tokens.unsqueeze(0), use_cache=False).logits[0]
    torch.testing.assert_close(_forward(a, f, tokens), expected, atol=2e-6, rtol=2e-5)

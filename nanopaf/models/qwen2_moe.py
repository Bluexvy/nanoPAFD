"""TP=EP=1, inference-only Qwen2MoE with independent P, A and F allocations."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple
from zlib import crc32

import torch
from torch import Tensor
import torch.nn.functional as F

from ..config import ModelConfig
from .loader import load_safetensors


class AttentionWeights(NamedTuple):
    input_norm: Tensor
    qkv: Tensor
    bias: Tensor
    out: Tensor
    post_norm: Tensor
    router: Tensor


class ExpertWeights(NamedTuple):
    # Keep this order in sync with LayerView in csrc/protocol.cuh.
    routed_gate_up: Tensor
    routed_down: Tensor
    shared_gate_up: Tensor
    shared_down: Tensor
    shared_gate: Tensor


def _norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def _mlp(x: Tensor, gate_up: Tensor, down: Tensor) -> Tensor:
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


def _add_shared(x: Tensor, w: ExpertWeights, routed: Tensor) -> Tensor:
    shared = _mlp(x, w.shared_gate_up, w.shared_down)
    gate = F.linear(x.float(), w.shared_gate.float()).sigmoid()
    return (routed + shared.float() * gate).to(x.dtype)


class QwenMoE:
    """Fill weights once with load_weights or init_random before inference."""

    def __init__(self, config: ModelConfig, role: str, device, dtype: torch.dtype):
        if role not in ("P", "A", "F"):
            raise ValueError(f"unknown role {role!r}")
        self.config = c = config
        self.role = role
        self.device, self.dtype = torch.device(device), dtype
        h, e = c.hidden_size, c.num_experts
        i, s = c.moe_intermediate_size, c.shared_expert_intermediate_size
        self.attention_layers = []
        self.expert_layers = []

        def buf(*shape):
            return torch.empty(shape, device=self.device, dtype=dtype)

        if role in ("P", "A"):
            d = c.head_dim
            qkv = (c.num_attention_heads + 2 * c.num_key_value_heads) * d
            self.embedding = buf(c.vocab_size, h)
            self.head = self.embedding if c.tie_word_embeddings else buf(c.vocab_size, h)
            self.final_norm = buf(h)
            freq = torch.arange(0, d, 2, device=self.device, dtype=torch.float32) / d
            pos = torch.arange(c.max_position_embeddings, device=self.device, dtype=torch.float32)
            angles = torch.outer(pos, 1.0 / c.rope_theta ** freq).unsqueeze(1)
            self.cos, self.sin = angles.cos().to(dtype), angles.sin().to(dtype)
            for _ in range(c.num_hidden_layers):
                self.attention_layers.append(AttentionWeights(
                    buf(h), buf(qkv, h), buf(qkv), buf(h, h), buf(h), buf(e, h)
                ))

        if role in ("P", "F"):
            for _ in range(c.num_hidden_layers):
                self.expert_layers.append(ExpertWeights(
                    buf(e, 2 * i, h), buf(e, h, i), buf(2 * s, h), buf(h, s), buf(1, h)
                ))

    def named_weights(self) -> Iterator[tuple[str, Tensor]]:
        """HF parameter names and *views* of this role's packed weights."""
        c = self.config
        if self.attention_layers:
            yield "model.embed_tokens.weight", self.embedding
            yield "model.norm.weight", self.final_norm
            if not c.tie_word_embeddings:
                yield "lm_head.weight", self.head

        for layer, a in enumerate(self.attention_layers):
            root = f"model.layers.{layer}."
            yield root + "input_layernorm.weight", a.input_norm
            yield root + "post_attention_layernorm.weight", a.post_norm
            yield root + "self_attn.o_proj.weight", a.out
            yield root + "mlp.gate.weight", a.router
            offset = 0
            for name, heads in (("q", c.num_attention_heads),
                                ("k", c.num_key_value_heads),
                                ("v", c.num_key_value_heads)):
                end = offset + heads * c.head_dim
                yield root + f"self_attn.{name}_proj.weight", a.qkv[offset:end]
                yield root + f"self_attn.{name}_proj.bias", a.bias[offset:end]
                offset = end

        for layer, w in enumerate(self.expert_layers):
            root = f"model.layers.{layer}.mlp."
            yield root + "shared_expert_gate.weight", w.shared_gate
            for expert in range(c.num_experts):
                prefix = root + f"experts.{expert}."
                gate, up = w.routed_gate_up[expert].chunk(2)
                yield prefix + "gate_proj.weight", gate
                yield prefix + "up_proj.weight", up
                yield prefix + "down_proj.weight", w.routed_down[expert]
            gate, up = w.shared_gate_up.chunk(2)
            yield root + "shared_expert.gate_proj.weight", gate
            yield root + "shared_expert.up_proj.weight", up
            yield root + "shared_expert.down_proj.weight", w.shared_down

    def load_weights(self, path: str | Path) -> None:
        load_safetensors(path, dict(self.named_weights()))

    def init_random(self, seed: int = 0) -> None:
        # Keying by HF name keeps P/A/F identical even if their layers differ.
        rng = torch.Generator(device=self.device)
        for name, tensor in self.named_weights():
            if name.endswith("norm.weight"):
                tensor.fill_(1.0)
            else:
                rng.manual_seed(crc32(name.encode(), seed & 0xFFFFFFFF))
                tensor.normal_(std=0.02, generator=rng)

    def embed(self, token_ids: Tensor) -> Tensor:
        return F.embedding(token_ids, self.embedding)

    def attend(
        self, layer_idx: int, h: Tensor, positions: Tensor,
        attention_callback: Callable[[int, Tensor, Tensor, Tensor], Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Flat token rows, absolute positions. Callback owns KV and attention."""
        c, a = self.config, self.attention_layers[layer_idx]
        z = _norm(h, a.input_norm, c.rms_norm_eps)
        qkv = F.linear(z, a.qkv, a.bias).view(h.size(0), -1, c.head_dim)
        q, k, v = qkv.split((c.num_attention_heads, c.num_key_value_heads,
                             c.num_key_value_heads), dim=1)
        cos, sin = self.cos[positions], self.sin[positions]
        out = attention_callback(
            layer_idx, _rotate(q, cos, sin), _rotate(k, cos, sin), v.contiguous()
        )
        residual = h + F.linear(out.reshape_as(h), a.out)
        x = _norm(residual, a.post_norm, c.rms_norm_eps)
        scores = F.linear(x, a.router).softmax(dim=-1, dtype=torch.float32)
        probs, ids = scores.topk(c.num_experts_per_tok, dim=-1)
        if c.norm_topk_prob:
            probs = probs / probs.sum(-1, keepdim=True)
        return residual, x, ids.to(torch.int32).contiguous(), probs.to(h.dtype).contiguous()

    def expert_weights(self, layer_idx: int) -> ExpertWeights:
        return self.expert_layers[layer_idx]

    def experts(self, layer_idx: int, x: Tensor, ids: Tensor, probs: Tensor) -> Tensor:
        """Torch prefill/reference path. Device-resident F uses persistent.cu."""
        w = self.expert_weights(layer_idx)
        k = ids.size(1)
        flat = ids.flatten().long()
        # One host split per layer. Never expand the expert matrices per token.
        sizes = flat.bincount(minlength=self.config.num_experts).tolist()
        routes = flat.argsort().split(sizes)
        down = x.new_empty((flat.numel(), x.size(-1)))
        for expert, route in enumerate(routes):
            if route.numel():
                rows = x.index_select(0, route // k)
                y = _mlp(rows, w.routed_gate_up[expert], w.routed_down[expert])
                down.index_copy_(0, route, y)
        routed = (down.view(x.size(0), k, -1).float() * probs.float().unsqueeze(-1)).sum(1)
        return _add_shared(x, w, routed)

    def grouped_experts(self, layer_idx: int, x: Tensor, ids: Tensor, probs: Tensor) -> Tensor:
        """Triton prefill path. Keep grouped routing and projections on the GPU."""
        from ..layers.grouped_moe import grouped_routed

        w = self.expert_weights(layer_idx)
        routed = grouped_routed(x, ids, probs, w.routed_gate_up, w.routed_down)
        return _add_shared(x, w, routed)

    def logits(self, h: Tensor) -> Tensor:
        z = _norm(h, self.final_norm, self.config.rms_norm_eps)
        return F.linear(z, self.head).float()

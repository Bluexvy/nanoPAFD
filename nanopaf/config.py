"""Supported Qwen2MoE checkpoint and single-node device order."""
from dataclasses import dataclass, fields
import json
from math import isfinite
from pathlib import Path

PAGE_SIZE = 256
MAX_ROWS = 128


@dataclass(frozen=True)
class ModelConfig:
    num_hidden_layers: int = 24
    hidden_size: int = 2048
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    vocab_size: int = 151936
    num_experts: int = 60
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = 1408
    shared_expert_intermediate_size: int = 5632
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    max_position_embeddings: int = 8192
    norm_topk_prob: bool = False
    tie_word_embeddings: bool = False
    eos_token_id: int | None = 151643

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    def __post_init__(self):
        if (min(self.num_hidden_layers, self.hidden_size, self.num_attention_heads,
                self.num_key_value_heads, self.vocab_size, self.num_experts_per_tok,
                self.moe_intermediate_size, self.shared_expert_intermediate_size,
                self.max_position_embeddings) <= 0
                or self.hidden_size % (2 * self.num_attention_heads)
                or self.num_attention_heads % self.num_key_value_heads
                or self.num_experts_per_tok > self.num_experts):
            raise ValueError("invalid MoE or attention dimensions")

    @classmethod
    def tiny(cls):
        # Same routing and gated shared expert. No early EOS in smoke tests.
        return cls(num_hidden_layers=2, hidden_size=32, num_attention_heads=4,
                   num_key_value_heads=4, vocab_size=128, num_experts=6,
                   moe_intermediate_size=16, shared_expert_intermediate_size=64,
                   max_position_embeddings=1024, eos_token_id=None)

    @classmethod
    def from_pretrained(cls, path):
        raw = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        if (raw.get("model_type") != "qwen2_moe" or raw.get("decoder_sparse_step", 1) != 1
                or raw.get("mlp_only_layers") or raw.get("hidden_act", "silu") != "silu"
                or raw.get("use_sliding_window") or raw.get("rope_scaling")
                or raw.get("quantization_config")):
            raise ValueError("expected unquantized, all-MoE Qwen2MoE with standard RoPE")
        rope = raw.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("only standard RoPE is supported")
        if "rope_theta" in rope:
            raw["rope_theta"] = rope["rope_theta"]
        required = ("num_hidden_layers", "hidden_size", "num_attention_heads", "vocab_size",
                    "num_experts", "num_experts_per_tok", "moe_intermediate_size",
                    "shared_expert_intermediate_size")
        for key in required:
            if key not in raw:
                raise ValueError(f"missing {key} in config.json")
        return cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})

    def cache_shape(self, pages):
        return (2, self.num_hidden_layers, pages, PAGE_SIZE, self.num_key_value_heads, self.head_dim)

    def check_native(self):
        ref = ModelConfig()
        for field in ("num_hidden_layers", "hidden_size", "num_experts", "num_experts_per_tok",
                      "moe_intermediate_size", "shared_expert_intermediate_size",
                      "num_attention_heads", "num_key_value_heads", "norm_topk_prob"):
            if getattr(self, field) != getattr(ref, field):
                raise ValueError(f"native kernel requires Qwen1.5-MoE-A2.7B {field}")


@dataclass(frozen=True)
class Runtime:
    model: ModelConfig
    path: str | None
    backend: str
    devices: tuple[int, ...]  # P, A0, [A1], F
    pages: int
    seed: int
    microbatch: int
    attention: str
    merge: bool = False
    continuous: bool = True
    prefill_moe: str = "torch"
    nvtx: bool = False
    min_decode_rows: int = 1
    chunk_size: int = 512  # 0 applies just the per-turn token budget
    prefix_cache: bool = True
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 256
    dynamic_kv: bool = True
    cuda_graph: bool = False

    @property
    def decode_limit(self):
        return min(self.max_num_batched_tokens, self.max_num_seqs, 2 * self.microbatch)

    @property
    def attention_roles(self):
        return tuple(f"A{i}" for i in range(len(self.devices) - 2))

    @property
    def roles(self):
        return ("P", *self.attention_roles, "F")

    def __post_init__(self):
        if (len(self.devices) not in (3, 4)
                or any(type(d) is not int or d < 0 for d in self.devices)
                or len(set(self.devices)) != len(self.devices)):
            raise ValueError("expected distinct devices in P, A0, [A1], F order")
        if self.backend not in ("cpu", "nvlink") or self.attention not in ("torch", "flash"):
            raise ValueError("unsupported runtime")
        if (type(self.pages) is not int or self.pages < 1 or type(self.microbatch) is not int
                or not 1 <= self.microbatch <= MAX_ROWS):
            raise ValueError("pages must be positive and microbatch must be in [1,128]")
        if self.prefill_moe not in ("torch", "triton"):
            raise ValueError("prefill_moe must be torch or triton")
        if type(self.chunk_size) is not int or self.chunk_size < 0:
            raise ValueError("chunk_size must be a nonnegative integer")
        if type(self.prefix_cache) is not bool or type(self.continuous) is not bool:
            raise ValueError("prefix_cache and continuous must be booleans")
        for name in ("max_num_batched_tokens", "max_num_seqs"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.dynamic_kv) is not bool or type(self.cuda_graph) is not bool:
            raise ValueError("dynamic_kv and cuda_graph must be booleans")
        if self.cuda_graph and (self.backend != "nvlink" or self.attention != "flash"):
            raise ValueError("cuda_graph requires nvlink and flash attention")
        if self.nvtx and self.backend != "nvlink":
            raise ValueError("NVTX ranges require the nvlink backend")
        if type(self.min_decode_rows) is not int or not 1 <= self.min_decode_rows <= self.decode_limit:
            raise ValueError(f"min_decode_rows must be in [1, {self.decode_limit}]")
        if self.min_decode_rows != 1 and not self.continuous:
            raise ValueError("min_decode_rows requires continuous scheduling")
        if self.backend == "nvlink":
            self.model.check_native()
            if not self.path:
                raise ValueError("nvlink needs a checkpoint")
        elif self.attention != "torch" or self.prefill_moe != "torch":
            raise ValueError("CPU requires torch attention and torch prefill_moe")


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 2
    temperature: float = 0.0
    ignore_eos: bool = False

    def __post_init__(self):
        if not isinstance(self.max_tokens, int) or self.max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if self.temperature < 0 or not isfinite(self.temperature):
            raise ValueError("temperature must be finite and nonnegative")

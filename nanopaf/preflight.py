"""Check a Linux NVLink installation without loading weights or starting workers."""
import argparse
from collections import defaultdict
import json
from math import prod
import os
from pathlib import Path
import sys

import torch

from .communication.native import INPUT_BYTES, OUTPUT_BYTES, WORKSPACE_BYTES
from .communication.topology import check_nvlink
from .config import ModelConfig
from .models import QwenMoE


def _dependencies(attention, prefill_moe):
    if os.getenv("CUDA_LAUNCH_BLOCKING", "") not in ("", "0"):
        raise RuntimeError("unset CUDA_LAUNCH_BLOCKING to allow the persistent kernel to run asynchronously")
    if not sys.platform.startswith("linux"):
        raise RuntimeError("the CUDA IPC backend requires Linux")
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable in torch {torch.__version__}. Check the CUDA build, driver and visible GPUs")
    if not callable(getattr(torch._C, "_construct_storage_from_data_pointer", None)):
        raise RuntimeError("missing torch._C._construct_storage_from_data_pointer for IPC views")
    if attention == "flash":
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: F401
        from .layers.store_kvcache import store_kvcache  # noqa: F401
    if prefill_moe == "triton":
        from .layers.grouped_moe import grouped_routed  # noqa: F401


def _weights(config, role):
    return QwenMoE(config, role, "meta", torch.bfloat16).named_weights()


def _check_headers(root, config):
    from safetensors import safe_open

    index = root / "model.safetensors.index.json"
    files = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.exists() else None
    shards = defaultdict(dict)
    for key, weight in _weights(config, "P"):
        filename = files.get(key) if files is not None else "model.safetensors"
        if not filename:
            raise ValueError(f"missing {key} in {index}")
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard {filename!r}")
        shards[root / filename][key] = tuple(weight.shape)

    for path, shapes in shards.items():
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for key, expected in shapes.items():
                if key not in keys:
                    raise ValueError(f"{path} lacks {key}")
                view = f.get_slice(key)  # never materialize a tensor
                shape = tuple(view.get_shape())
                dtype = view.get_dtype()
                if shape != expected or not dtype.startswith(("BF", "F")):
                    raise ValueError(f"{path}: {key} expected floating point {expected}, found {dtype} {shape}")
    return len(shards)


def _check_memory(config, devices, pages):
    weights = {role: sum(t.nbytes for _, t in _weights(config, role)) for role in "PAF"}
    decoders = len(devices) - 2
    cache = 2 * prod(config.cache_shape(pages))
    extra = {"P": 0, "A": cache + OUTPUT_BYTES, "F": decoders * INPUT_BYTES + WORKSPACE_BYTES}
    roles = ["P", *(f"A{i}" for i in range(decoders)), "F"]
    for name, device in zip(roles, devices, strict=True):
        needed = weights[name[0]] + extra[name[0]]
        free, _ = torch.cuda.mem_get_info(device)
        detail = f"{name} cuda:{device}  {free / 2**30:.2f} GiB free, {needed / 2**30:.2f} GiB minimum"
        if free < needed:
            raise RuntimeError(f"insufficient memory on {detail}")
        print(f"[OK] {detail}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", default=(0, 1, 2, 3), help="P A0 [A1] F")
    parser.add_argument("--pages", type=int, default=128, help="KV pages per A")
    parser.add_argument("--attention", choices=("flash", "torch"), default="flash")
    parser.add_argument("--prefill-moe", choices=("torch", "triton"), default="torch")
    parser.add_argument("--model", type=Path, help="also check local config and safetensors headers")
    args = parser.parse_args(argv)
    if args.pages < 1:
        parser.error("--pages must be positive")
    stage = "dependencies"
    try:
        _dependencies(args.attention, args.prefill_moe)
        print(f"[OK] torch {torch.__version__}, CUDA {torch.version.cuda}, "
              f"attention={args.attention}, prefill_moe={args.prefill_moe}")
        stage = "native ABI and topology"
        kernel = check_nvlink(tuple(args.devices))
        print("[OK] Native ABI, SM80+, pairwise NVLink/P2P and A-F peer atomics")
        print(f"[OK] F cuda:{args.devices[-1]} kernel={kernel}")
        stage = "checkpoint"
        config = ModelConfig()
        if args.model is not None:
            config = ModelConfig.from_pretrained(args.model)
            config.check_native()
            print(f"[OK] Config and {_check_headers(args.model, config)} safetensors file(s)")
        else:
            print("[SKIP] No --model supplied. Using Qwen1.5-MoE-A2.7B dimensions")
        stage = "memory"
        _check_memory(config, args.devices, args.pages)
    except Exception as exc:
        print(f"[FAIL] {stage}: {exc}", file=sys.stderr)
        return 1
    print("Lower bounds cover BF16 weights, KV, slots and F workspace. Reserve extra space for execution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

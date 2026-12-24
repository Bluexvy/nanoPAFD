"""Load selected Hugging Face tensors directly into their packed destinations."""

import json
from collections import defaultdict
from pathlib import Path

from torch import Tensor


def load_safetensors(path: str | Path, targets: dict[str, Tensor]) -> None:
    from safetensors import safe_open

    root = Path(path)
    index = root / "model.safetensors.index.json"
    shards = defaultdict(list)
    if index.exists():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        for name in targets:
            if name not in weight_map:
                raise ValueError(f"missing tensor {name} in {index}")
            filename = weight_map[name]
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"invalid checkpoint shard {filename!r}")
            shards[root / filename].append(name)
    else:
        shards[root if root.is_file() else root / "model.safetensors"] = list(targets)

    for shard, names in shards.items():
        # Map only one shard at a time. Keep all source weights on CPU and
        # copy straight into destination views, including QKV and gate/up.
        with safe_open(shard, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for name in names:
                if name not in keys:
                    raise ValueError(f"missing tensor {name} in {shard}")
                src, dst = f.get_tensor(name), targets[name]
                if src.shape != dst.shape or not src.is_floating_point():
                    raise ValueError(
                        f"{name} expected floating point {tuple(dst.shape)}, "
                        f"got {src.dtype} {tuple(src.shape)}"
                    )
                dst.copy_(src)

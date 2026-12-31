"""Preflight diagnostics exercise CPU metadata and mock GPU readiness checks."""
import json

import pytest
from safetensors.torch import save_file
import torch

from nanopaf import preflight as pf
from nanopaf.config import ModelConfig


def test_cpu_diagnostic(monkeypatch, capsys):
    monkeypatch.delenv("CUDA_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(pf.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pf.main([]) == 1
    assert "CUDA unavailable" in capsys.readouterr().err


def test_blocking_launch(monkeypatch, capsys):
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1")
    assert pf.main([]) == 1
    assert "unset CUDA_LAUNCH_BLOCKING" in capsys.readouterr().err


@pytest.mark.parametrize("ids", [(3, 1, 0), (1, 2, 3, 0)])
def test_torch_only_and_memory(monkeypatch, capsys, ids):
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "0")
    monkeypatch.setattr(pf.sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen = []
    monkeypatch.setattr(pf, "check_nvlink", lambda devices: seen.append(devices) or "hopper")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (40 << 30, 40 << 30))
    assert pf.main(["--attention", "torch", "--devices", *map(str, ids)]) == 0
    assert seen == [ids]
    out = capsys.readouterr().out
    assert f"P cuda:{ids[0]}" in out and "26.67 GiB minimum" in out
    assert f"F cuda:{ids[-1]}" in out
    assert f"F cuda:{ids[-1]} kernel=hopper" in out
    assert out.count("7.92 GiB minimum") == len(ids) - 2


def test_memory_rejects_one_extra_kv_page(monkeypatch):
    config = ModelConfig()
    available = 1_028_179_968 * 2 + pf.OUTPUT_BYTES + 48 * 2**20
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (available if d == 1 else 40 << 30, 40 << 30))
    pf._check_memory(config, (0, 1, 2), 1)
    with pytest.raises(RuntimeError, match="insufficient memory on A0"):
        pf._check_memory(config, (0, 1, 2), 2)


@pytest.mark.parametrize("sharded", [False, True])
def test_headers(tmp_path, sharded):
    config = ModelConfig.tiny()
    weights = {name: torch.zeros(t.shape, dtype=t.dtype) for name, t in pf._weights(config, "P")}
    filename = "model.safetensors"
    if sharded:
        head = "lm_head.weight"
        mapping = dict.fromkeys(weights, filename)
        mapping[head] = "head.safetensors"
        index = tmp_path / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": mapping}))
        save_file({head: weights.pop(head)}, tmp_path / mapping[head])
    save_file(weights, tmp_path / filename)
    assert pf._check_headers(tmp_path, config) == 1 + int(sharded)
    weights["model.norm.weight"] = torch.ones(3)
    save_file(weights, tmp_path / filename)
    with pytest.raises(ValueError, match="model.norm.weight"):
        pf._check_headers(tmp_path, config)


def test_missing_shard(tmp_path):
    config = ModelConfig.tiny()
    mapping = {name: "missing.safetensors" for name, _ in pf._weights(config, "P")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(FileNotFoundError, match="missing.safetensors"):
        pf._check_headers(tmp_path, config)

from dataclasses import asdict, replace
import json

import pytest
import torch
from torch.nn import functional as F

from nanopaf import LLMEngine, ModelConfig, SamplingParams
from nanopaf.communication.native import _view
from nanopaf.config import Runtime
from nanopaf.engine.scheduler import BlockManager, pages_for, schedule
from nanopaf.models import QwenMoE


def test_reservation_math():
    assert [pages_for(n, k) for n, k in [(255, 2), (256, 1), (256, 2), (513, 9)]] == [1, 1, 2, 3]
    pool = BlockManager(3)
    assert pool.reserve(0, 2) == [0, 1]
    with pytest.raises(RuntimeError):
        pool.reserve(0, 1)
    with pytest.raises(RuntimeError):
        pool.reserve(1, 2)
    pool.release(0)
    assert pool.reserve(1, 2) == [2, 0]
    assert pool.reserve(2, 1) == [1]


def test_admission_limits():
    runtime = Runtime(ModelConfig.tiny(), None, "cpu", (0, 1, 2), 4, 42, 1, "torch")
    prompts = [[0] * n for n in (1, 256, 7, 512, 2)]
    assert schedule(prompts, runtime, SamplingParams()) == [[0, 1], [2, 3], [4]]
    for bad in ([], [[]], [[128]], [[-1]], [[1] * 1024]):
        with pytest.raises(ValueError):
            schedule(bad, runtime, SamplingParams())
    with pytest.raises(ValueError, match="needs 2 pages"):
        schedule([[0] * 256], replace(runtime, pages=1), SamplingParams())
    with pytest.raises(ValueError):
        ModelConfig.tiny().check_native()


def test_raw_storage_is_a_view():
    owner = torch.zeros(5, 7, dtype=torch.bfloat16)
    alias = _view(owner.data_ptr(), owner.device, (7, 5))
    alias[3, 2] = 5
    assert owner.view(-1)[17] == 5


def test_native_layout_if_built(monkeypatch):
    import os
    from pathlib import Path
    from nanopaf.communication.native import f_kernel, library

    if not (Path(__file__).parents[1] / "build/libnanopaf.so").exists() and not os.getenv("NANOPAF_LIBRARY"):
        pytest.skip("optional shared library is not built")
    if os.name != "posix":
        pytest.skip("Linux shared library")
    lib = library()
    with pytest.raises(RuntimeError, match="paf_layout"):
        lib.paf_layout(2, 1055104, 1048704, 5384 * 1024)
    # A malformed second client must fail before launching any CUDA work.
    with pytest.raises(RuntimeError, match="paf_launch"):
        lib.paf_launch(1, 2, 3, 4, None, 5, None, 0, None)
    # Run the native dispatcher without allocating a context. SM90a code
    # must never run on Ampere or future non-Hopper architectures.
    monkeypatch.delenv("NANOPAF_F_KERNEL", raising=False)
    assert f_kernel((8, 0)) == f_kernel((10, 0)) == "wmma"
    auto = f_kernel((9, 0))
    monkeypatch.setenv("NANOPAF_F_KERNEL", "wmma")
    assert f_kernel((9, 0)) == "wmma"
    monkeypatch.setenv("NANOPAF_F_KERNEL", "hopper")
    with pytest.raises(RuntimeError, match="SM90"):
        f_kernel((8, 0))
    if auto == "hopper":
        assert f_kernel((9, 0)) == "hopper"
    else:
        with pytest.raises(RuntimeError, match="NANOPAF_HOPPER"):
            f_kernel((9, 0))
    monkeypatch.setenv("NANOPAF_F_KERNEL", "invalid")
    with pytest.raises(ValueError, match="NANOPAF_F_KERNEL"):
        f_kernel((9, 0))


def _local_attention(layer, q, k, v):
    return F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1),
                                          v.transpose(0, 1), is_causal=True).transpose(0, 1)


def _full_decode(model, prompt, steps):
    tokens = list(prompt)
    for _ in range(steps):
        h = model.embed(torch.tensor(tokens))
        pos = torch.arange(len(tokens))
        for i in range(model.config.num_hidden_layers):
            r, x, ids, p = model.attend(i, h, pos, _local_attention)
            h = r + model.experts(i, x, ids, p)
        tokens.append(model.logits(h[-1:]).argmax().item())
    return tokens[len(prompt):]


@pytest.mark.parametrize("devices,optimized", [
    ((0, 1, 2), False), ((0, 1, 2, 3), False), ((0, 1, 2, 3), True),
])
def test_split_against_recomputation(tmp_path, devices, optimized):
    from safetensors.torch import save_file

    model = QwenMoE(ModelConfig.tiny(), "P", "cpu", torch.float32)
    model.init_random(9527)
    # Includes page crossing, 2 in-flight slots, non-full microbatches,
    # page reuse across waves and a second generate on the same workers.
    prompts = [[i % 128 for i in range(n)] for n in (256, 3, 8, 129, 90, 1, 2, 5, 7, 11, 16, 255)]
    expected = [_full_decode(model, prompt, 4) for prompt in prompts]
    eos = expected[0][0]
    assert any(tokens[0] != eos for tokens in expected)
    cfg = dict(asdict(model.config), model_type="qwen2_moe", eos_token_id=eos)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    save_file({key: value.clone() for key, value in model.named_weights()},
              tmp_path / "model.safetensors")

    with LLMEngine(tmp_path, backend="cpu", devices=devices, pages=5, microbatch=2, timeout=45,
                   merge=optimized, continuous=optimized) as llm:
        assert len({p.pid for p in llm._workers}) == len(devices)
        with pytest.raises(ValueError):
            llm.generate([[]])
        outputs = llm.generate(prompts, SamplingParams(max_tokens=4, ignore_eos=True))
        assert outputs == expected
        assert llm.last_stats["total_rows"] == len(prompts) * 3 * model.config.num_hidden_layers
        assert llm.last_stats["moe_calls"] == llm.last_stats["batches"] + llm.last_stats["merged_pairs"]
        if not optimized:
            assert llm.last_stats["merged_pairs"] == 0
        assert set(llm.last_assignment.values()) == set(llm.runtime.attention_roles)
        truncated = [t[:t.index(eos) + 1] if eos in t else t for t in expected]
        assert llm.generate(prompts, SamplingParams(max_tokens=4)) == truncated
        assert llm.last_stats["total_rows"] == sum(len(t) - 1 for t in truncated) * 2
        assert llm.generate(prompts, SamplingParams(max_tokens=1)) == [[t[0]] for t in expected]
        assert llm.last_stats["prompt_tokens"] == sum(map(len, prompts))
        assert not any(llm.last_stats[name] for name in ("total_rows", "moe_calls", "merged_pairs", "batches"))
    assert all(p.exitcode == 0 for p in llm._workers)
    llm.close()
    with pytest.raises(RuntimeError, match="closed"):
        llm.generate([[1]])


@pytest.mark.parametrize("devices", [(0, 1, 2), (0, 1, 2, 3)])
def test_chunked_shared_prompts_and_online_arrivals(devices):
    cfg = ModelConfig.tiny()
    model = QwenMoE(cfg, "P", "cpu", torch.float32)
    model.init_random(42)
    prefix = [i % 127 for i in range(512)]
    prompts = [prefix + [1], prefix + [2, 3], prefix + [4, 5, 6]]
    expected = [_full_decode(model, tokens, 4) for tokens in prompts]
    params = SamplingParams(4)
    with LLMEngine(backend="cpu", devices=devices, pages=5, microbatch=2, timeout=45,
                   min_decode_rows=2, chunk_size=128, merge=True) as engine:
        assert engine.runtime.prefix_cache and engine.runtime.continuous
        assert engine.generate(prompts, params) == expected
        # Each A sees one cold prefix, plus one private suffix per request.
        workers = len(devices) - 2
        assert engine.last_stats["prompt_tokens"] == 3 * 512 + 6
        assert engine.last_stats["prefill_tokens"] == workers * 512 + 6
        assert engine.last_stats["cached_tokens"] == (3 - workers) * 512
        assert engine.last_stats["prefill_chunks"] == 4 * workers + 3
        assert engine.generate(prompts, params) == expected
        assert engine.last_stats["prefill_tokens"] == 6
        assert engine.last_stats["prefill_chunks"] == 3

        # A complete last page must be replayed if there is no private suffix.
        assert engine.generate([prefix], SamplingParams(1)) == [_full_decode(model, prefix, 1)]
        assert engine.last_stats["cached_tokens"] == 256
        assert engine.last_stats["prefill_tokens"] == 256
        assert engine.is_finished() and engine.step() == []
        first = engine.add_request(prompts[0], params)
        assert engine.step() == [(first, expected[0][0])]
        assert not engine.is_finished()
        with pytest.raises(ValueError):
            engine.add_request([], params)
        with pytest.raises(RuntimeError, match="already generating"):
            engine.generate([[1]])
        second = engine.add_request(prompts[1], SamplingParams(1))
        third = engine.add_request(prompts[2], SamplingParams(3))
        fourth = engine.add_request([17], SamplingParams(2, temperature=0.8))
        assert len({first, second, third, fourth}) == 4
        result = {first: [expected[0][0]], second: [], third: [], fourth: []}
        while not engine.is_finished():
            for key, token in engine.step():
                result[key].append(token)
        assert result[first] == expected[0]
        assert result[second] == expected[1][:1]
        assert result[third] == expected[2][:3]
        assert len(result[fourth]) == 2
        assert engine.last_stats["total_rows"] == (3 + 2 + 1) * cfg.num_hidden_layers
        assert set(engine.last_assignment) == set(result)
        assert all(pool.used == 0 for pool in engine._pools.values())

        # Fill both workers with unrelated prefixes to evict every old page.
        for wave in (8, 10):
            pressure = [[v] * 1021 for v in range(wave, wave + workers)]
            assert engine.generate(pressure, SamplingParams(1)) == [
                _full_decode(model, prompt, 1) for prompt in pressure]
        assert engine.generate(prompts[:1], params) == expected[:1]
        assert engine.last_stats["cached_tokens"] == 0
        assert engine.last_stats["prefill_chunks"] == 5
        # Prefer a warm decoder even when the rotating tie-breaker changes.
        assert engine.generate(prompts[1:2], params) == expected[1:2]
        assert engine.last_stats["cached_tokens"] == 512
        assert engine.last_stats["prefill_tokens"] == 2

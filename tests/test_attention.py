"""Compare paged attention with explicitly indexed, contiguous histories."""

import importlib.util

import pytest
import torch

from nanopaf.layers import PagedAttention


@pytest.fixture(params=["torch", "flash"])
def attention_case(request):
    if request.param == "flash":
        if (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
                or not importlib.util.find_spec("flash_attn") or not importlib.util.find_spec("triton")):
            pytest.skip("needs BF16 CUDA, FlashAttention-2 and Triton")
        return "flash", "cuda", torch.bfloat16, 0.02
    return "torch", "cpu", torch.float32, 1e-5


def test_prefill_nonconsecutive_blocks(attention_case):
    backend, device, dtype, error = attention_case
    n, heads, dim = 261, 2, 32
    gen = torch.Generator().manual_seed(5)
    cache = torch.full((2, 2, 4, 256, heads, dim), 37., dtype=dtype, device=device)
    table = torch.tensor([[3, 1]], device=device, dtype=torch.int32)
    lengths = torch.tensor([n], device=device, dtype=torch.int32)
    attn = PagedAttention(cache, table, lengths, prefill=True, backend=backend)
    for layer in range(2):
        packed = torch.randn(n, heads * 3, dim, generator=gen).to(device=device, dtype=dtype)
        q, k, v = packed.chunk(3, dim=1)
        out = attn(layer, q, k, v)
        score = torch.einsum("thd,shd->hts", q.float(), k.float()) / dim**0.5
        future = torch.ones(n, n, device=device, dtype=torch.bool).triu(1)
        prob = score.masked_fill(future, -torch.inf).softmax(-1)
        expected = torch.einsum("hts,shd->thd", prob, v.float())
        torch.testing.assert_close(out.float(), expected, rtol=error, atol=error)
        for idx, data in enumerate((k, v)):
            assert torch.equal(cache[idx, layer, 3], data[:256])
            assert torch.equal(cache[idx, layer, 1, :5], data[256:])
    assert (cache[:, :, [0, 2]] == 37).all()
    assert (cache[:, :, 1, 5:] == 37).all()


def test_decode_48_independent_histories(attention_case):
    backend, device, dtype, error = attention_case
    batch, kv_heads, dim = 48, 2, 32
    positions = [128, 255, 256, 257, 0] + list(range(1, 44))
    lengths = torch.tensor(positions, device=device, dtype=torch.int32) + 1
    gen = torch.Generator().manual_seed(42)
    pages = list(range(batch + 2))
    pages[0], pages[9] = pages[9], pages[0]
    table = torch.tensor([[p, -1] for p in pages[:batch]], dtype=torch.int32)
    table[2, 1], table[3, 1] = pages[-1], pages[-2]
    cache = torch.full((2, 1, len(pages), 256, kv_heads, dim), 37., dtype=dtype)
    packed = torch.randn(batch, kv_heads * 4, dim, generator=gen).to(dtype)
    q, k, v = packed.split([kv_heads * 2, kv_heads, kv_heads], 1)
    expected, slots = [], []
    for i, pos in enumerate(positions):
        old = torch.randn(2, pos, kv_heads, dim, generator=gen).to(dtype)
        for j in range((pos + 255) // 256):
            source = old[:, 256*j:256*(j + 1)]
            cache[:, 0, table[i, j], :source.size(1)] = source
        slots.append(256 * int(table[i, pos // 256]) + pos % 256)
        keys = torch.cat((old[0], k[i:i + 1])).repeat_interleave(2, dim=1)
        values = torch.cat((old[1], v[i:i + 1])).repeat_interleave(2, dim=1)
        score = torch.einsum("hd,thd->ht", q[i].float(), keys.float()) / dim**0.5
        expected.append(torch.einsum("ht,thd->hd", score.softmax(-1), values.float()))

    actual_cache = cache.to(device, copy=True)
    attn = PagedAttention(actual_cache, table.to(device), lengths, prefill=False, backend=backend)
    q, k_dev, v_dev = packed.to(device).split([kv_heads * 2, kv_heads, kv_heads], 1)
    out = attn(0, q, k_dev, v_dev)
    assert slots[0] == 2432
    assert attn.slots.tolist() == slots
    cache[:, 0].flatten(1, 2)[:, slots] = torch.stack((k, v))
    assert torch.equal(actual_cache.cpu(), cache)
    torch.testing.assert_close(out.float().cpu(), torch.stack(expected), atol=error, rtol=error)


@pytest.mark.parametrize("length, page", [(0, 0), (257, 0), (1, -1), (1, 2)])
def test_invalid_active_metadata(length, page):
    cache = torch.empty(2, 1, 2, 256, 1, 8)
    table = torch.tensor([[page]], dtype=torch.int32)
    lengths = torch.tensor([length], dtype=torch.int32)
    with pytest.raises(ValueError):
        PagedAttention(cache, table, lengths, prefill=False, backend="torch")

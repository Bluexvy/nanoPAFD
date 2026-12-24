"""Page-level invariants, independent of CUDA and multiprocessing."""

from random import Random

import pytest

from nanopaf.config import PAGE_SIZE
from nanopaf.engine.prefix_cache import BlockManager


def prompt(*blocks):
    return [token for token in blocks for _ in range(PAGE_SIZE)]


def test_uncached_reservations_remain_fifo():
    pool = BlockManager(3)
    tokens = prompt(1) + [2]
    assert pool.reserve(0, 2, tokens) == [0, 1]
    assert pool.match(tokens) == (0, 0)
    pool.release(0)
    assert pool.reserve(1, 2, tokens) == [2, 0]
    assert pool.used == 2 and pool.cached_tokens[1] == 0


def test_aligned_prompt_keeps_last_page_private_for_logits():
    pool = BlockManager(5, prefix_cache=True)
    tokens = prompt(1, 2)
    first = pool.reserve(0, 3, tokens)
    assert pool.match(tokens) == (1, 0)
    second = pool.reserve(1, 2, tokens)
    assert second[0] == first[0] and second[1] not in first
    longer = pool.reserve(2, 3, tokens + [3])
    assert longer[:2] == first[:2] and longer[-1] not in first + second
    assert pool.dependencies == {0: set(), 1: {0}, 2: {0}}
    assert pool.used == 5
    for key in range(3):
        pool.publish(key)
        pool.release(key)
    assert pool.used == 0 and pool.match(tokens + [3]) == (2, 2)
    assert pool.match(tokens[:-1] + [9, 3]) == (1, 1)
    assert pool.match(prompt(9, 2) + [3]) == (0, 0)


def test_aligned_page_reindexed_after_original_evicted_for_decode():
    pool = BlockManager(3, prefix_cache=True)
    tokens = prompt(1, 2)
    pool.reserve(0, 2, tokens)
    pool.publish(0)
    pool.release(0)
    # The free page stores new KV for logits. The previous copy is evicted
    # for the decode tail in this same reservation.
    assert pool.reserve(1, 3, tokens) == [0, 2, 1]
    pool.publish(1)
    pool.release(1)
    assert pool.match(tokens + [3]) == (2, 2)
    assert pool.reserve(2, 3, tokens + [3]) == [0, 2, 1]


def test_coalesced_dependencies_and_failed_reservation_are_safe():
    pool = BlockManager(5, prefix_cache=True)
    prefix = prompt(1)
    branch = prompt(1, 2)
    a = pool.reserve(1, 2, prefix + [3])
    b = pool.reserve(2, 3, branch + [4])
    c = pool.reserve(3, 3, branch + [5])
    assert pool.dependencies == {1: set(), 2: {1}, 3: {1, 2}}
    assert pool.cached_tokens == {1: 0, 2: PAGE_SIZE, 3: 2 * PAGE_SIZE}
    assert a[0] == b[0] == c[0] and b[1] == c[1]
    assert len({a[-1], b[-1], c[-1]}) == 3
    assert pool.used == 5
    with pytest.raises(RuntimeError, match="unfinished"):
        pool.release(1)
    with pytest.raises(RuntimeError, match="invalid"):
        pool.reserve(4, 3, branch + [6])
    assert pool.used == 5 and set(pool.allocations) == {1, 2, 3}
    pool.publish(1)
    pool.release(1)
    assert pool.used == 4
    d = pool.reserve(4, 3, branch + [6])
    assert pool.dependencies[4] == {2}
    assert d[-1] == a[-1]
    for key in [2, 4, 3]:
        pool.publish(key)
        pool.release(key)
    assert pool.used == 0
    assert pool.match(branch + [7]) == (2, 2)


def test_lru_prioritizes_free_then_idle_and_pins_hits_before_eviction():
    pool = BlockManager(3, prefix_cache=True)
    for i in range(3):
        assert pool.reserve(i, 1, prompt(i)) == [i]
        pool.publish(i)
        pool.release(i)
    # Page 0 was the LRU candidate, but this request hits and pins it.
    assert pool.match(prompt(0) + [9]) == (1, 1)
    assert pool.reserve(3, 2, prompt(0) + [9]) == [0, 1]
    pool.publish(3)
    pool.release(3)
    assert pool.match(prompt(1) + [9]) == (0, 0)
    assert pool.reserve(4, 3) == [1, 2, 0]
    assert pool.match(prompt(0) + [9]) == (0, 0)


def test_only_complete_prompt_pages_can_be_shared():
    pool = BlockManager(3, prefix_cache=True)
    # A partial prompt page and a full decode-only page are both mutable.
    pool.reserve(0, 3, prompt(1, 2)[:-1])
    pool.publish(0)
    pool.release(0)
    assert pool.match(prompt(1, 2, 3) + [4]) == (1, 1)
    assert pool.reserve(1, 3, prompt(1, 2, 3))[0] == 0
    assert pool.cached_tokens[1] == PAGE_SIZE


def test_randomized_branching_and_page_recycling_never_returns_stale_kv():
    rng = Random(123)
    capacity = 9
    pool = BlockManager(capacity, prefix_cache=True)
    # Model the logical KV contents including all ancestors at each page.
    contents = {}
    active = {}
    for key in range(500):
        pages = rng.randint(1, 5)
        tokens = prompt(*(rng.randrange(3) for _ in range(pages)))[:pages * PAGE_SIZE - rng.randrange(2)]
        while active and (rng.random() < 0.25 or pool.used + pages > capacity):
            victim = rng.choice(list(active))
            pool.release(victim)
            del active[victim]
        hits, idle = pool.match(tokens)
        before = pool.used
        blocks = pool.reserve(key, pages, tokens)
        assert pool.used == before + pages - hits + idle
        assert len(set(blocks)) == pages
        pinned = {p for row in active.values() for p in row}
        for i, page in enumerate(blocks):
            expected = tokens[:(i + 1) * PAGE_SIZE]
            if i < hits:
                assert contents[page] == expected
            else:
                assert page not in pinned
                contents[page] = expected
        active[key] = blocks
        pool.publish(key)

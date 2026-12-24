"""FIFO admission and prefix-aware placement on independent A workers."""
from collections import deque
from dataclasses import dataclass, field

from ..config import PAGE_SIZE, SamplingParams
from .prefix_cache import BlockManager


def pages_for(prompt, max_tokens):
    # The very last sampled token never enters attention.
    return (prompt + max_tokens - 1 + PAGE_SIZE - 1) // PAGE_SIZE


@dataclass
class Request:
    tokens: list[int]
    params: SamplingParams
    pages: int
    stage: str = "reserving"
    output: list[int] = field(default_factory=list)
    cancelled: bool = False

    @property
    def length(self):
        # The most recently sampled token is the next decode input.
        return len(self.tokens) + max(0, len(self.output) - 1)

    def sequence(self, key, blocks):
        return Sequence(key, self.length, blocks, self.output[-1] if self.output else None,
                        self.stage == "decode", len(self.output), self.params)

    def finished(self, eos):
        return len(self.output) >= self.params.max_tokens or (
            not self.params.ignore_eos and self.output[-1] == eos)


def create_pools(runtime):
    # A owns the storage. Only the engine assigns physical pages within each A.
    return {peer: BlockManager(runtime.pages, prefix_cache=runtime.prefix_cache)
            for peer in runtime.attention_roles}


@dataclass
class Cancellation:
    """Effects of one accepted user cancellation, including unused ancestors."""
    retired: list[int] = field(default_factory=list)
    stop_prefill: list[tuple[str, int]] = field(default_factory=list)


class Admission:
    """A scheduling session. KV pools can outlive a session on the same engine."""

    def __init__(self, prompts, runtime, sampling, offset=0, *, pools=None):
        if not prompts:
            raise ValueError("empty batch")
        self.runtime = runtime
        self.pending = deque()
        self.pools = pools if pools is not None else create_pools(runtime)
        peers = runtime.attention_roles
        start = offset % len(peers)
        self.live = {a: {} for a in peers[start:] + peers[:start]}
        self.parked = {a: deque() for a in peers}
        self.preemptions = self.page_growths = 0
        self.peak_pages = dict.fromkeys(peers, 0)
        self.waiters = {}
        for i, tokens in enumerate(prompts):
            self.add(offset + i, tokens, sampling)

    def add(self, key, tokens, params):
        tokens = list(tokens)
        if not tokens or any(type(x) is not int or not 0 <= x < self.runtime.model.vocab_size
                             for x in tokens):
            raise ValueError(f"invalid prompt {key}")
        if len(tokens) + params.max_tokens - 1 > self.runtime.model.max_position_embeddings:
            raise ValueError(f"prompt {key} exceeds context window")
        need = pages_for(len(tokens), params.max_tokens)
        if need > self.runtime.pages:
            raise ValueError(f"prompt {key} needs {need} pages but only {self.runtime.pages} available")
        initial = pages_for(len(tokens), 1) if self.runtime.dynamic_kv else need
        self.pending.append((key, Request(tokens, params, initial)))

    @property
    def used(self):
        return {a: pool.used for a, pool in self.pools.items()}

    def __bool__(self):
        return bool(self.pending) or any(self.live.values()) or any(self.parked.values())

    def _install(self, peer, key, request):
        pool = self.pools[peer]
        pool.reserve(key, request.pages, request.tokens)
        self.live[peer][key] = request
        self.peak_pages[peer] = max(self.peak_pages[peer], pool.used)
        for producer in pool.dependencies[key]:
            self.waiters.setdefault(producer, []).append(key)

    def _fits(self, peer, request):
        pool = self.pools[peer]
        hits, idle = pool.match(request.tokens)
        if pool.used + request.pages - hits + idle <= self.runtime.pages:
            return hits
        return None

    def reserve(self):
        # Preserve FIFO even when a long request must wait for free pages.
        peers = []
        added = {a: [] for a in self.live}
        for a, live in self.live.items():
            if self.parked[a]:
                # Drain survivors before restarting victims. This guarantees
                # forward progress even if every sequence needs another page.
                if not live:
                    while self.parked[a] and len(live) < self.runtime.decode_limit:
                        key, request = self.parked[a][0]
                        if self._fits(a, request) is None:
                            break
                        self.parked[a].popleft()
                        self._install(a, key, request)
                        added[a].append(key)
                continue
            if self.runtime.continuous or not live:
                peers.append(a)
        while self.pending:
            key, request = self.pending[0]
            scores = {}
            for a in peers:
                rows = len(self.live[a])
                if rows >= self.runtime.decode_limit:
                    continue
                pool = self.pools[a]
                hits = self._fits(a, request)
                if hits is None:
                    continue
                # Prefer cache locality within a microbatch. Give a free decoder
                # its first microbatch before filling another decoder's second.
                scores[a] = (rows // self.runtime.microbatch, -hits, pool.used, rows)
            if not scores:
                break
            a = min(scores, key=scores.get)
            self.pending.popleft()
            self._install(a, key, request)
            added[a].append(key)
        return {a: keys for a, keys in added.items() if keys}

    def reserved(self, peer, keys):
        # A reservation can only start once all producers of shared pages
        # have finished their writes. Unshared rows may proceed immediately.
        if not keys:
            raise RuntimeError("empty reservation reply")
        ready = []
        for key in keys:
            request = self.live[peer][key]
            if request.stage != "reserving":
                raise RuntimeError("duplicate reservation reply")
            if self.pools[peer].dependencies[key]:
                request.stage = "waiting"
            else:
                request.stage = "prefill"
                ready.append(key)
        return ready

    def publish(self, peer, key):
        request = self.live[peer][key]
        if request.stage != "prefill":
            raise RuntimeError("unexpected first token")
        request.stage = "decode"
        pool = self.pools[peer]
        pool.publish(key)
        ready = []
        for waiter in self.waiters.pop(key, ()):
            dependencies = pool.dependencies[waiter]
            dependencies.remove(key)
            other = self.live[peer][waiter]
            if not dependencies and other.stage == "waiting":
                other.stage = "prefill"
                ready.append(waiter)
        return ready

    def release(self, peer, keys):
        for key in keys:
            self.pools[peer].release(key)
            del self.live[peer][key]

    def _preempt(self, peer, key):
        request = self.live[peer][key]
        if request.stage != "decode" or not request.output:
            raise RuntimeError("only completed prefill can be preempted")
        self.release(peer, [key])
        request.stage = "reserving"
        # Include space for the pending input so a restart can immediately run.
        request.pages = pages_for(request.length + 1, 1)
        self.parked[peer].appendleft((key, request))
        self.preemptions += 1

    def prepare_decode(self, peer, candidates):
        """Grow before sending A a step. Never change a table in flight."""
        live = self.live[peer]
        pool = self.pools[peer]
        active, blocked = [], []
        for seq in candidates:
            if seq.length < len(seq.blocks) * PAGE_SIZE:
                active.append(seq)
            elif pool.grow(seq.request):
                self.page_growths += 1
                active.append(seq)
            else:
                blocked.append(seq)
        # A runnable neighbor may finish and free pages on its own. Avoid
        # throwing away work until every remaining decoder row is blocked
        # and no outstanding P write could unblock it.
        if blocked and not active and all(r.stage == "decode" for r in live.values()):
            oldest = blocked[0]
            while not pool.grow(oldest.request):
                victim = next(reversed(live))
                if victim == oldest.request:
                    raise RuntimeError("request exceeds KV capacity")
                self._preempt(peer, victim)
            self.page_growths += 1
            active.append(oldest)
        self.peak_pages[peer] = max(self.peak_pages[peer], pool.used)
        return active

    def cancel(self, key, in_flight) -> Cancellation | None:
        """Cancel once. A shared writer stays live until its last reader leaves."""
        for queue in (self.pending, *self.parked.values()):
            for i, (other, _) in enumerate(queue):
                if other == key:
                    del queue[i]
                    return Cancellation(retired=[key])
        for peer, live in self.live.items():
            if key not in live:
                continue
            req = live[key]
            if req.cancelled:
                return None
            req.cancelled = True
            if key in in_flight[peer] or self.waiters.get(key):
                return Cancellation()  # Await the decode fence or the last reader.
            return self._drop_unused(peer, key)
        return None

    def _drop_unused(self, peer, key):
        """Prune cancelled leaves, dropping each child's pins before its parents."""
        result = Cancellation()
        pool = self.pools[peer]
        live = self.live[peer]
        unused = [key]
        while unused:
            current = unused.pop()
            req = live[current]
            if req.stage == "prefill":
                # P may still be writing. Unindex now, release only after
                # CANCELLED or a racing final PREFILLED reply.
                pool.withdraw(current)
                req.stage = "cancelling"
                result.stop_prefill.append((peer, current))
                continue
            if req.stage in ("reserving", "waiting"):
                pool.withdraw(current)
                for producer in pool.dependencies[current]:
                    readers = self.waiters[producer]
                    readers.remove(current)
                    if not readers:
                        del self.waiters[producer]
                        if live[producer].cancelled:
                            unused.append(producer)
            self.release(peer, [current])
            result.retired.append(current)
        return result


def schedule(prompts, runtime, sampling):
    """Preview placement assuming each wave retires together."""
    plan = Admission(prompts, runtime, sampling)
    batches = []
    while plan:
        for a, keys in plan.reserve().items():
            batches.append(keys)
            plan.reserved(a, keys)
            for key in keys:  # Producers always precede dependent inputs.
                plan.publish(a, key)
            plan.release(a, keys)
    return batches


@dataclass
class Sequence:
    request: int
    length: int  # valid KV positions, excluding the pending input token
    blocks: list[int]
    token: int | None = None
    ready: bool = False
    generated: int = 0
    params: SamplingParams = SamplingParams()

    def seed(self, token):
        if self.generated:
            raise RuntimeError("duplicate seed")
        self.token = token
        self.generated = 1

    def finished(self, eos):
        params = self.params
        return self.generated >= params.max_tokens or (
            not params.ignore_eos and self.token == eos
        )

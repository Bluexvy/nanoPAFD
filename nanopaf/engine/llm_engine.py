"""Parent owns admission, user-visible tokens, health checks and lifetime."""
from collections import deque
from importlib.util import find_spec
from math import isfinite
import os
from pathlib import Path
from queue import Empty
from time import monotonic

import torch.multiprocessing as mp

from ..communication.af import COUNTERS
from ..communication.reference import Shared
from ..communication.topology import check_nvlink
from ..config import ModelConfig, Runtime, SamplingParams
from ..workers.attention_worker import decode_candidates
from ..workers.bootstrap import Bus, run_worker
from ..workers.prefill_worker import Prompt
from .scheduler import Admission, create_pools


class LLMEngine:
    def __init__(self, model=None, *, backend="nvlink", devices=(0, 1, 2, 3), pages=128,
                 microbatch=48, seed=42, attention=None, timeout=300.0,
                 merge=False, continuous=True, prefill_moe="torch", nvtx=False, min_decode_rows=1,
                 chunk_size=512, prefix_cache=True, max_num_batched_tokens=2048,
                 max_num_seqs=256, dynamic_kv=True, cuda_graph=False):
        if model is None and backend != "cpu":
            raise ValueError("pass a local Qwen1.5-MoE-A2.7B checkpoint for nvlink")
        path = str(Path(model).resolve()) if model is not None else None
        config = ModelConfig.from_pretrained(path) if path else ModelConfig.tiny()
        if attention is None:
            attention = "flash" if backend == "nvlink" else "torch"
        self.runtime = Runtime(config, path, backend, tuple(devices), pages, seed,
                               microbatch, attention, merge, continuous, prefill_moe, nvtx,
                               min_decode_rows, chunk_size, prefix_cache, max_num_batched_tokens,
                               max_num_seqs, dynamic_kv, cuda_graph)
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive")
        if backend == "nvlink":
            if os.getenv("CUDA_LAUNCH_BLOCKING", "") not in ("", "0"):
                raise RuntimeError("unset CUDA_LAUNCH_BLOCKING for the persistent F kernel")
            check_nvlink(self.runtime.devices)
            if cuda_graph:
                from ..communication.native import require_graph_support
                require_graph_support()
            if attention == "flash" and (find_spec("flash_attn") is None or find_spec("triton") is None):
                raise RuntimeError("install FlashAttention-2 and Triton or select attention='torch'")
            if prefill_moe == "triton" and find_spec("triton") is None:
                raise RuntimeError("install Triton or select prefill_moe='torch'")
            if not any((Path(path) / name).is_file()
                       for name in ("model.safetensors", "model.safetensors.index.json")):
                raise FileNotFoundError(f"no HF safetensors checkpoint in {path}")
        self.timeout = timeout
        self._closed = self._busy = False
        self._workers = []
        self._next = 0
        self._plan = None
        self._pools = create_pools(self.runtime)
        ctx = mp.get_context("spawn")
        self.last_assignment = {}
        self.last_stats = {}
        self._counts = (0,) * len(COUNTERS)
        self.bus = Bus(ctx.Queue(), {role: ctx.Queue() for role in self.runtime.roles})
        self.shared = ({role: Shared.create(ctx, self.runtime) for role in self.runtime.attention_roles}
                       if backend == "cpu" else None)
        try:
            for role in self.runtime.roles:
                p = ctx.Process(name=f"nanoPAF-{role}", target=run_worker,
                                args=(role, self.bus, self.runtime, self.shared), daemon=True)
                p.start()
                self._workers.append(p)
            handles = {}
            for _, _, regions in self._barrier("OFFER"):
                handles.update(regions)
            self._broadcast("CONNECT", handles)
            self._barrier("MAPPED")
            self._broadcast("START")
            self._barrier("READY")
        except BaseException:
            self._abort()
            raise

    def _broadcast(self, *msg):
        for role in self.runtime.roles:
            self.bus.inbox(role).put(msg)

    def _receive(self, stage="generation"):
        deadline = monotonic() + self.timeout
        while True:
            try:
                msg = self.bus.engine.get(timeout=max(0, min(0.25, deadline - monotonic())))
            except Empty:
                for p in self._workers:
                    if p.exitcode is not None:
                        raise RuntimeError(f"{p.name} exited during {stage} ({p.exitcode})")
                if monotonic() >= deadline:
                    raise TimeoutError(f"no progress during {stage} for {self.timeout}s")
            else:
                if msg[0] == "ERROR":
                    raise RuntimeError(f"{msg[1]} worker failed\n{msg[2]}")
                return msg

    def _barrier(self, name):
        waiting = set(self.runtime.roles)
        messages = []
        while waiting:
            msg = self._receive(f"{name}, waiting for {sorted(waiting)}")
            if msg[0] != name or msg[1] not in waiting:
                raise RuntimeError(f"unexpected {msg[0]} during {name}")
            waiting.remove(msg[1])
            messages.append(msg)
        return messages

    def _start(self, prompts, params, *, online):
        if self._closed or self._busy or self._plan is not None:
            raise RuntimeError("engine closed or already generating")
        plan = Admission(prompts, self.runtime, params, self._next, pools=self._pools)
        self._plan = plan
        self._base = 0 if online else self._next
        # Online sessions can be long-lived. Keep active placements and at
        # most one full wave of retired IDs instead of an unbounded history.
        limit = self.runtime.decode_limit * len(plan.live)
        self._retired = deque(maxlen=limit) if online else None
        self._next += len(prompts)
        self._need_admit = True
        self.last_assignment = {}
        self.last_stats = {}
        self._in_flight = dict.fromkeys(plan.live, ())
        self._flush = set()
        self._stats = dict(prompt_tokens=0, cached_tokens=0, prefill_tokens=0, prefill_chunks=0,
                           prefill_batches=0, max_prefill_batch_tokens=0, recompute_tokens=0,
                           graph_replays=0, cancelled=0)

    def _admit(self):
        plan = self._plan
        for peer, keys in plan.reserve().items():
            for key in keys:
                self.last_assignment[key - self._base] = peer
            self._prefill(peer, plan.reserved(peer, keys))
        self._need_admit = False

    def _prefill(self, peer, keys):
        if not keys:
            return
        pool = self._pools[peer]
        batch = []
        for key in keys:
            req = self._plan.live[peer][key]
            start = pool.cached_tokens[key]
            suffix = req.tokens[start:]
            if req.output:
                # The latest emitted ID remains the pending decode input.
                # Rebuild earlier positions without touching the sampler.
                suffix.extend(req.output[:-1])
            else:
                self._stats["prompt_tokens"] += len(req.tokens)
                self._stats["cached_tokens"] += start
            batch.append(Prompt(key, suffix, pool.allocations[key], req.params.temperature,
                                start, recompute=bool(req.output)))
        self.bus.inbox("P").put(("PREFILL", peer, batch))

    def _schedule(self):
        # A step is independent of every other decoder's progress. Give
        # existing rows their next KV page before admitting more prompts.
        plan = self._plan
        for peer, live in plan.live.items():
            if not live or self._in_flight[peer]:
                continue
            blocks = self._pools[peer].allocations
            seqs = {key: req.sequence(key, blocks[key]) for key, req in live.items()}
            ready = decode_candidates(seqs, self.runtime, flush=peer in self._flush)
            self._flush.discard(peer)
            active = plan.prepare_decode(peer, ready)
            if active:
                self._in_flight[peer] = tuple(s.request for s in active)
                self.bus.inbox(peer).put(("DECODE", active))
        if self._need_admit:
            self._admit()

    def _remember_retirement(self, key):
        if self._retired is not None and key in self.last_assignment:
            if len(self._retired) == self._retired.maxlen:
                del self.last_assignment[self._retired.popleft()]
            self._retired.append(key)

    def _retire(self, peer, key):
        self._plan.release(peer, [key])
        self._remember_retirement(key)
        self._need_admit = True

    def _emit(self, peer, key, token, outputs):
        req = self._plan.live[peer][key]
        if not req.cancelled:
            req.output.append(token)
            outputs.append((key - self._base, token))
        if req.cancelled or req.finished(self.runtime.model.eos_token_id):
            # The retiring seed will no longer be present in decode_candidates.
            # Flush starters so a stream of short requests cannot starve them.
            if len(req.output) <= 1:
                self._flush.add(peer)
            self._retire(peer, key)

    def _prefilled(self, peer, rows, outputs):
        size = sum(row[1] for row in rows)
        if not rows or len(rows) > self.runtime.max_num_seqs or size > self.runtime.max_num_batched_tokens:
            raise RuntimeError("P batch exceeded scheduling limits")
        stats = self._stats
        stats["prefill_batches"] += 1
        stats["max_prefill_batch_tokens"] = max(stats["max_prefill_batch_tokens"], size)
        ready = []
        for key, count, final, token in rows:
            req = self._plan.live[peer][key]
            if req.stage not in ("prefill", "cancelling") or count < 1:
                raise RuntimeError("unexpected prefill progress")
            if req.output:
                stats["recompute_tokens"] += count
            else:
                stats["prefill_chunks"] += 1
                stats["prefill_tokens"] += count
            if not final:
                continue
            if req.stage == "cancelling":
                self._retire(peer, key)
                continue
            ready.extend(self._plan.publish(peer, key))
            if req.output:
                if token is not None:
                    raise RuntimeError("recompute must not sample")
                if req.cancelled:
                    self._retire(peer, key)
            else:
                if token is None:
                    raise RuntimeError("missing seed")
                self._emit(peer, key, token, outputs)
        self._prefill(peer, ready)

    def _snapshot(self):
        # One ordered round trip after all decodes. No F host synchronization
        # or per-layer telemetry in the data path.
        self.bus.inbox("A0").put(("STATS",))
        command, peer, counts = self._receive("F statistics via A0")
        if (command, peer) != ("STATS", "A0"):
            raise RuntimeError("missing F counters")
        delta = [a - b for a, b in zip(counts, self._counts, strict=True)]
        self.last_stats = dict(self._stats, preemptions=self._plan.preemptions,
                               page_growths=self._plan.page_growths,
                               peak_pages=max(self._plan.peak_pages.values()))
        self.last_stats.update(zip(COUNTERS, delta, strict=True))
        self._counts = counts
        self._plan = None

    def _advance(self):
        plan = self._plan
        if self._need_admit:
            self._schedule()
        while plan:
            command, peer, *args = self._receive()
            if not plan.live.get(peer):
                raise RuntimeError(f"unexpected {command} from idle {peer}")
            outputs = []
            if command == "PREFILLED":
                self._prefilled(peer, args[0], outputs)
            elif command == "CANCELLED":
                key, = args
                if plan.live[peer][key].stage != "cancelling":
                    raise RuntimeError("unexpected P cancellation")
                self._retire(peer, key)
            elif command == "STEP":
                tokens, replays = args
                self._stats["graph_replays"] += replays
                for key, token in zip(self._in_flight[peer], tokens, strict=True):
                    self._emit(peer, key, token, outputs)
                self._in_flight[peer] = ()
            else:
                raise RuntimeError(f"unexpected engine message {command}")
            if plan:
                self._schedule()
            else:
                self._snapshot()
            if outputs:
                return outputs
        return []

    def cancel_request(self, request_id):
        """Stop an online request and suppress any in-flight outputs. Drain with step()."""
        if self._busy or self._closed:
            raise RuntimeError("engine closed or consuming a stream")
        if self._plan is None or type(request_id) is not int:
            return False
        try:
            accepted, peer = self._plan.cancel(request_id, self._in_flight)
            if not accepted:
                return False
            self._stats["cancelled"] += 1
            if peer is not None:
                self.bus.inbox("P").put(("CANCEL", peer, request_id))
            elif not any(request_id in live for live in self._plan.live.values()):
                self._remember_retirement(request_id)
            self._need_admit = True
            if not self._plan:
                self._snapshot()
            return True
        except BaseException:
            self._abort()
            raise

    def add_request(self, prompt, params=SamplingParams()):
        """Queue one prompt between step calls. Return an engine-wide request ID."""
        if self._busy or self._closed:
            raise RuntimeError("engine closed or consuming a stream")
        key = self._next
        if self._plan is None:
            self._start([prompt], params, online=True)
        else:
            self._plan.add(key, prompt, params)
            self._next += 1
            self._need_admit = True
        return key

    def is_finished(self):
        """True after all submitted requests and their worker replies drain."""
        return self._plan is None

    def step(self):
        """Drive online admission until tokens arrive or the last request retires."""
        if self._busy or self._closed:
            raise RuntimeError("engine closed or consuming a stream")
        if self._plan is None:
            return []
        try:
            return self._advance()
        except BaseException:
            self._abort()
            raise

    def stream(self, prompts, params=SamplingParams()):
        """Yield (prompt_index, generated_token_id). Fully consume before reusing."""
        self._start(list(prompts), params, online=False)
        self._busy = True
        try:
            while self._plan is not None:
                yield from self._advance()
        except BaseException:
            # An abandoned iterator must never leave replies for the next batch.
            self._abort()
            raise
        finally:
            self._busy = False

    def generate(self, prompts, params=SamplingParams()):
        """Return generated token IDs grouped by input. Prompt tokens are excluded."""
        prompts = list(prompts)
        outputs = [[] for _ in prompts]
        for i, token in self.stream(prompts, params):
            outputs[i].append(token)
        return outputs

    def _release(self):
        for q in (self.bus.engine, *self.bus.queues.values()):
            q.cancel_join_thread()
            q.close()
        if self.shared:
            for buffers in self.shared.values():
                buffers.client.close()
                buffers.server.close()
        self.shared = None
        self._plan = None
        self._pools.clear()
        self._closed = True

    def _abort(self):
        if self._closed:
            return
        for p in self._workers:
            if p.is_alive():
                p.terminate()
        for p in self._workers:
            p.join(2)
            if p.is_alive():
                p.kill()
                p.join(2)
        self._release()

    def close(self):
        if self._closed:
            return
        if self._busy or self._plan is not None:
            self._abort()
            return
        try:
            self._broadcast("STOP")
            self._barrier("DETACHED")
            self._broadcast("FREE")
            for p in self._workers:
                p.join(self.timeout)
                if p.exitcode != 0:
                    raise RuntimeError(f"{p.name} failed to exit cleanly ({p.exitcode})")
        except BaseException:
            self._abort()
            raise
        self._release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

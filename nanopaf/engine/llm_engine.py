"""Parent owns admission, user-visible tokens, health checks and lifetime."""
from collections import deque
from importlib.util import find_spec
from pathlib import Path
from queue import Empty
from time import monotonic

import torch.multiprocessing as mp

from ..communication.reference import Shared
from ..communication.topology import check_nvlink
from ..config import ModelConfig, Runtime, SamplingParams
from ..workers.bootstrap import Bus, run_worker
from .scheduler import schedule


class LLMEngine:
    def __init__(self, model=None, *, backend="nvlink", devices=(0, 1, 2, 3), pages=128,
                 microbatch=48, seed=42, attention=None, timeout=300.0):
        if model is None and backend != "cpu":
            raise ValueError("pass a local Qwen1.5-MoE-A2.7B checkpoint for nvlink")
        path = str(Path(model).resolve()) if model is not None else None
        config = ModelConfig.from_pretrained(path) if path else ModelConfig.tiny()
        if attention is None:
            attention = "flash" if backend == "nvlink" else "torch"
        self.runtime = Runtime(config, path, backend, tuple(devices), pages, seed,
                               microbatch, attention)
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if backend == "nvlink":
            check_nvlink(self.runtime.devices)
            if attention == "flash" and (find_spec("flash_attn") is None or find_spec("triton") is None):
                raise RuntimeError("install FlashAttention-2 and Triton or select attention='torch'")
            if not any((Path(path) / name).is_file()
                       for name in ("model.safetensors", "model.safetensors.index.json")):
                raise FileNotFoundError(f"no HF safetensors checkpoint in {path}")
        self.timeout = timeout
        self._closed = self._busy = False
        self._workers = []
        self._next = 0
        ctx = mp.get_context("spawn")
        self.last_assignment = {}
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

    def _receive(self):
        deadline = monotonic() + self.timeout
        while True:
            try:
                msg = self.bus.engine.get(timeout=min(0.25, self.timeout))
            except Empty:
                for p in self._workers:
                    if p.exitcode is not None:
                        raise RuntimeError(f"{p.name} exited unexpectedly ({p.exitcode})")
                if monotonic() >= deadline:
                    raise TimeoutError(f"no progress from workers in {self.timeout}s")
            else:
                if msg[0] == "ERROR":
                    raise RuntimeError(f"{msg[1]} worker failed\n{msg[2]}")
                return msg

    def _barrier(self, name):
        waiting = set(self.runtime.roles)
        messages = []
        while waiting:
            msg = self._receive()
            if msg[0] != name or msg[1] not in waiting:
                raise RuntimeError(f"unexpected {msg[0]} during {name}")
            waiting.remove(msg[1])
            messages.append(msg)
        return messages

    def stream(self, prompts, params=SamplingParams()):
        """Yield (prompt_index, generated_token_id). Fully consume before reusing."""
        if self._closed or self._busy:
            raise RuntimeError("engine closed or already generating")
        prompts = [list(tokens) for tokens in prompts]
        pending = deque(schedule(prompts, self.runtime, params))
        offset = self._next
        self._next += len(prompts)
        self.last_assignment = {}
        active = {}

        def admit(peer):
            if not pending:
                return
            indices = pending.popleft()
            requests = [(offset + i, len(prompts[i])) for i in indices]
            active[peer] = {key for key, _ in requests}
            self.last_assignment.update((i, peer) for i in indices)
            self.bus.inbox(peer).put(("RESERVE", requests, params))

        self._busy = True
        try:
            peers = self.runtime.attention_roles
            start = offset % len(peers)
            for peer in peers[start:] + peers[:start]:
                admit(peer)

            # Each A advances through RESERVE -> PREFILL -> DECODE independently.
            # A fast decoder may take another batch while its peer is still busy.
            while active:
                command, peer, *args = self._receive()
                if peer not in active:
                    raise RuntimeError(f"unexpected {command} from idle {peer}")
                if command == "RESERVED":
                    blocks, = args
                    if blocks.keys() != active[peer]:
                        raise RuntimeError(f"wrong reservation set from {peer}")
                    batch = [(key, prompts[key - offset], pages, params.temperature)
                             for key, pages in blocks.items()]
                    self.bus.inbox("P").put(("PREFILL", peer, batch))
                elif command == "FIRST":
                    key, token = args
                    if key not in active[peer]:
                        raise RuntimeError("unexpected seed destination")
                    self.bus.inbox(peer).put(("SEED", key, token))
                    yield key - offset, token
                elif command == "TOKENS":
                    for key, token in args[0]:
                        if key not in active[peer]:
                            raise RuntimeError("token belongs to another decoder")
                        yield key - offset, token
                elif command == "DRAINED":
                    del active[peer]
                    admit(peer)
                else:
                    raise RuntimeError(f"unexpected engine message {command}")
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
        if self._busy:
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

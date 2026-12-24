"""Parent-side ownership of one A worker's KV page numbers."""

from collections import OrderedDict, deque

from ..config import PAGE_SIZE


class BlockManager:
    """Pin shared prompt pages and reserve private tails through the last decode.

    An index edge is (parent physical page, exact token tuple). A child always
    pins its ancestors, and idle children are evicted before their parent. This
    keeps page IDs valid as prefix identities without hashing the whole prompt.
    """

    def __init__(self, capacity, *, prefix_cache=False):
        self.capacity = capacity
        self.prefix_cache = prefix_cache
        self.free = deque(range(capacity))
        self.allocations = {}
        self.cached_tokens = {}
        self.dependencies = {}
        self._refs = [0] * capacity
        self._index = {}  # (parent page, tokens) -> page
        self._edges = {}  # page -> index key for eviction
        self._producer = {}  # page -> request still writing it
        self._idle = OrderedDict()  # unpinned cached pages, oldest first

    @property
    def used(self):
        return self.capacity - len(self.free) - len(self._idle)

    @staticmethod
    def _edge(parent, tokens, position):
        return parent, tuple(tokens[position:position + PAGE_SIZE])

    def _lookup(self, tokens):
        hits = []
        if self.prefix_cache:
            # Leave a nonempty suffix for computing the first token's logits.
            parent = None
            for start in range(0, len(tokens) - PAGE_SIZE, PAGE_SIZE):
                parent = self._index.get(self._edge(parent, tokens, start))
                if parent is None:
                    break
                hits.append(parent)
        return hits

    def match(self, tokens):
        """Return (matching pages, matching pages that need a fresh pin)."""
        hits = self._lookup(tokens)
        return len(hits), sum(page in self._idle for page in hits)

    def _take_page(self):
        if self.free:
            return self.free.popleft()
        page, _ = self._idle.popitem(last=False)
        del self._index[self._edges.pop(page)]
        return page

    def reserve(self, key, pages, tokens=()):
        if key in self.allocations or pages < 1 or pages * PAGE_SIZE < len(tokens):
            raise RuntimeError("invalid KV reservation")
        blocks = self._lookup(tokens)
        shared = sum(self._refs[page] > 0 for page in blocks)
        if self.used + pages - shared > self.capacity:
            raise RuntimeError("invalid KV reservation")

        # Pin the entire match before evicting anything for this request.
        self.cached_tokens[key] = len(blocks) * PAGE_SIZE
        self.dependencies[key] = {self._producer[p] for p in blocks if p in self._producer}
        for page in blocks:
            self._idle.pop(page, None)
            self._refs[page] += 1

        hits = len(blocks)
        while len(blocks) < pages:
            page = self._take_page()
            self._refs[page] = 1
            blocks.append(page)

        # A matching aligned last page must be recomputed for logits. Only
        # index this copy if no previous copy survived the allocations above.
        full = len(tokens) // PAGE_SIZE if self.prefix_cache else 0
        for i in range(hits, full):
            edge = self._edge(blocks[i - 1] if i else None, tokens, i * PAGE_SIZE)
            if edge not in self._index:
                page = blocks[i]
                self._index[edge] = page
                self._edges[page] = edge
                self._producer[page] = key
        self.allocations[key] = blocks
        return blocks

    def publish(self, key):
        """Called after P's final sample has fenced all of this prompt's stores."""
        for page in self.allocations[key]:
            if page in self._producer and self._producer[page] == key:
                del self._producer[page]

    def grow(self, key):
        """Append one writable decode page. The caller owns the decode boundary."""
        blocks = self.allocations[key]
        if self.used == self.capacity:
            return False
        page = self._take_page()
        self._refs[page] = 1
        blocks.append(page)
        return True

    def withdraw(self, key):
        """Hide an aborted writer from future lookups, keeping pages pinned.

        Only a producer with no readers can be stopped early. Reuse of these
        physical pages waits for P's cancellation fence or final reply.
        """
        owned = [p for p in self.allocations[key] if self._producer.get(p) == key]
        if any(self._refs[p] != 1 for p in owned):
            raise RuntimeError("cannot cancel a shared prefix writer")
        for page in reversed(owned):
            del self._producer[page]
            del self._index[self._edges.pop(page)]

    def release(self, key):
        blocks = self.allocations[key]
        # A cancelled waiter may drop its read pin before the producer finishes.
        if any(self._producer.get(p) == key for p in blocks):
            raise RuntimeError("cannot release unfinished KV pages")
        del self.allocations[key], self.cached_tokens[key], self.dependencies[key]
        idle = []
        for page in blocks:
            self._refs[page] -= 1
            if not self._refs[page]:
                if page in self._edges:
                    idle.append(page)
                else:
                    self.free.append(page)
        # Simultaneously released descendants must go first, otherwise a
        # recycled parent page number could accidentally match a stale child.
        for page in reversed(idle):
            self._idle[page] = None

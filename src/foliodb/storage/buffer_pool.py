"""Buffer pool: an in-memory cache of disk pages.

Reading a page from disk is thousands of times slower than reading it from
memory, so the pool keeps recently used pages in RAM ("frames") and writes a
page back only when it has changed and has to make room for another page.

Rules every caller must follow
------------------------------
* ``fetch_page`` / ``new_page`` return a ``Frame`` that is *pinned*: the pool
  will not evict it. Call ``unpin_page`` when you are done (or use the
  ``pinned`` / ``new_pinned`` context managers, which do it for you).
* If you change ``frame.data`` you must mark the frame dirty
  (``frame.mark_dirty()`` or ``unpin_page(page_id, is_dirty=True)``).
  Changes to a page that is not marked dirty are silently lost on eviction.
* All access to pages must go through the pool. Changing or freeing pages
  directly on the ``DiskManager`` while the pool has them cached would leave
  stale copies in memory.

Replacement policy: least recently used (LRU) among unpinned frames.
Not thread-safe.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

from ..errors import BufferPoolError, BufferPoolFullError
from .disk_manager import DiskManager


class Frame:
    """One cached page plus the bookkeeping the pool needs."""

    __slots__ = ("page_id", "data", "pin_count", "dirty")

    def __init__(self, page_id: int, data: bytearray) -> None:
        self.page_id = page_id
        self.data = data  # mutate in place; always exactly page_size bytes
        self.pin_count = 0
        self.dirty = False

    def mark_dirty(self) -> None:
        """Record that ``data`` changed and must be written back to disk."""
        self.dirty = True

    def __repr__(self) -> str:
        return (
            f"Frame(page_id={self.page_id}, pin_count={self.pin_count}, "
            f"dirty={self.dirty})"
        )


class BufferPool:
    """Caches up to ``capacity`` pages of a ``DiskManager`` in memory."""

    def __init__(self, disk: DiskManager, capacity: int = 64) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise BufferPoolError(
                f"capacity must be a positive integer, got {capacity!r}"
            )
        self._disk = disk
        self._capacity = capacity
        # Ordered from least recently used (first) to most recently used (last).
        self._frames: "OrderedDict[int, Frame]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._writes = 0
        self._closed = False

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def disk(self) -> DiskManager:
        return self._disk

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def closed(self) -> bool:
        return self._closed

    def is_cached(self, page_id: int) -> bool:
        """True if ``page_id`` currently has a frame in the pool."""
        return page_id in self._frames

    def stats(self) -> Dict[str, int]:
        """Counters useful for tests and for judging cache effectiveness."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "writes": self._writes,
            "cached": len(self._frames),
            "pinned": sum(1 for f in self._frames.values() if f.pin_count > 0),
        }

    # ------------------------------------------------------------------ #
    # Getting and releasing pages
    # ------------------------------------------------------------------ #

    def fetch_page(self, page_id: int) -> Frame:
        """Return the pinned frame for ``page_id``, reading it if necessary."""
        self._ensure_open()
        frame = self._frames.get(page_id)
        if frame is not None:
            self._hits += 1
            self._frames.move_to_end(page_id)
            frame.pin_count += 1
            return frame

        victim = self._pick_victim()  # may raise before we touch the disk
        data = bytearray(self._disk.read_page(page_id))  # validates page_id
        if victim is not None:
            self._evict(victim)
        self._misses += 1
        frame = Frame(page_id, data)
        frame.pin_count = 1
        self._frames[page_id] = frame
        return frame

    def new_page(self) -> Frame:
        """Allocate a zero-filled page on disk and return it pinned."""
        self._ensure_open()
        victim = self._pick_victim()  # fail before allocating anything
        if victim is not None:
            self._evict(victim)
        page_id = self._disk.allocate_page()
        if page_id in self._frames:
            raise BufferPoolError(
                f"page {page_id} was allocated but is still cached: the page "
                f"was freed behind the pool's back"
            )
        frame = Frame(page_id, bytearray(self._disk.page_size))
        frame.pin_count = 1
        self._frames[page_id] = frame
        return frame

    def unpin_page(self, page_id: int, is_dirty: bool = False) -> None:
        """Release one pin on ``page_id``; optionally mark it dirty."""
        self._ensure_open()
        frame = self._frames.get(page_id)
        if frame is None:
            raise BufferPoolError(f"page {page_id} is not in the buffer pool")
        if frame.pin_count == 0:
            raise BufferPoolError(f"page {page_id} is not pinned")
        frame.pin_count -= 1
        if is_dirty:
            frame.dirty = True

    @contextmanager
    def pinned(self, page_id: int) -> Iterator[Frame]:
        """``with pool.pinned(5) as frame:`` fetches and always unpins."""
        frame = self.fetch_page(page_id)
        try:
            yield frame
        finally:
            self.unpin_page(page_id)

    @contextmanager
    def new_pinned(self) -> Iterator[Frame]:
        """``with pool.new_pinned() as frame:`` allocates and always unpins."""
        frame = self.new_page()
        try:
            yield frame
        finally:
            self.unpin_page(frame.page_id)

    def delete_page(self, page_id: int) -> None:
        """Free ``page_id`` on disk and drop it from the pool."""
        self._ensure_open()
        frame = self._frames.get(page_id)
        if frame is not None and frame.pin_count > 0:
            raise BufferPoolError(
                f"cannot delete page {page_id}: it is pinned {frame.pin_count} time(s)"
            )
        # Free on disk first: if that fails, the cached copy is left intact.
        self._disk.deallocate_page(page_id)
        if frame is not None:
            del self._frames[page_id]  # its contents are discarded

    # ------------------------------------------------------------------ #
    # Writing back
    # ------------------------------------------------------------------ #

    def flush_page(self, page_id: int) -> None:
        """Write ``page_id`` to disk if it is cached and dirty."""
        self._ensure_open()
        frame = self._frames.get(page_id)
        if frame is not None and frame.dirty:
            self._write_frame(frame)

    def flush_all(self, sync: bool = True) -> None:
        """Write every dirty page to disk; ``sync`` also forces it to the platter."""
        self._ensure_open()
        for frame in self._frames.values():
            if frame.dirty:
                self._write_frame(frame)
        if sync:
            self._disk.sync()

    def close(self) -> None:
        """Flush everything and shut the pool. The disk manager stays open."""
        if self._closed:
            return
        self.flush_all()
        pinned = sorted(pid for pid, f in self._frames.items() if f.pin_count > 0)
        self._closed = True
        self._frames.clear()
        if pinned:
            raise BufferPoolError(
                f"pool closed while pages {pinned} were still pinned "
                f"(a missing unpin_page?)"
            )

    def __enter__(self) -> "BufferPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.close()
        except BufferPoolError:
            if exc_type is None:  # do not hide the error that is already propagating
                raise

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _ensure_open(self) -> None:
        if self._closed:
            raise BufferPoolError("buffer pool is closed")

    def _pick_victim(self) -> Optional[int]:
        """Return the page to evict, or None if there is a free frame."""
        if len(self._frames) < self._capacity:
            return None
        for page_id, frame in self._frames.items():  # least recently used first
            if frame.pin_count == 0:
                return page_id
        raise BufferPoolFullError(
            f"all {self._capacity} frames are pinned; unpin a page or use a "
            f"larger pool"
        )

    def _evict(self, page_id: int) -> None:
        frame = self._frames[page_id]
        if frame.dirty:
            self._write_frame(frame)  # if this fails the frame stays cached
        del self._frames[page_id]
        self._evictions += 1

    def _write_frame(self, frame: Frame) -> None:
        self._disk.write_page(frame.page_id, frame.data)
        frame.dirty = False
        self._writes += 1
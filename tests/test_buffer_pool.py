"""Buffer pool: fetching, pinning, dirty pages, flushing and eviction."""

import pytest

from foliodb.errors import (
    BufferPoolError,
    BufferPoolFullError,
    FolioDBError,
    InvalidPageError,
)
from foliodb.storage import BufferPool, DiskManager

PAGE = 4096


def fill(frame, byte):
    """Overwrite a frame's page with one repeated byte and mark it dirty."""
    frame.data[:] = bytes([byte]) * len(frame.data)
    frame.mark_dirty()


# --------------------------------------------------------------------- #
# Basics
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("bad", [0, -1, 1.5, "3", None, True])
def test_capacity_must_be_a_positive_int(disk, bad):
    with pytest.raises(BufferPoolError):
        BufferPool(disk, capacity=bad)


def test_pool_errors_belong_to_the_engine_hierarchy():
    assert issubclass(BufferPoolFullError, BufferPoolError)
    assert issubclass(BufferPoolError, FolioDBError)


def test_new_page_is_zeroed_pinned_and_cached(disk):
    pool = BufferPool(disk, capacity=4)
    frame = pool.new_page()
    assert frame.page_id == 1
    assert frame.data == bytearray(PAGE)
    assert frame.pin_count == 1
    assert not frame.dirty
    assert pool.is_cached(1)
    assert disk.page_count == 2


def test_hits_and_misses_are_counted(disk):
    pool = BufferPool(disk, capacity=1)
    a = pool.new_page().page_id
    pool.unpin_page(a)
    pool.fetch_page(a)  # still cached -> hit
    pool.unpin_page(a)
    assert (pool.stats()["hits"], pool.stats()["misses"]) == (1, 0)
    b = pool.new_page().page_id  # evicts a
    pool.unpin_page(b)
    pool.fetch_page(a)  # was evicted -> miss
    pool.unpin_page(a)
    assert (pool.stats()["hits"], pool.stats()["misses"]) == (1, 1)


def test_pin_counts_stack(disk):
    pool = BufferPool(disk, capacity=2)
    pid = pool.new_page().page_id  # pin 1
    pool.fetch_page(pid)  # pin 2
    assert pool.fetch_page(pid).pin_count == 3
    pool.unpin_page(pid)
    pool.unpin_page(pid)
    assert pool.stats()["pinned"] == 1
    pool.unpin_page(pid)
    assert pool.stats()["pinned"] == 0


def test_unpin_errors(disk):
    pool = BufferPool(disk, capacity=2)
    with pytest.raises(BufferPoolError, match="not in the buffer pool"):
        pool.unpin_page(5)
    pid = pool.new_page().page_id
    pool.unpin_page(pid)
    with pytest.raises(BufferPoolError, match="not pinned"):
        pool.unpin_page(pid)


def test_fetching_an_invalid_page_raises_and_evicts_nothing(disk):
    pool = BufferPool(disk, capacity=1)
    pid = pool.new_page().page_id
    pool.unpin_page(pid)
    for bad in (0, 99, -1, "1", None):
        with pytest.raises(InvalidPageError):
            pool.fetch_page(bad)
    assert pool.is_cached(pid)
    assert pool.stats()["evictions"] == 0


# --------------------------------------------------------------------- #
# Dirty pages, flushing and persistence
# --------------------------------------------------------------------- #

def test_changes_survive_flush_and_reopen(db_path):
    with DiskManager(db_path) as disk:
        with BufferPool(disk, capacity=4) as pool:
            with pool.new_pinned() as frame:
                fill(frame, 0xAB)
                pid = frame.page_id
    with DiskManager(db_path) as disk:
        assert disk.read_page(pid) == bytes([0xAB]) * PAGE


def test_changes_without_dirty_flag_are_lost_on_eviction(disk):
    pool = BufferPool(disk, capacity=1)
    frame = pool.new_page()
    first = frame.page_id
    frame.data[:] = bytes([0x77]) * PAGE  # forgot mark_dirty()
    pool.unpin_page(first)
    pool.new_page()  # forces eviction of the first page
    assert not pool.is_cached(first)
    assert disk.read_page(first) == bytes(PAGE)  # change never reached disk


def test_unpin_with_is_dirty_marks_the_frame(disk):
    pool = BufferPool(disk, capacity=2)
    frame = pool.new_page()
    frame.data[:] = bytes([5]) * PAGE
    pool.unpin_page(frame.page_id, is_dirty=True)
    assert frame.dirty
    pool.flush_page(frame.page_id)
    assert disk.read_page(frame.page_id) == bytes([5]) * PAGE
    assert not frame.dirty


def test_dirty_page_is_written_when_evicted(disk):
    pool = BufferPool(disk, capacity=2)
    ids = []
    for byte in (1, 2, 3):
        frame = pool.new_page()
        fill(frame, byte)
        ids.append(frame.page_id)
        pool.unpin_page(frame.page_id)
    assert not pool.is_cached(ids[0])  # oldest was evicted to fit the third
    assert disk.read_page(ids[0]) == bytes([1]) * PAGE
    assert pool.stats()["evictions"] == 1
    assert pool.stats()["writes"] == 1


def test_clean_page_eviction_causes_no_write(disk):
    pool = BufferPool(disk, capacity=1)
    for _ in range(3):
        pool.unpin_page(pool.new_page().page_id)
    assert pool.stats()["evictions"] == 2
    assert pool.stats()["writes"] == 0


def test_flush_page_writes_only_that_page(disk):
    pool = BufferPool(disk, capacity=4)
    a, b = pool.new_page(), pool.new_page()
    fill(a, 0x0A)
    fill(b, 0x0B)
    pool.flush_page(a.page_id)
    assert disk.read_page(a.page_id) == bytes([0x0A]) * PAGE
    assert disk.read_page(b.page_id) == bytes(PAGE)
    assert b.dirty and not a.dirty


def test_flush_page_on_uncached_page_does_nothing(disk):
    pool = BufferPool(disk, capacity=2)
    pool.flush_page(1)
    pool.flush_page(12345)
    assert pool.stats()["writes"] == 0


def test_flush_all_writes_every_dirty_page_even_pinned_ones(disk):
    pool = BufferPool(disk, capacity=4)
    frames = [pool.new_page() for _ in range(3)]  # all still pinned
    for i, frame in enumerate(frames):
        fill(frame, i + 1)
    pool.flush_all()
    for i, frame in enumerate(frames):
        assert disk.read_page(frame.page_id) == bytes([i + 1]) * PAGE
        assert not frame.dirty
    assert pool.stats()["writes"] == 3


def test_flushing_twice_writes_once(disk):
    pool = BufferPool(disk, capacity=2)
    frame = pool.new_page()
    fill(frame, 9)
    pool.flush_all()
    pool.flush_all()
    assert pool.stats()["writes"] == 1


# --------------------------------------------------------------------- #
# Eviction policy
# --------------------------------------------------------------------- #

def test_least_recently_used_page_is_evicted_first(disk):
    pool = BufferPool(disk, capacity=3)
    ids = []
    for _ in range(3):
        pid = pool.new_page().page_id
        pool.unpin_page(pid)
        ids.append(pid)
    pool.fetch_page(ids[0])  # touch the oldest: page 1 is now most recent
    pool.unpin_page(ids[0])
    pool.unpin_page(pool.new_page().page_id)  # needs room
    assert pool.is_cached(ids[0])
    assert not pool.is_cached(ids[1])  # the true least recently used
    assert pool.is_cached(ids[2])


def test_pinned_pages_are_never_evicted(disk):
    pool = BufferPool(disk, capacity=2)
    a = pool.new_page().page_id  # stays pinned
    b = pool.new_page().page_id
    pool.unpin_page(b)
    c = pool.new_page().page_id  # must evict b, not a
    assert pool.is_cached(a) and pool.is_cached(c)
    assert not pool.is_cached(b)


def test_full_pool_of_pinned_pages_raises(disk):
    pool = BufferPool(disk, capacity=2)
    a, b = pool.new_page().page_id, pool.new_page().page_id
    pages_before = disk.page_count
    with pytest.raises(BufferPoolFullError):
        pool.new_page()
    assert disk.page_count == pages_before  # nothing was allocated and leaked
    pool.unpin_page(a)
    pool.unpin_page(b)
    c = pool.new_page()  # works again once something is unpinned
    assert pool.is_cached(c.page_id)


def test_fetch_on_full_pinned_pool_raises(disk):
    pool = BufferPool(disk, capacity=1)
    pid = pool.new_page().page_id
    pool.unpin_page(pid)
    other = pool.new_page().page_id  # evicts pid, stays pinned
    with pytest.raises(BufferPoolFullError):
        pool.fetch_page(pid)
    assert pool.is_cached(other)


def test_evicted_page_is_reread_from_disk(disk):
    pool = BufferPool(disk, capacity=1)
    first = pool.new_page()
    fill(first, 0x42)
    pid = first.page_id
    pool.unpin_page(pid)
    pool.unpin_page(pool.new_page().page_id)  # evicts and writes page 1
    again = pool.fetch_page(pid)
    assert again.data == bytearray([0x42]) * PAGE
    assert pool.stats()["misses"] == 1
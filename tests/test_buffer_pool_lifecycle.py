"""Buffer pool: deleting pages, context managers, closing, and a random stress test."""

import random

import pytest

from foliodb.errors import BufferPoolError, StorageError
from foliodb.storage import BufferPool, DiskManager

PAGE = 4096


def fill(frame, byte):
    """Overwrite a frame's page with one repeated byte and mark it dirty."""
    frame.data[:] = bytes([byte]) * len(frame.data)
    frame.mark_dirty()


# --------------------------------------------------------------------- #
# Deleting pages
# --------------------------------------------------------------------- #

def test_delete_page_frees_it_and_drops_it_from_the_pool(disk):
    pool = BufferPool(disk, capacity=4)
    frame = pool.new_page()
    fill(frame, 0x66)
    pid = frame.page_id
    pool.unpin_page(pid)
    pool.delete_page(pid)
    assert not pool.is_cached(pid)
    assert disk.free_page_ids() == [pid]
    assert pool.stats()["writes"] == 0  # the dirty data was discarded, not written


def test_deleted_page_is_recycled_zeroed(disk):
    pool = BufferPool(disk, capacity=4)
    frame = pool.new_page()
    fill(frame, 0x66)
    pid = frame.page_id
    pool.unpin_page(pid)
    pool.delete_page(pid)
    recycled = pool.new_page()
    assert recycled.page_id == pid
    assert recycled.data == bytearray(PAGE)
    assert not recycled.dirty


def test_cannot_delete_a_pinned_page(disk):
    pool = BufferPool(disk, capacity=2)
    pid = pool.new_page().page_id
    with pytest.raises(BufferPoolError, match="pinned"):
        pool.delete_page(pid)
    assert pool.is_cached(pid)
    assert disk.free_page_ids() == []


def test_failed_delete_keeps_the_cached_copy(disk):
    pool = BufferPool(disk, capacity=2)
    frame = pool.new_page()
    fill(frame, 0x11)
    pid = frame.page_id
    pool.unpin_page(pid)
    disk.catalog_root = pid  # the disk manager refuses to free this page
    with pytest.raises(StorageError):
        pool.delete_page(pid)
    assert pool.is_cached(pid)
    assert frame.dirty and frame.data == bytearray([0x11]) * PAGE


def test_delete_page_that_is_not_cached(disk):
    pool = BufferPool(disk, capacity=1)
    first = pool.new_page().page_id
    pool.unpin_page(first)
    pool.unpin_page(pool.new_page().page_id)  # evicts first
    pool.delete_page(first)
    assert disk.free_page_ids() == [first]


def test_page_freed_behind_the_pools_back_is_detected(disk):
    pool = BufferPool(disk, capacity=4)
    pid = pool.new_page().page_id
    pool.unpin_page(pid)
    disk.deallocate_page(pid)  # breaks the "all access through the pool" rule
    with pytest.raises(BufferPoolError, match="behind the pool"):
        pool.new_page()


# --------------------------------------------------------------------- #
# Context managers and lifecycle
# --------------------------------------------------------------------- #

def test_pinned_context_manager_unpins_even_when_the_body_fails(disk):
    pool = BufferPool(disk, capacity=2)
    pid = pool.new_page().page_id
    pool.unpin_page(pid)
    with pytest.raises(RuntimeError):
        with pool.pinned(pid) as frame:
            assert frame.pin_count == 1
            raise RuntimeError("boom")
    assert pool.stats()["pinned"] == 0


def test_new_pinned_context_manager(disk):
    pool = BufferPool(disk, capacity=2)
    with pool.new_pinned() as frame:
        assert frame.pin_count == 1
        pid = frame.page_id
    assert pool.stats()["pinned"] == 0
    assert pool.is_cached(pid)


def test_close_flushes_and_is_idempotent(disk):
    pool = BufferPool(disk, capacity=2)
    with pool.new_pinned() as frame:
        fill(frame, 0x33)
        pid = frame.page_id
    pool.close()
    pool.close()
    assert pool.closed
    assert disk.read_page(pid) == bytes([0x33]) * PAGE
    assert not disk.closed  # the pool does not own the disk manager


def test_operations_after_close_fail(disk):
    pool = BufferPool(disk, capacity=2)
    pool.close()
    for call in (
        lambda: pool.new_page(),
        lambda: pool.fetch_page(1),
        lambda: pool.unpin_page(1),
        lambda: pool.flush_page(1),
        lambda: pool.flush_all(),
        lambda: pool.delete_page(1),
    ):
        with pytest.raises(BufferPoolError, match="closed"):
            call()


def test_close_reports_leaked_pins_but_still_saves_data(disk):
    pool = BufferPool(disk, capacity=2)
    frame = pool.new_page()  # never unpinned
    fill(frame, 0x55)
    with pytest.raises(BufferPoolError, match="still pinned"):
        pool.close()
    assert pool.closed
    assert disk.read_page(frame.page_id) == bytes([0x55]) * PAGE


def test_with_block_does_not_hide_the_original_error(disk):
    with pytest.raises(RuntimeError):
        with BufferPool(disk, capacity=2) as pool:
            pool.new_page()  # leaked pin would normally raise on close
            raise RuntimeError("the real problem")


# --------------------------------------------------------------------- #
# Randomised comparison against a plain dict
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_workload_matches_a_simple_model(db_path, seed):
    rng = random.Random(seed)
    model = {}  # page_id -> expected byte value
    with DiskManager(db_path, page_size=512) as disk:
        with BufferPool(disk, capacity=5) as pool:
            for _ in range(2500):
                action = rng.random()
                if action < 0.15 or not model:
                    with pool.new_pinned() as frame:
                        value = rng.randrange(256)
                        fill(frame, value)
                        model[frame.page_id] = value
                elif action < 0.55:
                    pid = rng.choice(list(model))
                    with pool.pinned(pid) as frame:
                        value = rng.randrange(256)
                        fill(frame, value)
                        model[pid] = value
                elif action < 0.65:
                    pid = rng.choice(list(model))
                    pool.delete_page(pid)
                    del model[pid]
                elif action < 0.70:
                    pool.flush_all()
                else:
                    pid = rng.choice(list(model))
                    with pool.pinned(pid) as frame:
                        assert frame.data == bytearray([model[pid]]) * 512
                assert pool.stats()["pinned"] == 0
            assert pool.stats()["evictions"] > 0  # the pool really was under pressure
    with DiskManager(db_path) as disk:  # everything must have reached the file
        for pid, value in model.items():
            assert disk.read_page(pid) == bytes([value]) * 512
        assert sorted(disk.free_page_ids()) == sorted(
            set(range(1, disk.page_count)) - set(model)
        )
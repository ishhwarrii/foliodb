import random

import pytest

from foliodb.errors import BufferPoolError, BufferPoolFullError, InvalidPageError
from foliodb.storage import BufferPool, DiskManager

PAGE = 512


@pytest.fixture
def disk(tmp_path):
    with DiskManager(tmp_path / "pool.fdb", page_size=PAGE) as manager:
        yield manager


def make_pages(pool, count):
    ids = []
    for i in range(count):
        with pool.new_pinned() as frame:
            frame.data[:] = bytes([i + 1]) * PAGE
            frame.mark_dirty()
            ids.append(frame.page_id)
    return ids


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True, "4"])
def test_rejects_bad_capacity(disk, capacity):
    with pytest.raises(BufferPoolError):
        BufferPool(disk, capacity)


def test_new_page_is_pinned_and_zeroed(disk):
    pool = BufferPool(disk, 2)
    frame = pool.new_page()
    assert frame.pin_count == 1
    assert frame.data == bytearray(PAGE)
    assert not frame.dirty


def test_second_fetch_is_a_hit(disk):
    pool = BufferPool(disk, 2)
    [page] = make_pages(pool, 1)
    first = pool.fetch_page(page)
    second = pool.fetch_page(page)
    assert first is second
    assert first.pin_count == 2
    assert pool.stats()["hits"] == 2


def test_evicts_least_recently_used(disk):
    pool = BufferPool(disk, 2)
    a, b = make_pages(pool, 2)
    with pool.pinned(a):
        pass
    [c] = make_pages(pool, 1)
    assert pool.is_cached(a)
    assert pool.is_cached(c)
    assert not pool.is_cached(b)


def test_dirty_page_is_written_on_eviction(disk):
    pool = BufferPool(disk, 1)
    a, _ = make_pages(pool, 2)
    assert disk.read_page(a) == bytes([1]) * PAGE


def test_change_without_mark_dirty_is_lost(disk):
    pool = BufferPool(disk, 1)
    [a] = make_pages(pool, 1)
    pool.flush_all()
    with pool.pinned(a) as frame:
        frame.data[0] = 99
    make_pages(pool, 1)
    with pool.pinned(a) as frame:
        assert frame.data[0] == 1


def test_unpin_can_mark_dirty(disk):
    pool = BufferPool(disk, 2)
    [a] = make_pages(pool, 1)
    pool.flush_all()
    frame = pool.fetch_page(a)
    frame.data[0] = 42
    pool.unpin_page(a, is_dirty=True)
    pool.flush_page(a)
    assert disk.read_page(a)[0] == 42


def test_pinned_page_is_never_evicted(disk):
    pool = BufferPool(disk, 2)
    a, b = make_pages(pool, 2)
    pool.fetch_page(a)
    make_pages(pool, 3)
    assert pool.is_cached(a)
    assert not pool.is_cached(b)


def test_full_pool_fetch_raises(disk):
    pool = BufferPool(disk, 1)
    a, b = make_pages(pool, 2)
    pool.fetch_page(a)
    with pytest.raises(BufferPoolFullError):
        pool.fetch_page(b)


def test_full_pool_new_page_does_not_leak(disk):
    pool = BufferPool(disk, 1)
    pool.new_page()
    before = disk.page_count
    with pytest.raises(BufferPoolFullError):
        pool.new_page()
    assert disk.page_count == before


def test_bad_fetch_evicts_nothing(disk):
    pool = BufferPool(disk, 1)
    [a] = make_pages(pool, 1)
    with pytest.raises(InvalidPageError):
        pool.fetch_page(999)
    assert pool.is_cached(a)
    assert pool.stats()["evictions"] == 0


def test_unpin_unknown_page(disk):
    with pytest.raises(BufferPoolError):
        BufferPool(disk, 1).unpin_page(5)


def test_double_unpin(disk):
    pool = BufferPool(disk, 1)
    [a] = make_pages(pool, 1)
    with pytest.raises(BufferPoolError):
        pool.unpin_page(a)


def test_context_manager_unpins_on_error(disk):
    pool = BufferPool(disk, 1)
    [a] = make_pages(pool, 1)
    with pytest.raises(RuntimeError):
        with pool.pinned(a):
            raise RuntimeError
    assert pool.stats()["pinned"] == 0


def test_delete_page_frees_it(disk):
    pool = BufferPool(disk, 2)
    [a] = make_pages(pool, 1)
    pool.delete_page(a)
    assert not pool.is_cached(a)
    assert a in disk.free_page_ids()


def test_delete_pinned_page_fails(disk):
    pool = BufferPool(disk, 2)
    frame = pool.new_page()
    with pytest.raises(BufferPoolError):
        pool.delete_page(frame.page_id)
    assert pool.is_cached(frame.page_id)


def test_reused_page_comes_back_zeroed(disk):
    pool = BufferPool(disk, 2)
    [a] = make_pages(pool, 1)
    pool.delete_page(a)
    frame = pool.new_page()
    assert frame.page_id == a
    assert frame.data == bytearray(PAGE)


def test_flush_all_writes_pinned_pages(disk):
    pool = BufferPool(disk, 2)
    frame = pool.new_page()
    frame.data[0] = 7
    frame.mark_dirty()
    pool.flush_all()
    assert disk.read_page(frame.page_id)[0] == 7
    assert not frame.dirty


def test_data_survives_reopen(tmp_path):
    path = tmp_path / "reopen.fdb"
    with DiskManager(path, page_size=PAGE) as disk, BufferPool(disk, 2) as pool:
        ids = make_pages(pool, 5)
    with DiskManager(path) as disk, BufferPool(disk, 2) as pool:
        for i, page in enumerate(ids):
            with pool.pinned(page) as frame:
                assert frame.data == bytes([i + 1]) * PAGE


def test_close_reports_pinned_pages(disk):
    pool = BufferPool(disk, 2)
    pool.new_page()
    with pytest.raises(BufferPoolError):
        pool.close()
    assert pool.closed


def test_close_twice_then_use(disk):
    pool = BufferPool(disk, 2)
    pool.close()
    pool.close()
    with pytest.raises(BufferPoolError):
        pool.new_page()


def test_exit_keeps_original_error(disk):
    with pytest.raises(RuntimeError):
        with BufferPool(disk, 2) as pool:
            pool.new_page()
            raise RuntimeError


@pytest.mark.parametrize("seed", range(5))
def test_random_operations_match_a_dict(disk, seed):
    rng = random.Random(seed)
    pool = BufferPool(disk, 4)
    model = {}
    for _ in range(500):
        action = rng.choice(["new", "read", "write", "delete", "flush"])
        if action == "new" or not model:
            with pool.new_pinned() as frame:
                model[frame.page_id] = bytes(PAGE)
            continue
        page = rng.choice(list(model))
        if action == "read":
            with pool.pinned(page) as frame:
                assert bytes(frame.data) == model[page]
        elif action == "write":
            with pool.pinned(page) as frame:
                frame.data[:] = bytes([rng.randrange(256)]) * PAGE
                frame.mark_dirty()
                model[page] = bytes(frame.data)
        elif action == "delete":
            pool.delete_page(page)
            del model[page]
        else:
            pool.flush_page(page)
    pool.flush_all()
    for page, expected in model.items():
        assert disk.read_page(page) == expected

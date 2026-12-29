"""Slotted page: change notifications, integrity checks, persistence, stress test."""

import random

import pytest

from foliodb.errors import (
    CorruptDatabaseError,
    InvalidSlotError,
    PageFullError,
    StorageError,
)
from foliodb.storage import BufferPool, DiskManager, SlottedPage

SIZE = 512


# --------------------------------------------------------------------- #
# on_change notifications
# --------------------------------------------------------------------- #

class Counter:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1


def test_every_successful_change_notifies_once():
    counter = Counter()
    page = SlottedPage.format(bytearray(SIZE), on_change=counter)
    assert counter.calls == 1  # formatting changed the page
    slot = page.insert(b"abc")
    assert counter.calls == 2
    page.update(slot, b"abcdef")
    assert counter.calls == 3
    page.update(slot, b"a")
    assert counter.calls == 4
    page.compact()
    assert counter.calls == 5
    page.next_page = 7
    assert counter.calls == 6
    page.delete(slot)
    assert counter.calls == 7


def test_reads_and_failed_changes_do_not_notify():
    counter = Counter()
    page = SlottedPage.format(bytearray(SIZE), on_change=counter)
    slot = page.insert(b"x" * 400)
    before = counter.calls
    page.get(slot)
    list(page.records())
    page.free_space()
    page.is_live(slot)
    page.check_integrity()
    for action in (
        lambda: page.insert(b"y" * 300),
        lambda: page.update(slot, b"z" * 600),
        lambda: page.delete(5),
        lambda: page.get(5),
    ):
        with pytest.raises(StorageError):
            action()
    assert counter.calls == before


# --------------------------------------------------------------------- #
# next_page
# --------------------------------------------------------------------- #

def test_next_page_roundtrip_and_validation():
    page = SlottedPage.format(bytearray(SIZE))
    page.next_page = 123456789
    assert page.next_page == 123456789
    assert SlottedPage(page._data).next_page == 123456789
    for bad in (-1, 1.5, "3", None, True):
        with pytest.raises(StorageError):
            page.next_page = bad
    assert page.next_page == 123456789


def test_next_page_survives_other_changes():
    page = SlottedPage.format(bytearray(SIZE))
    page.next_page = 9
    slot = page.insert(b"data")
    page.update(slot, b"other data")
    page.compact()
    page.delete(slot)
    assert page.next_page == 9


# --------------------------------------------------------------------- #
# Integrity checking
# --------------------------------------------------------------------- #

def make_page():
    page = SlottedPage.format(bytearray(SIZE))
    for i in range(4):
        page.insert(bytes([i + 1]) * 50)
    return page


def test_overlapping_records_are_detected():
    page = make_page()
    offset_0, _ = page._get_slot(0)
    page._set_slot(1, offset_0, 50)  # slot 1 now claims slot 0's bytes
    with pytest.raises(CorruptDatabaseError, match="overlap"):
        page.check_integrity()


def test_slot_pointing_outside_the_page_is_detected():
    page = make_page()
    page._set_slot(2, SIZE - 10, 50)  # runs off the end
    with pytest.raises(CorruptDatabaseError):
        page.check_integrity()
    with pytest.raises(CorruptDatabaseError):
        page.get(2)


def test_slot_pointing_into_the_directory_is_detected():
    page = make_page()
    page._set_slot(0, 20, 10)  # inside the header/slot area, not the data area
    with pytest.raises(CorruptDatabaseError):
        page.check_integrity()
    with pytest.raises(CorruptDatabaseError):
        page.get(0)


def test_dead_slot_with_a_length_is_detected():
    page = make_page()
    page._set_slot(1, 0, 5)
    with pytest.raises(CorruptDatabaseError, match="dead slot"):
        page.check_integrity()


def test_healthy_page_passes_the_integrity_check():
    make_page().check_integrity()


# --------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------- #

def test_page_bytes_can_be_copied_and_reopened():
    page = make_page()
    page.delete(1)
    copy = SlottedPage(bytearray(bytes(page._data)))
    assert list(copy.records()) == list(page.records())
    assert copy.free_space() == page.free_space()


def test_slotted_page_through_the_buffer_pool_and_a_restart(db_path):
    with DiskManager(db_path) as disk:
        with BufferPool(disk, capacity=2) as pool:
            frame = pool.new_page()
            page = SlottedPage.format(frame.data, on_change=frame.mark_dirty)
            first = page.insert(b"hello folio")
            second = page.insert(b"second record")
            page.delete(first)
            third = page.insert(b"third")
            assert third == first  # the dead slot was reused
            pid = frame.page_id
            pool.unpin_page(pid)  # no explicit dirty flag: on_change did that
    with DiskManager(db_path) as disk:
        with BufferPool(disk, capacity=2) as pool:
            with pool.pinned(pid) as frame:
                page = SlottedPage(frame.data, on_change=frame.mark_dirty)
                assert dict(page.records()) == {0: b"third", 1: b"second record"}
                page.check_integrity()


def test_many_pages_survive_eviction(db_path):
    with DiskManager(db_path) as disk:
        with BufferPool(disk, capacity=3) as pool:
            ids = []
            for n in range(10):
                with pool.new_pinned() as frame:
                    page = SlottedPage.format(frame.data, on_change=frame.mark_dirty)
                    for i in range(5):
                        page.insert(f"page {n} record {i}".encode())
                    ids.append(frame.page_id)
            assert pool.stats()["evictions"] >= 7
            for n, pid in enumerate(ids):
                with pool.pinned(pid) as frame:
                    page = SlottedPage(frame.data)
                    expected = [f"page {n} record {i}".encode() for i in range(5)]
                    assert [r for _, r in page.records()] == expected


# --------------------------------------------------------------------- #
# Randomised comparison against a plain dict
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_random_operations_match_a_simple_model(seed):
    rng = random.Random(seed)
    page = SlottedPage.format(bytearray(SIZE))
    model = {}  # slot -> bytes
    full_events = 0

    def random_record():
        length = rng.choice([0, 1, 5, 20, 20, 60, 120, 300])
        return bytes([rng.randrange(256)]) * length

    for _ in range(4000):
        action = rng.random()
        if action < 0.40:
            record = random_record()
            fits = page.can_insert(len(record))
            try:
                slot = page.insert(record)
            except PageFullError:
                full_events += 1
                assert not fits
            else:
                assert fits
                assert slot not in model
                model[slot] = record
        elif action < 0.60 and model:
            slot = rng.choice(list(model))
            page.delete(slot)
            del model[slot]
        elif action < 0.85 and model:
            slot = rng.choice(list(model))
            record = random_record()
            try:
                page.update(slot, record)
            except PageFullError:
                full_events += 1
            else:
                model[slot] = record
        elif action < 0.90:
            page.compact()
        elif model:
            slot = rng.choice(list(model))
            assert page.get(slot) == model[slot]

        assert page.live_count == len(model)
    page.check_integrity()
    assert dict(page.records()) == model
    assert full_events > 0  # the page really did fill up during the run
    for slot in range(page.slot_count + 3):
        if slot not in model:
            assert not page.is_live(slot)
            with pytest.raises(InvalidSlotError):
                page.get(slot)
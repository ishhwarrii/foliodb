"""Slotted page: inserting, reading, deleting, filling up and compacting."""

import pytest

from foliodb.errors import (
    CorruptDatabaseError,
    InvalidSlotError,
    PageFullError,
    RecordTooLargeError,
    StorageError,
)
from foliodb.storage import SlottedPage

SIZE = 512


@pytest.fixture
def page():
    return SlottedPage.format(bytearray(SIZE))


# --------------------------------------------------------------------- #
# Creating and opening pages
# --------------------------------------------------------------------- #

def test_formatted_page_is_empty(page):
    assert page.slot_count == 0
    assert page.live_count == 0
    assert page.next_page == 0
    assert list(page.records()) == []
    assert page.max_record_size == SIZE - 16 - 4
    assert page.free_space() == page.max_record_size
    page.check_integrity()


def test_format_erases_old_contents():
    buf = bytearray(b"\xAB" * SIZE)
    page = SlottedPage.format(buf)
    assert page.live_count == 0
    assert 0xAB not in buf


def test_unformatted_page_is_refused():
    with pytest.raises(CorruptDatabaseError, match="format"):
        SlottedPage(bytearray(SIZE))


def test_buffer_must_be_a_bytearray_of_a_sane_size():
    with pytest.raises(StorageError):
        SlottedPage(bytes(SIZE))
    with pytest.raises(StorageError):
        SlottedPage.format(bytes(SIZE))
    for bad in (0, 100, 511, 1000, 65536):
        with pytest.raises(StorageError):
            SlottedPage.format(bytearray(bad))


@pytest.mark.parametrize("size", [512, 1024, 4096, 32768])
def test_all_supported_sizes_work(size):
    page = SlottedPage.format(bytearray(size))
    slot = page.insert(b"hello")
    assert page.get(slot) == b"hello"
    # header + one slot + 5 data bytes used; the next record needs its own slot too
    assert page.free_space() == size - 16 - 4 - 5 - 4
    full = SlottedPage.format(bytearray(size))
    full.insert(b"z" * full.max_record_size)
    assert full.free_space() == 0
    full.check_integrity()


def test_inconsistent_header_is_detected():
    buf = bytearray(SIZE)
    SlottedPage.format(buf)
    buf[2:4] = (200).to_bytes(2, "little")  # 200 slots cannot fit
    with pytest.raises(CorruptDatabaseError):
        SlottedPage(buf)


# --------------------------------------------------------------------- #
# Insert and get
# --------------------------------------------------------------------- #

def test_insert_returns_sequential_slots_and_get_roundtrips(page):
    slots = [page.insert(f"record {i}".encode()) for i in range(5)]
    assert slots == [0, 1, 2, 3, 4]
    for i, slot in enumerate(slots):
        assert page.get(slot) == f"record {i}".encode()
    assert page.live_count == 5


def test_records_come_back_as_copies(page):
    slot = page.insert(b"abc")
    copy = page.get(slot)
    page.update(slot, b"xyz")
    assert copy == b"abc"


def test_empty_record_is_allowed_and_live(page):
    slot = page.insert(b"")
    assert page.is_live(slot)
    assert page.get(slot) == b""
    page.delete(slot)
    assert not page.is_live(slot)


def test_bytes_like_inputs_accepted_and_others_rejected(page):
    assert page.get(page.insert(bytearray(b"ba"))) == b"ba"
    assert page.get(page.insert(memoryview(b"mv"))) == b"mv"
    for bad in ("text", 5, None, [1, 2]):
        with pytest.raises(StorageError):
            page.insert(bad)
    assert page.live_count == 2


def test_records_iterates_live_records_in_slot_order(page):
    for text in (b"a", b"b", b"c", b"d"):
        page.insert(text)
    page.delete(1)
    assert list(page.records()) == [(0, b"a"), (2, b"c"), (3, b"d")]


@pytest.mark.parametrize("bad", [-1, 3, 99, 1.0, "0", None, True])
def test_get_with_invalid_slot_raises(page, bad):
    for text in (b"x", b"y", b"z"):  # valid slots are 0, 1 and 2
        page.insert(text)
    with pytest.raises(InvalidSlotError):
        page.get(bad)


# --------------------------------------------------------------------- #
# Delete
# --------------------------------------------------------------------- #

def test_deleted_record_cannot_be_read_or_deleted_again(page):
    a, b, c = page.insert(b"keep"), page.insert(b"drop"), page.insert(b"also keep")
    page.delete(b)
    with pytest.raises(InvalidSlotError, match="deleted"):
        page.get(b)
    with pytest.raises(InvalidSlotError):
        page.delete(b)
    assert page.get(a) == b"keep" and page.get(c) == b"also keep"


def test_slot_numbers_of_other_records_never_change(page):
    slots = [page.insert(bytes([65 + i]) * 10) for i in range(6)]
    page.delete(slots[1])
    page.delete(slots[3])
    page.compact()
    for i in (0, 2, 4, 5):
        assert page.get(slots[i]) == bytes([65 + i]) * 10


def test_dead_slot_is_reused_by_the_next_insert(page):
    for i in range(4):
        page.insert(bytes([i]) * 5)
    page.delete(1)
    assert page.insert(b"new") == 1
    assert page.slot_count == 4
    assert page.get(1) == b"new"


def test_trailing_dead_slots_are_trimmed(page):
    for i in range(4):
        page.insert(b"r")
    page.delete(3)
    assert page.slot_count == 3
    page.delete(1)  # middle: cannot trim yet
    assert page.slot_count == 3
    page.delete(2)  # now slots 1 and 2 are both dead at the end
    assert page.slot_count == 1


def test_deleting_everything_resets_the_page(page):
    slots = [page.insert(b"x" * 20) for _ in range(5)]
    for slot in slots:
        page.delete(slot)
    assert page.slot_count == 0
    assert page.free_space() == page.max_record_size
    page.check_integrity()


# --------------------------------------------------------------------- #
# Running out of space
# --------------------------------------------------------------------- #

def test_largest_possible_record_fits_an_empty_page(page):
    slot = page.insert(b"z" * page.max_record_size)
    assert page.get(slot) == b"z" * page.max_record_size
    assert page.free_space() == 0
    with pytest.raises(PageFullError):
        page.insert(b"")  # needs a new slot entry and there is no room for it


def test_record_larger_than_a_page_can_ever_hold(page):
    with pytest.raises(RecordTooLargeError):
        page.insert(b"z" * (page.max_record_size + 1))
    assert page.live_count == 0
    assert not issubclass(RecordTooLargeError, PageFullError)


def test_filling_the_page_until_it_is_full(page):
    count = 0
    while True:
        try:
            page.insert(b"x" * 20)
        except PageFullError:
            break
        count += 1
    assert count == (SIZE - 16) // (20 + 4)
    assert page.live_count == count
    page.check_integrity()


def test_free_space_predicts_exactly_what_fits(page):
    page.insert(b"a" * 100)
    page.insert(b"b" * 50)
    room = page.free_space()
    slot = page.insert(b"c" * room)  # exactly fits
    assert page.get(slot) == b"c" * room
    assert page.free_space() == 0
    with pytest.raises(PageFullError):
        page.insert(b"d")


def test_failed_insert_leaves_the_page_unchanged(page):
    page.insert(b"a" * 200)
    snapshot = bytes(page._data)
    with pytest.raises(PageFullError):
        page.insert(b"b" * 400)
    assert bytes(page._data) == snapshot


# --------------------------------------------------------------------- #
# Compaction
# --------------------------------------------------------------------- #

def test_insert_compacts_automatically_when_space_is_fragmented(page):
    slots = [page.insert(bytes([i]) * 100) for i in range(4)]  # 4 * 100 of 492
    page.delete(slots[0])
    page.delete(slots[2])  # 200 bytes free, but in two separate holes
    big = page.insert(b"B" * 190)  # needs both holes merged
    assert page.get(big) == b"B" * 190
    assert page.get(slots[1]) == bytes([1]) * 100
    assert page.get(slots[3]) == bytes([3]) * 100
    page.check_integrity()


def test_compact_is_idempotent_and_keeps_data(page):
    slots = [page.insert(bytes([i]) * 30) for i in range(8)]
    page.delete(slots[2])
    page.delete(slots[5])
    page.compact()
    after_first = bytes(page._data)
    page.compact()
    assert bytes(page._data) == after_first
    for i in (0, 1, 3, 4, 6, 7):
        assert page.get(slots[i]) == bytes([i]) * 30
    page.check_integrity()


# --------------------------------------------------------------------- #
# Update
# --------------------------------------------------------------------- #

def test_update_to_a_shorter_record_in_place(page):
    slot = page.insert(b"long record here")
    page.update(slot, b"short")
    assert page.get(slot) == b"short"
    page.check_integrity()


def test_update_to_the_same_length(page):
    slot = page.insert(b"aaaa")
    page.update(slot, b"bbbb")
    assert page.get(slot) == b"bbbb"


def test_update_to_a_longer_record(page):
    first, second = page.insert(b"one"), page.insert(b"two")
    page.update(first, b"one but much longer now")
    assert page.get(first) == b"one but much longer now"
    assert page.get(second) == b"two"
    page.check_integrity()


def test_update_that_needs_compaction(page):
    slots = [page.insert(bytes([i]) * 100) for i in range(4)]
    page.delete(slots[0])  # 100-byte hole at the front of the data area
    page.update(slots[3], b"Z" * 180)  # only fits after the hole is reclaimed
    assert page.get(slots[3]) == b"Z" * 180
    assert page.get(slots[1]) == bytes([1]) * 100
    assert page.get(slots[2]) == bytes([2]) * 100
    page.check_integrity()


def test_update_that_does_not_fit_changes_nothing(page):
    a = page.insert(b"a" * 200)
    b = page.insert(b"b" * 200)
    snapshot = bytes(page._data)
    with pytest.raises(PageFullError):
        page.update(a, b"A" * 300)  # only 288 bytes could ever be made available
    assert bytes(page._data) == snapshot
    assert page.get(a) == b"a" * 200 and page.get(b) == b"b" * 200


def test_update_errors(page):
    slot = page.insert(b"x")
    page.delete(slot)
    with pytest.raises(InvalidSlotError):
        page.update(slot, b"y")
    with pytest.raises(InvalidSlotError):
        page.update(5, b"y")
    live = page.insert(b"x")
    with pytest.raises(RecordTooLargeError):
        page.update(live, b"x" * 1000)
    with pytest.raises(StorageError):
        page.update(live, "text")
    assert page.get(live) == b"x"


def test_update_to_empty_and_back(page):
    slot = page.insert(b"data")
    page.update(slot, b"")
    assert page.get(slot) == b""
    page.update(slot, b"data again")
    assert page.get(slot) == b"data again"


# --------------------------------------------------------------------- #
# can_insert
# --------------------------------------------------------------------- #

def test_can_insert_matches_what_insert_actually_does(page):
    assert page.can_insert(0)
    assert page.can_insert(page.max_record_size)
    assert not page.can_insert(page.max_record_size + 1)
    page.insert(b"x" * 300)
    room = page.free_space()
    assert page.can_insert(room)
    assert not page.can_insert(room + 1)
    page.insert(b"y" * room)
    assert page.free_space() == 0
    assert not page.can_insert(0)  # even an empty record needs a slot entry


def test_can_insert_counts_a_reusable_dead_slot(page):
    page.insert(b"a" * 100)
    page.insert(b"b" * 100)
    page.insert(b"c" * 100)
    page.insert(b"d" * 180)
    page.delete(1)  # leaves a dead slot in the middle
    spare = 512 - 16 - 4 * 4 - (100 + 100 + 180)
    assert page.can_insert(spare)  # no new slot entry is needed
    assert not page.can_insert(spare + 1)


@pytest.mark.parametrize("bad", [-1, 1.5, "3", None, True])
def test_can_insert_rejects_bad_lengths(page, bad):
    with pytest.raises(StorageError):
        page.can_insert(bad)


def test_growing_update_may_reuse_the_records_own_space(page):
    a = page.insert(b"a" * 200)
    b = page.insert(b"b" * 270)
    assert page.free_space() < 20  # almost full: only the growth itself is spare
    page.update(a, b"A" * 215)  # 215 > free space, but the old 200 bytes are reusable
    assert page.get(a) == b"A" * 215
    assert page.get(b) == b"b" * 270
    page.check_integrity()
"""Slotted page: many variable-length records inside one fixed-size page.

Layout (little-endian), for a page of ``size`` bytes::

    0                16                   16 + 4*slot_count        free_end        size
    +----------------+-----------------------+------ free ------+--------------------+
    | header (16 B)  | slot directory  ----> |                   | <---- record data  |
    +----------------+-----------------------+-------------------+--------------------+

Header::

    offset  size  field
    0       1     page_type    always 1 (slotted page)
    1       1     reserved     0
    2       2     slot_count   number of entries in the slot directory
    4       2     free_end     offset where the record data area begins
    6       2     reserved     0
    8       8     next_page    page id of the next page in a chain, 0 if none

Each slot is 4 bytes: ``offset`` (u16) and ``length`` (u16) of one record.
A slot with offset 0 is *dead* (its record was deleted). Slot numbers never
change while a record lives, so ``(page_id, slot)`` can serve as a record id.

The directory grows up from the header and the record data grows down from the
end of the page; the gap between them is the free space. Deleting a record
leaves a hole in the data area; ``compact`` (called automatically when needed)
squeezes the holes out without changing any slot number.

Pages of up to 32768 bytes are supported, because offsets are stored in 16 bits.
"""

from __future__ import annotations

import struct
from typing import Callable, Iterator, List, Optional, Tuple, Union

from ..errors import (
    CorruptDatabaseError,
    InvalidSlotError,
    PageFullError,
    RecordTooLargeError,
    StorageError,
)

PAGE_TYPE_SLOTTED = 1
HEADER_SIZE = 16
SLOT_SIZE = 4
MIN_PAGE_SIZE = 512
MAX_PAGE_SIZE = 32768

_U16 = struct.Struct("<H")
_U64 = struct.Struct("<Q")
_SLOT = struct.Struct("<HH")

_OFF_TYPE = 0
_OFF_SLOT_COUNT = 2
_OFF_FREE_END = 4
_OFF_NEXT_PAGE = 8

BytesLike = Union[bytes, bytearray, memoryview]


def _check_size(size: int) -> None:
    if size < MIN_PAGE_SIZE or size > MAX_PAGE_SIZE or size & (size - 1):
        raise StorageError(
            f"slotted pages need a page size that is a power of two between "
            f"{MIN_PAGE_SIZE} and {MAX_PAGE_SIZE}, got {size}"
        )


class SlottedPage:
    """A view over one page buffer that stores variable-length records.

    ``data`` is the page's ``bytearray`` (for example ``frame.data`` from the
    buffer pool); all changes are made in place. ``on_change`` is called after
    every successful modification, so pass ``frame.mark_dirty`` to make sure
    the buffer pool writes the page back.
    """

    def __init__(
        self,
        data: bytearray,
        on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        if not isinstance(data, bytearray):
            raise StorageError(
                f"page buffer must be a bytearray, got {type(data).__name__}"
            )
        _check_size(len(data))
        self._data = data
        self._size = len(data)
        self._on_change = on_change

        page_type = data[_OFF_TYPE]
        if page_type != PAGE_TYPE_SLOTTED:
            raise CorruptDatabaseError(
                f"page is not a slotted page (page type byte is {page_type}); "
                f"call SlottedPage.format() on a new page first"
            )
        directory_end = HEADER_SIZE + self.slot_count * SLOT_SIZE
        if not (directory_end <= self._free_end <= self._size):
            raise CorruptDatabaseError(
                f"slotted page header is inconsistent: {self.slot_count} slots, "
                f"free_end={self._free_end}, page size={self._size}"
            )

    @classmethod
    def format(
        cls,
        data: bytearray,
        on_change: Optional[Callable[[], None]] = None,
    ) -> "SlottedPage":
        """Turn ``data`` into an empty slotted page (erasing its contents)."""
        if not isinstance(data, bytearray):
            raise StorageError(
                f"page buffer must be a bytearray, got {type(data).__name__}"
            )
        size = len(data)
        _check_size(size)
        data[:] = bytes(size)
        data[_OFF_TYPE] = PAGE_TYPE_SLOTTED
        _U16.pack_into(data, _OFF_FREE_END, size)
        page = cls(data, on_change)
        page._changed()
        return page

    # ------------------------------------------------------------------ #
    # Information
    # ------------------------------------------------------------------ #

    @property
    def slot_count(self) -> int:
        """Entries in the slot directory, live or dead."""
        return _U16.unpack_from(self._data, _OFF_SLOT_COUNT)[0]

    @property
    def live_count(self) -> int:
        """Number of records currently stored."""
        return sum(1 for slot in range(self.slot_count) if self.is_live(slot))

    @property
    def max_record_size(self) -> int:
        """Largest record an empty page of this size can hold."""
        return self._size - HEADER_SIZE - SLOT_SIZE

    @property
    def next_page(self) -> int:
        """Page id of the next page in a chain, or 0 for none."""
        return _U64.unpack_from(self._data, _OFF_NEXT_PAGE)[0]

    @next_page.setter
    def next_page(self, page_id: int) -> None:
        if not isinstance(page_id, int) or isinstance(page_id, bool) or page_id < 0:
            raise StorageError(f"next_page must be a non-negative int, got {page_id!r}")
        _U64.pack_into(self._data, _OFF_NEXT_PAGE, page_id)
        self._changed()

    def free_space(self) -> int:
        """Size of the largest record that could be inserted right now."""
        spare = self._total_free()
        if self._first_dead_slot() is None:
            spare -= SLOT_SIZE  # a brand-new slot entry would be needed
        return max(0, min(spare, self.max_record_size))

    def can_insert(self, length: int) -> bool:
        """True if a record of ``length`` bytes would fit in this page right now."""
        if not isinstance(length, int) or isinstance(length, bool) or length < 0:
            raise StorageError(f"length must be a non-negative int, got {length!r}")
        if length > self.max_record_size:
            return False
        needed = length + (0 if self._first_dead_slot() is not None else SLOT_SIZE)
        return needed <= self._total_free()

    def is_live(self, slot: int) -> bool:
        """True if ``slot`` currently holds a record."""
        self._check_slot_type(slot)
        if slot < 0 or slot >= self.slot_count:
            return False
        return self._get_slot(slot)[0] != 0

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #

    def get(self, slot: int) -> bytes:
        """Return a copy of the record stored in ``slot``."""
        offset, length = self._live_slot(slot)
        return bytes(self._data[offset : offset + length])

    def records(self) -> Iterator[Tuple[int, bytes]]:
        """Yield ``(slot, record)`` for every live record, in slot order."""
        for slot in range(self.slot_count):
            offset, length = self._get_slot(slot)
            if offset != 0:
                yield slot, self.get(slot)

    # ------------------------------------------------------------------ #
    # Changing
    # ------------------------------------------------------------------ #

    def insert(self, record: BytesLike) -> int:
        """Store ``record`` and return its slot number.

        Raises ``RecordTooLargeError`` if it can never fit in a page of this
        size, and ``PageFullError`` if this particular page lacks room.
        """
        data = self._as_bytes(record)
        length = len(data)
        self._check_record_size(length)

        slot = self._first_dead_slot()
        needed = length + (0 if slot is not None else SLOT_SIZE)
        if not self.can_insert(length):
            raise PageFullError(
                f"record of {length} bytes does not fit: "
                f"{self.free_space()} bytes free"
            )
        if needed > self._contiguous_free():
            self.compact()

        start = self._free_end - length
        self._data[start : start + length] = data
        _U16.pack_into(self._data, _OFF_FREE_END, start)
        if slot is None:
            slot = self.slot_count
            _U16.pack_into(self._data, _OFF_SLOT_COUNT, slot + 1)
        self._set_slot(slot, start, length)
        self._changed()
        return slot

    def delete(self, slot: int) -> None:
        """Remove the record in ``slot``. Other slot numbers are unaffected."""
        offset, length = self._live_slot(slot)
        self._data[offset : offset + length] = bytes(length)
        self._set_slot(slot, 0, 0)
        # Drop dead slots at the end of the directory so it can shrink again.
        count = self.slot_count
        while count > 0 and self._get_slot(count - 1)[0] == 0:
            count -= 1
        _U16.pack_into(self._data, _OFF_SLOT_COUNT, count)
        if count == 0:
            _U16.pack_into(self._data, _OFF_FREE_END, self._size)
            self._data[HEADER_SIZE:] = bytes(self._size - HEADER_SIZE)
        self._changed()

    def update(self, slot: int, record: BytesLike) -> None:
        """Replace the record in ``slot``; the slot number stays the same.

        If the page cannot hold the new version, ``PageFullError`` is raised and
        the page is left exactly as it was.
        """
        data = self._as_bytes(record)
        length = len(data)
        self._check_record_size(length)
        offset, old_length = self._live_slot(slot)

        if length <= old_length:
            self._data[offset : offset + length] = data
            self._data[offset + length : offset + old_length] = bytes(old_length - length)
            self._set_slot(slot, offset, length)
        else:
            if length > self._total_free() + old_length:
                raise PageFullError(
                    f"record grew to {length} bytes but only "
                    f"{self._total_free() + old_length} are available"
                )
            # Drop the old copy, make room if needed, then place the new one.
            self._data[offset : offset + old_length] = bytes(old_length)
            self._set_slot(slot, 0, 0)
            if length > self._contiguous_free():
                self.compact()
            start = self._free_end - length
            self._data[start : start + length] = data
            _U16.pack_into(self._data, _OFF_FREE_END, start)
            self._set_slot(slot, start, length)
        self._changed()

    def compact(self) -> None:
        """Squeeze out the holes left by deletes and shrinking updates."""
        live: List[Tuple[int, bytes]] = []
        for slot in range(self.slot_count):
            offset, length = self._get_slot(slot)
            if offset != 0:
                live.append((slot, bytes(self._data[offset : offset + length])))
        end = self._size
        for slot, record in live:
            end -= len(record)
            self._data[end : end + len(record)] = record
            self._set_slot(slot, end, len(record))
        directory_end = HEADER_SIZE + self.slot_count * SLOT_SIZE
        self._data[directory_end:end] = bytes(end - directory_end)
        _U16.pack_into(self._data, _OFF_FREE_END, end)
        self._changed()

    # ------------------------------------------------------------------ #
    # Integrity
    # ------------------------------------------------------------------ #

    def check_integrity(self) -> None:
        """Raise ``CorruptDatabaseError`` if the page structure is inconsistent."""
        directory_end = HEADER_SIZE + self.slot_count * SLOT_SIZE
        free_end = self._free_end
        if not (directory_end <= free_end <= self._size):
            raise CorruptDatabaseError("free_end is outside the free area")
        spans = []
        for slot in range(self.slot_count):
            offset, length = self._get_slot(slot)
            if offset == 0:
                if length != 0:
                    raise CorruptDatabaseError(f"dead slot {slot} has length {length}")
                continue
            if offset < free_end or offset + length > self._size:
                raise CorruptDatabaseError(
                    f"slot {slot} points outside the record area "
                    f"(offset {offset}, length {length})"
                )
            spans.append((offset, offset + length, slot))
        spans.sort()
        for (_, end_a, slot_a), (start_b, _, slot_b) in zip(spans, spans[1:]):
            if end_a > start_b:
                raise CorruptDatabaseError(
                    f"records in slots {slot_a} and {slot_b} overlap"
                )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    @property
    def _free_end(self) -> int:
        return _U16.unpack_from(self._data, _OFF_FREE_END)[0]

    def _get_slot(self, slot: int) -> Tuple[int, int]:
        return _SLOT.unpack_from(self._data, HEADER_SIZE + slot * SLOT_SIZE)

    def _set_slot(self, slot: int, offset: int, length: int) -> None:
        _SLOT.pack_into(self._data, HEADER_SIZE + slot * SLOT_SIZE, offset, length)

    def _first_dead_slot(self) -> Optional[int]:
        for slot in range(self.slot_count):
            if self._get_slot(slot)[0] == 0:
                return slot
        return None

    def _contiguous_free(self) -> int:
        return self._free_end - (HEADER_SIZE + self.slot_count * SLOT_SIZE)

    def _total_free(self) -> int:
        used = sum(
            length
            for offset, length in (self._get_slot(s) for s in range(self.slot_count))
            if offset != 0
        )
        return self._size - HEADER_SIZE - self.slot_count * SLOT_SIZE - used

    def _check_slot_type(self, slot: int) -> None:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise InvalidSlotError(f"slot must be an int, got {type(slot).__name__}")

    def _live_slot(self, slot: int) -> Tuple[int, int]:
        self._check_slot_type(slot)
        if slot < 0 or slot >= self.slot_count:
            raise InvalidSlotError(
                f"slot {slot} is out of range (page has {self.slot_count} slots)"
            )
        offset, length = self._get_slot(slot)
        if offset == 0:
            raise InvalidSlotError(f"slot {slot} has been deleted")
        if offset < self._free_end or offset + length > self._size:
            raise CorruptDatabaseError(
                f"slot {slot} points outside the record area "
                f"(offset {offset}, length {length})"
            )
        return offset, length

    def _check_record_size(self, length: int) -> None:
        if length > self.max_record_size:
            raise RecordTooLargeError(
                f"record of {length} bytes can never fit: a {self._size}-byte "
                f"page holds at most {self.max_record_size}"
            )

    @staticmethod
    def _as_bytes(record: BytesLike) -> bytes:
        if not isinstance(record, (bytes, bytearray, memoryview)):
            raise StorageError(
                f"record must be bytes-like, got {type(record).__name__}"
            )
        return bytes(record)

    def _changed(self) -> None:
        if self._on_change is not None:
            self._on_change()
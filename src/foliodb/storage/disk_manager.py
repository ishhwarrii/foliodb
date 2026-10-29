"""Disk manager: fixed-size pages stored in a single file.

The file is an array of equally sized pages. Page 0 is a header owned by this
module; every other page is an opaque block of ``page_size`` bytes handed out
to the layers above. The exact file format is documented in docs/file-format.md.
"""

from __future__ import annotations

import os
import struct
import zlib
from typing import List, Optional, Union

from ..errors import (
    CorruptDatabaseError,
    DatabaseLockedError,
    InvalidPageError,
    StorageError,
)

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - platform dependent
    fcntl = None  # type: ignore[assignment]

try:  # Windows
    import msvcrt
except ImportError:  # pragma: no cover - platform dependent
    msvcrt = None  # type: ignore[assignment]

DEFAULT_PAGE_SIZE = 4096
MIN_PAGE_SIZE = 512
MAX_PAGE_SIZE = 65536
FORMAT_VERSION = 1

MAGIC = b"FOLIODB1"
FREE_MARK = b"\xffFREEPG!"

HEADER_PAGE_ID = 0
INVALID_PAGE_ID = 0  # page 0 is the header, so 0 doubles as a "null" page id

_HEADER_FIELDS = struct.Struct("<8sIIQQQ")  # 40 bytes
_CRC = struct.Struct("<I")
_HEADER_SIZE = _HEADER_FIELDS.size + _CRC.size  # 44 bytes
_U64 = struct.Struct("<Q")

PathLike = Union[str, "os.PathLike[str]"]


def _validate_page_size(page_size: int) -> None:
    if (
        not isinstance(page_size, int)
        or isinstance(page_size, bool)
        or page_size < MIN_PAGE_SIZE
        or page_size > MAX_PAGE_SIZE
        or page_size & (page_size - 1) != 0
    ):
        raise StorageError(
            f"invalid page size {page_size!r}: must be a power of two between "
            f"{MIN_PAGE_SIZE} and {MAX_PAGE_SIZE}"
        )


class DiskManager:
    """Reads, writes, allocates and frees fixed-size pages in one file."""

    def __init__(self, path: PathLike, page_size: Optional[int] = None) -> None:
        """Open ``path``, creating and initialising it if it does not exist.

        ``page_size`` is only used when a new file is created (default 4096).
        When opening an existing file it may be omitted; if given, it must
        match the page size recorded in the file.
        """
        if page_size is not None:
            _validate_page_size(page_size)

        self._path = os.fspath(path)
        self._file = None  # type: Optional[object]
        self._lock_fd = None  # type: Optional[int]
        self._closed = True

        self._page_size = 0
        self._page_count = 0
        self._free_head = INVALID_PAGE_ID
        self._catalog_root = INVALID_PAGE_ID

        self._acquire_lock()
        try:
            self._open(page_size)
        except BaseException:
            self._release_resources()
            raise
        self._closed = False

    @property
    def path(self) -> str:
        return self._path

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def page_count(self) -> int:
        """Number of pages in the file, including the header page."""
        return self._page_count

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def catalog_root(self) -> int:
        """Page id of the catalog root, or ``INVALID_PAGE_ID`` if unset."""
        return self._catalog_root

    @catalog_root.setter
    def catalog_root(self, page_id: int) -> None:
        self._ensure_open()
        if page_id != INVALID_PAGE_ID:
            self._check_page_id(page_id)
        self._catalog_root = page_id
        self._write_header()

    def sync(self) -> None:
        """Force all written data to stable storage (``fsync``)."""
        self._ensure_open()
        os.fsync(self._file.fileno())  # type: ignore[union-attr]

    def close(self) -> None:
        """Flush to disk and release the file and its lock. Idempotent."""
        if self._closed:
            return
        try:
            self.sync()
        finally:
            self._closed = True
            self._release_resources()

    def __enter__(self) -> "DiskManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else f"{self._page_count} pages"
        return f"DiskManager({self._path!r}, page_size={self._page_size}, {state})"
    def _open(self, requested_page_size: Optional[int]) -> None:
        exists = os.path.exists(self._path)
        if exists and not os.path.isfile(self._path):
            raise StorageError(f"{self._path!r} exists and is not a regular file")

        if exists and os.path.getsize(self._path) > 0:
            self._file = open(self._path, "r+b", buffering=0)
            self._load_header(requested_page_size)
        else:
            # A missing or zero-byte file is a fresh database.
            self._file = open(self._path, "r+b" if exists else "w+b", buffering=0)
            self._initialise(requested_page_size or DEFAULT_PAGE_SIZE)

    def _initialise(self, page_size: int) -> None:
        self._page_size = page_size
        self._page_count = 1
        self._free_head = INVALID_PAGE_ID
        self._catalog_root = INVALID_PAGE_ID
        # Whole header page in one go so the file starts out page-aligned.
        page = bytearray(page_size)
        page[:_HEADER_SIZE] = self._pack_header()
        self._write_at(0, bytes(page))
        os.fsync(self._file.fileno())  # type: ignore[union-attr]

    def _pack_header(self) -> bytes:
        body = _HEADER_FIELDS.pack(
            MAGIC,
            FORMAT_VERSION,
            self._page_size,
            self._page_count,
            self._free_head,
            self._catalog_root,
        )
        return body + _CRC.pack(zlib.crc32(body) & 0xFFFFFFFF)

    def _write_header(self) -> None:
        self._write_at(0, self._pack_header())

    def _load_header(self, requested_page_size: Optional[int]) -> None:
        raw = self._read_at(0, _HEADER_SIZE)
        if len(raw) < _HEADER_SIZE:
            raise CorruptDatabaseError(
                f"{self._path!r} is too small to contain a FolioDB header"
            )
        body, crc_bytes = raw[: _HEADER_FIELDS.size], raw[_HEADER_FIELDS.size :]
        magic, version, page_size, page_count, free_head, catalog_root = (
            _HEADER_FIELDS.unpack(body)
        )
        if magic != MAGIC:
            raise CorruptDatabaseError(f"{self._path!r} is not a FolioDB database file")
        (stored_crc,) = _CRC.unpack(crc_bytes)
        if stored_crc != zlib.crc32(body) & 0xFFFFFFFF:
            raise CorruptDatabaseError("header checksum mismatch: file is corrupt")
        if version != FORMAT_VERSION:
            raise StorageError(
                f"unsupported file format version {version} "
                f"(this build supports {FORMAT_VERSION})"
            )
        try:
            _validate_page_size(page_size)
        except StorageError as exc:
            raise CorruptDatabaseError(f"header records {exc}") from None
        if requested_page_size is not None and requested_page_size != page_size:
            raise StorageError(
                f"database uses page size {page_size}, "
                f"but page size {requested_page_size} was requested"
            )
        if page_count < 1:
            raise CorruptDatabaseError("header records a page count of zero")

        file_size = os.fstat(self._file.fileno()).st_size  # type: ignore[union-attr]
        if file_size < page_count * page_size:
            raise CorruptDatabaseError(
                f"file is truncated: header expects {page_count * page_size} "
                f"bytes, file has {file_size}"
            )
        # A file *longer* than the header says is tolerated: it means a crash
        # happened after the file grew but before the header was updated. The
        # extra page is simply leaked.

        for name, value in (("free list head", free_head), ("catalog root", catalog_root)):
            if value != INVALID_PAGE_ID and not (1 <= value < page_count):
                raise CorruptDatabaseError(f"header records invalid {name}: {value}")

        self._page_size = page_size
        self._page_count = page_count
        self._free_head = free_head
        self._catalog_root = catalog_root

    def _ensure_open(self) -> None:
        if self._closed:
            raise StorageError("database file is closed")

    def _check_page_id(self, page_id: int) -> None:
        if not isinstance(page_id, int) or isinstance(page_id, bool):
            raise InvalidPageError(
                f"page id must be an int, got {type(page_id).__name__}"
            )
        if page_id == HEADER_PAGE_ID:
            raise InvalidPageError("page 0 is the reserved header page")
        if page_id < 0 or page_id >= self._page_count:
            raise InvalidPageError(
                f"page id {page_id} out of range (valid: 1..{self._page_count - 1})"
            )

    def _read_raw(self, page_id: int) -> bytes:
        data = self._read_at(page_id * self._page_size, self._page_size)
        if len(data) != self._page_size:
            raise CorruptDatabaseError(
                f"short read on page {page_id}: got {len(data)} of "
                f"{self._page_size} bytes"
            )
        return data

    def _read_at(self, offset: int, size: int) -> bytes:
        f = self._file
        f.seek(offset)  # type: ignore[union-attr]
        chunks = []
        remaining = size
        while remaining > 0:
            chunk = f.read(remaining)  # type: ignore[union-attr]
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _write_at(self, offset: int, data: bytes) -> None:
        f = self._file
        f.seek(offset)  # type: ignore[union-attr]
        view = memoryview(data)
        while view:
            written = f.write(view)  # type: ignore[union-attr]
            if not written:
                raise StorageError("write made no progress (disk full?)")
            view = view[written:]

    def _release_resources(self) -> None:
        if self._file is not None:
            try:
                self._file.close()  # type: ignore[union-attr]
            finally:
                self._file = None
        if self._lock_fd is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                elif msvcrt is not None:  # pragma: no cover - Windows
                    os.lseek(self._lock_fd, 0, os.SEEK_SET)
                    msvcrt.locking(self._lock_fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None
    def read_page(self, page_id: int) -> bytes:
        """Return the ``page_size`` bytes of page ``page_id``."""
        self._ensure_open()
        self._check_page_id(page_id)
        return self._read_raw(page_id)

    def write_page(self, page_id: int, data: Union[bytes, bytearray, memoryview]) -> None:
        """Overwrite page ``page_id`` with exactly ``page_size`` bytes."""
        self._ensure_open()
        self._check_page_id(page_id)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise StorageError(
                f"page data must be bytes-like, got {type(data).__name__}"
            )
        if len(data) != self._page_size:
            raise StorageError(
                f"page data must be exactly {self._page_size} bytes, got {len(data)}"
            )
        self._write_at(page_id * self._page_size, bytes(data))
    def allocate_page(self) -> int:
        """Return the id of a zero-filled page, reusing freed pages first."""
        self._ensure_open()
        zeros = bytes(self._page_size)

        if self._free_head != INVALID_PAGE_ID:
            page_id = self._free_head
            raw = self._read_raw(page_id)
            if raw[: len(FREE_MARK)] != FREE_MARK:
                raise CorruptDatabaseError(
                    f"free list points at page {page_id}, which is not a free page"
                )
            (next_free,) = _U64.unpack_from(raw, len(FREE_MARK))
            if next_free != INVALID_PAGE_ID and not (
                1 <= next_free < self._page_count
            ):
                raise CorruptDatabaseError(
                    f"free page {page_id} links to invalid page {next_free}"
                )
            # Unlink first, then zero: a crash in between only leaks the page.
            self._free_head = next_free
            self._write_header()
            self._write_at(page_id * self._page_size, zeros)
            return page_id

        # Grow the file: write the new page first, then publish it in the header.
        page_id = self._page_count
        self._write_at(page_id * self._page_size, zeros)
        self._page_count += 1
        self._write_header()
        return page_id

    def deallocate_page(self, page_id: int) -> None:
        """Return ``page_id`` to the free list. Its contents are discarded."""
        self._ensure_open()
        self._check_page_id(page_id)
        if page_id == self._catalog_root:
            raise StorageError(
                f"cannot free page {page_id}: it is the catalog root"
            )
        raw = self._read_raw(page_id)
        if raw[: len(FREE_MARK)] == FREE_MARK:
            raise StorageError(f"page {page_id} is already free (double free)")

        record = bytearray(self._page_size)
        record[: len(FREE_MARK)] = FREE_MARK
        _U64.pack_into(record, len(FREE_MARK), self._free_head)
        # Write the free record first, then link it.
        self._write_at(page_id * self._page_size, bytes(record))
        self._free_head = page_id
        self._write_header()

    def free_page_ids(self) -> List[int]:
        """Walk the free list and return its page ids in list order.

        Raises ``CorruptDatabaseError`` on a cycle, an out-of-range link or a
        page that is not marked free. Mainly useful for tests and integrity
        checks; the walk costs one read per free page.
        """
        self._ensure_open()
        seen = set()
        result: List[int] = []
        page_id = self._free_head
        while page_id != INVALID_PAGE_ID:
            if not (1 <= page_id < self._page_count):
                raise CorruptDatabaseError(
                    f"free list contains invalid page id {page_id}"
                )
            if page_id in seen:
                raise CorruptDatabaseError(
                    f"free list contains a cycle at page {page_id}"
                )
            seen.add(page_id)
            raw = self._read_raw(page_id)
            if raw[: len(FREE_MARK)] != FREE_MARK:
                raise CorruptDatabaseError(
                    f"page {page_id} is on the free list but not marked free"
                )
            result.append(page_id)
            (page_id,) = _U64.unpack_from(raw, len(FREE_MARK))
        return result
    def _acquire_lock(self) -> None:
        if fcntl is None and msvcrt is None:  # pragma: no cover
            return  # no locking primitive available on this platform
        lock_path = self._path + ".lock"
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:  # pragma: no cover - Windows
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            os.close(fd)
            raise DatabaseLockedError(
                f"{self._path!r} is already open in another handle or process"
            ) from None
        self._lock_fd = fd
import os
import struct
import zlib

import pytest

from foliodb.errors import (
    CorruptDatabaseError,
    DatabaseLockedError,
    InvalidPageError,
    FolioDBError,
    StorageError,
)
from foliodb.storage import DEFAULT_PAGE_SIZE, DiskManager
from foliodb.storage import disk_manager as dm


def page_of(byte: int, size: int = DEFAULT_PAGE_SIZE) -> bytes:
    return bytes([byte]) * size


def patch_header(path, **overrides):
    """Rewrite the header of ``path`` with a *valid* checksum."""
    with open(path, "r+b") as f:
        raw = f.read(dm._HEADER_SIZE)
        fields = list(dm._HEADER_FIELDS.unpack(raw[: dm._HEADER_FIELDS.size]))
        names = ["magic", "version", "page_size", "page_count", "free_head", "catalog_root"]
        for key, value in overrides.items():
            fields[names.index(key)] = value
        body = dm._HEADER_FIELDS.pack(*fields)
        f.seek(0)
        f.write(body + dm._CRC.pack(zlib.crc32(body) & 0xFFFFFFFF))


# --------------------------------------------------------------------- #
# Creation and basic properties
# --------------------------------------------------------------------- #

def test_new_database_has_only_header_page(db_path):
    with DiskManager(db_path) as disk:
        assert disk.page_size == DEFAULT_PAGE_SIZE
        assert disk.page_count == 1
        assert disk.catalog_root == 0
        assert disk.free_page_ids() == []
    assert os.path.getsize(db_path) == DEFAULT_PAGE_SIZE


def test_custom_page_size(db_path):
    with DiskManager(db_path, page_size=1024) as disk:
        pid = disk.allocate_page()
        disk.write_page(pid, page_of(7, 1024))
    assert os.path.getsize(db_path) == 2 * 1024
    with DiskManager(db_path) as disk:  # page size is read back from the file
        assert disk.page_size == 1024
        assert disk.read_page(1) == page_of(7, 1024)


@pytest.mark.parametrize("bad", [0, 100, 1000, 256, 2**20, -4096, 4096.0, "4096", True])
def test_invalid_page_size_rejected(db_path, bad):
    with pytest.raises(StorageError):
        DiskManager(db_path, page_size=bad)
    assert not os.path.exists(db_path)


def test_zero_byte_existing_file_is_initialised(db_path):
    open(db_path, "wb").close()
    with DiskManager(db_path) as disk:
        assert disk.page_count == 1
    assert os.path.getsize(db_path) == DEFAULT_PAGE_SIZE


def test_directory_path_rejected(tmp_path):
    with pytest.raises(StorageError):
        DiskManager(str(tmp_path))


def test_all_errors_share_base_class(db_path):
    with pytest.raises(FolioDBError):
        DiskManager(db_path, page_size=3)


# --------------------------------------------------------------------- #
# Reading, writing, allocating
# --------------------------------------------------------------------- #

def test_allocate_returns_sequential_zeroed_pages(db_path):
    with DiskManager(db_path) as disk:
        ids = [disk.allocate_page() for _ in range(5)]
        assert ids == [1, 2, 3, 4, 5]
        assert disk.page_count == 6
        for pid in ids:
            assert disk.read_page(pid) == bytes(DEFAULT_PAGE_SIZE)


def test_write_then_read_roundtrip(db_path):
    with DiskManager(db_path) as disk:
        a, b = disk.allocate_page(), disk.allocate_page()
        disk.write_page(a, page_of(0xAB))
        disk.write_page(b, page_of(0xCD))
        assert disk.read_page(a) == page_of(0xAB)
        assert disk.read_page(b) == page_of(0xCD)
        disk.write_page(a, bytearray(page_of(0x11)))  # bytearray accepted
        assert disk.read_page(a) == page_of(0x11)
        assert disk.read_page(b) == page_of(0xCD)  # neighbour untouched


@pytest.mark.parametrize("size", [0, 1, DEFAULT_PAGE_SIZE - 1, DEFAULT_PAGE_SIZE + 1])
def test_write_wrong_length_rejected(db_path, size):
    with DiskManager(db_path) as disk:
        pid = disk.allocate_page()
        with pytest.raises(StorageError):
            disk.write_page(pid, bytes(size))
        assert disk.read_page(pid) == bytes(DEFAULT_PAGE_SIZE)


def test_write_non_bytes_rejected(db_path):
    with DiskManager(db_path) as disk:
        pid = disk.allocate_page()
        with pytest.raises(StorageError):
            disk.write_page(pid, "x" * DEFAULT_PAGE_SIZE)


@pytest.mark.parametrize("bad", [0, -1, 1, 99, 1.0, "1", None, True])
def test_invalid_page_ids_rejected(db_path, bad):
    with DiskManager(db_path) as disk:  # only the header page exists
        with pytest.raises(InvalidPageError):
            disk.read_page(bad)
        with pytest.raises(InvalidPageError):
            disk.write_page(bad, bytes(DEFAULT_PAGE_SIZE))
        with pytest.raises(InvalidPageError):
            disk.deallocate_page(bad)


# --------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------- #

def test_data_survives_reopen(db_path):
    with DiskManager(db_path) as disk:
        for i in range(10):
            pid = disk.allocate_page()
            disk.write_page(pid, page_of(i + 1))
    with DiskManager(db_path) as disk:
        assert disk.page_count == 11
        for i in range(10):
            assert disk.read_page(i + 1) == page_of(i + 1)


def test_catalog_root_persists(db_path):
    with DiskManager(db_path) as disk:
        pid = disk.allocate_page()
        disk.catalog_root = pid
    with DiskManager(db_path) as disk:
        assert disk.catalog_root == pid


def test_catalog_root_validation(db_path):
    with DiskManager(db_path) as disk:
        with pytest.raises(InvalidPageError):
            disk.catalog_root = 5
        pid = disk.allocate_page()
        disk.catalog_root = pid
        disk.catalog_root = 0  # clearing is allowed
        assert disk.catalog_root == 0


def test_reopen_with_matching_and_mismatched_page_size(db_path):
    DiskManager(db_path, page_size=2048).close()
    DiskManager(db_path, page_size=2048).close()
    with pytest.raises(StorageError):
        DiskManager(db_path, page_size=4096)


# --------------------------------------------------------------------- #
# Free list
# --------------------------------------------------------------------- #

def test_freed_pages_are_reused_lifo_and_zeroed(db_path):
    with DiskManager(db_path) as disk:
        ids = [disk.allocate_page() for _ in range(4)]
        for pid in ids:
            disk.write_page(pid, page_of(0xEE))
        disk.deallocate_page(2)
        disk.deallocate_page(3)
        assert disk.free_page_ids() == [3, 2]
        assert disk.allocate_page() == 3
        assert disk.read_page(3) == bytes(DEFAULT_PAGE_SIZE)
        assert disk.allocate_page() == 2
        assert disk.read_page(2) == bytes(DEFAULT_PAGE_SIZE)
        assert disk.free_page_ids() == []
        assert disk.allocate_page() == 5  # list empty: file grows again
        assert disk.read_page(1) == page_of(0xEE)  # live pages untouched


def test_double_free_rejected(db_path):
    with DiskManager(db_path) as disk:
        pid = disk.allocate_page()
        disk.deallocate_page(pid)
        with pytest.raises(StorageError, match="double free"):
            disk.deallocate_page(pid)
        assert disk.free_page_ids() == [pid]


def test_cannot_free_catalog_root(db_path):
    with DiskManager(db_path) as disk:
        pid = disk.allocate_page()
        disk.catalog_root = pid
        with pytest.raises(StorageError):
            disk.deallocate_page(pid)


def test_free_list_survives_reopen(db_path):
    with DiskManager(db_path) as disk:
        for _ in range(6):
            disk.allocate_page()
        disk.deallocate_page(4)
        disk.deallocate_page(1)
    with DiskManager(db_path) as disk:
        assert disk.free_page_ids() == [1, 4]
        assert disk.allocate_page() == 1
        assert disk.allocate_page() == 4
        assert disk.page_count == 7


def test_many_pages_mixed_workload(db_path):
    n = 400
    with DiskManager(db_path, page_size=512) as disk:
        for i in range(n):
            pid = disk.allocate_page()
            disk.write_page(pid, bytes([i % 251]) * 512)
        freed = list(range(2, n + 1, 2))
        for pid in freed:
            disk.deallocate_page(pid)
    with DiskManager(db_path) as disk:
        assert sorted(disk.free_page_ids()) == freed
        for pid in range(1, n + 1, 2):
            assert disk.read_page(pid) == bytes([(pid - 1) % 251]) * 512
        reused = sorted(disk.allocate_page() for _ in freed)
        assert reused == freed
        assert disk.page_count == n + 1  # nothing new had to be appended
        assert disk.free_page_ids() == []


# --------------------------------------------------------------------- #
# Corruption detection
# --------------------------------------------------------------------- #

def test_bad_magic_rejected(db_path):
    DiskManager(db_path).close()
    with open(db_path, "r+b") as f:
        f.write(b"NOTFOLIODB!")
    with pytest.raises(CorruptDatabaseError, match="not a FolioDB"):
        DiskManager(db_path)


def test_header_checksum_mismatch_rejected(db_path):
    DiskManager(db_path).close()
    with open(db_path, "r+b") as f:
        f.seek(20)  # inside page_count
        f.write(b"\x09")
    with pytest.raises(CorruptDatabaseError, match="checksum"):
        DiskManager(db_path)


def test_tiny_file_rejected(db_path):
    with open(db_path, "wb") as f:
        f.write(b"abc")
    with pytest.raises(CorruptDatabaseError):
        DiskManager(db_path)


def test_truncated_file_rejected(db_path):
    with DiskManager(db_path) as disk:
        for _ in range(3):
            disk.allocate_page()
    with open(db_path, "r+b") as f:
        f.truncate(2 * DEFAULT_PAGE_SIZE)  # header says 4 pages
    with pytest.raises(CorruptDatabaseError, match="truncated"):
        DiskManager(db_path)


def test_unsupported_version_rejected(db_path):
    DiskManager(db_path).close()
    patch_header(db_path, version=99)
    with pytest.raises(StorageError, match="unsupported file format version"):
        DiskManager(db_path)


def test_invalid_page_size_in_header_rejected(db_path):
    DiskManager(db_path).close()
    patch_header(db_path, page_size=1000)
    with pytest.raises(CorruptDatabaseError):
        DiskManager(db_path)


@pytest.mark.parametrize("field", ["free_head", "catalog_root"])
def test_out_of_range_header_pointers_rejected(db_path, field):
    DiskManager(db_path).close()
    patch_header(db_path, **{field: 50})
    with pytest.raises(CorruptDatabaseError):
        DiskManager(db_path)


def test_free_list_pointing_at_live_page_detected(db_path):
    with DiskManager(db_path) as disk:
        disk.allocate_page()
        disk.write_page(1, page_of(0x42))
    patch_header(db_path, free_head=1)  # page 1 is live data, not a free page
    with DiskManager(db_path) as disk:
        with pytest.raises(CorruptDatabaseError):
            disk.free_page_ids()
        with pytest.raises(CorruptDatabaseError):
            disk.allocate_page()


def test_free_list_cycle_detected(db_path):
    with DiskManager(db_path) as disk:
        disk.allocate_page()
        disk.allocate_page()
        disk.deallocate_page(1)
        disk.deallocate_page(2)  # list: 2 -> 1 -> end
    with open(db_path, "r+b") as f:  # make page 1 point back at page 2
        f.seek(1 * DEFAULT_PAGE_SIZE + len(dm.FREE_MARK))
        f.write(struct.pack("<Q", 2))
    with DiskManager(db_path) as disk:
        with pytest.raises(CorruptDatabaseError, match="cycle"):
            disk.free_page_ids()


def test_failed_open_releases_lock(db_path):
    DiskManager(db_path).close()
    with open(db_path, "r+b") as f:
        f.write(b"garbage!")
    for _ in range(2):  # second attempt must fail with Corrupt, not Locked
        with pytest.raises(CorruptDatabaseError):
            DiskManager(db_path)


def test_file_longer_than_header_says_is_tolerated(db_path):
    """Simulates a crash after the file grew but before the header update."""
    with DiskManager(db_path) as disk:
        disk.allocate_page()
    with open(db_path, "ab") as f:  # a leaked page at the end
        f.write(page_of(0xFF))
    with DiskManager(db_path) as disk:
        assert disk.page_count == 2
        pid = disk.allocate_page()  # overwrites the leaked page with zeros
        assert pid == 2
        assert disk.read_page(pid) == bytes(DEFAULT_PAGE_SIZE)


# --------------------------------------------------------------------- #
# Locking and lifecycle
# --------------------------------------------------------------------- #

@pytest.mark.skipif(dm.fcntl is None and dm.msvcrt is None, reason="no locking primitive")
def test_second_open_is_refused_until_first_closes(db_path):
    first = DiskManager(db_path)
    with pytest.raises(DatabaseLockedError):
        DiskManager(db_path)
    first.close()
    DiskManager(db_path).close()


def test_operations_after_close_fail(db_path):
    disk = DiskManager(db_path)
    pid = disk.allocate_page()
    disk.close()
    assert disk.closed
    for call in (
        lambda: disk.read_page(pid),
        lambda: disk.write_page(pid, bytes(DEFAULT_PAGE_SIZE)),
        lambda: disk.allocate_page(),
        lambda: disk.deallocate_page(pid),
        lambda: disk.sync(),
        lambda: disk.free_page_ids(),
    ):
        with pytest.raises(StorageError, match="closed"):
            call()


def test_close_is_idempotent_and_context_manager_closes(db_path):
    with DiskManager(db_path) as disk:
        pass
    assert disk.closed
    disk.close()
    disk.close()


def test_context_manager_closes_on_exception(db_path):
    with pytest.raises(RuntimeError):
        with DiskManager(db_path) as disk:
            raise RuntimeError("boom")
    assert disk.closed
    DiskManager(db_path).close()  # lock was released
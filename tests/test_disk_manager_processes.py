"""Tests that need a second process: crash behaviour and cross-process locking."""

import subprocess
import sys

import pytest

from foliodb.storage import DiskManager
from foliodb.storage import disk_manager as dm

_CHILD_WRITE_AND_DIE = """
import os, sys
from foliodb.storage import DiskManager
disk = DiskManager(sys.argv[1])
for i in range(5):
    pid = disk.allocate_page()
    disk.write_page(pid, bytes([i + 1]) * disk.page_size)
disk.deallocate_page(2)
os._exit(0)  # no close(), no sync(): the process just dies
"""


def test_data_visible_after_process_dies_without_close(db_path):
    subprocess.run([sys.executable, "-c", _CHILD_WRITE_AND_DIE, db_path], check=True)
    with DiskManager(db_path) as disk:  # dead process released its lock
        assert disk.page_count == 6
        assert disk.free_page_ids() == [2]
        for pid in (1, 3, 4, 5):
            assert disk.read_page(pid) == bytes([pid]) * disk.page_size


@pytest.mark.skipif(dm.fcntl is None and dm.msvcrt is None, reason="no locking primitive")
def test_lock_is_enforced_across_processes(db_path):
    code = (
        "import sys\n"
        "from foliodb.storage import DiskManager\n"
        "from foliodb.errors import DatabaseLockedError\n"
        "try:\n"
        "    DiskManager(sys.argv[1])\n"
        "except DatabaseLockedError:\n"
        "    sys.exit(42)\n"
    )
    with DiskManager(db_path):
        result = subprocess.run([sys.executable, "-c", code, db_path])
        assert result.returncode == 42
import pytest


@pytest.fixture
def db_path(tmp_path):
    """Path of a not-yet-existing database file inside a temp directory."""
    return str(tmp_path / "test.fdb")


@pytest.fixture
def disk(db_path):
    """An open DiskManager on a fresh temporary database, closed afterwards."""
    from foliodb.storage import DiskManager

    manager = DiskManager(db_path)
    yield manager
    manager.close()
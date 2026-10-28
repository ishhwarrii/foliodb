import pytest


@pytest.fixture
def db_path(tmp_path):
    """Path of a not-yet-existing database file inside a temp directory."""
    return str(tmp_path / "test.fdb")
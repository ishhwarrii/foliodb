"""Exception hierarchy for FolioDB.

Every error raised deliberately by the engine derives from ``FolioDBError`` so
callers can catch engine failures with a single ``except`` clause.
"""


class FolioDBError(Exception):
    """Base class for all FolioDB errors."""


class StorageError(FolioDBError):
    """A storage-layer operation failed (bad arguments, closed file, ...)."""


class InvalidPageError(StorageError):
    """A page id is out of range, reserved, or otherwise unusable."""


class CorruptDatabaseError(StorageError):
    """The database file failed an integrity check and cannot be trusted."""


class DatabaseLockedError(StorageError):
    """Another process (or handle) already has the database file open."""


class BufferPoolError(FolioDBError):
    """The buffer pool was misused (bad unpin, closed pool, ...)."""


class BufferPoolFullError(BufferPoolError):
    """Every frame is pinned, so no page can be evicted to make room."""
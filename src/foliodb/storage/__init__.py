"""Storage layer: fixed-size pages on disk."""

from .disk_manager import (
    DEFAULT_PAGE_SIZE,
    FORMAT_VERSION,
    HEADER_PAGE_ID,
    INVALID_PAGE_ID,
    DiskManager,
)

__all__ = [
    "DEFAULT_PAGE_SIZE",
    "FORMAT_VERSION",
    "HEADER_PAGE_ID",
    "INVALID_PAGE_ID",
    "DiskManager",
]
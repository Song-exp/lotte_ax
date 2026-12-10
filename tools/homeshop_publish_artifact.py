"""Publish a checked artifact atomically with the destination directory's inherited Windows ACL."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile


def publish(source, destination):
    # A file moved out of Python's private TemporaryDirectory keeps that directory's ACL on NTFS.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
        path = Path(staged.name)
    try:
        with source.open("rb") as reader, path.open("wb") as writer:
            copyfileobj(reader, writer)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)

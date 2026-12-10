"""Json source."""

from __future__ import annotations

import copy
import os
import typing as ty
import warnings
from json import JSONDecodeError
from pathlib import Path

from koyo.json import read_json, write_json
from koyo.typing import PathLike


class JSONCache:
    """Cache that data is stored in a JSON file.

    The parsed file is kept in memory and reused while the file's (mtime, size, inode) is unchanged, so a read costs
    one `stat` instead of a full read. Writes made through this instance always invalidate it. A write by another
    process that keeps mtime, size and inode identical (same timestamp tick on a coarse-mtime filesystem) is not seen.
    """

    FILENAME: str
    # ((st_mtime_ns, st_size, st_ino), parsed data) of the last read; class-level default so copies/unpickled
    # instances, which skip __init__, still have it
    _read_cache: tuple[tuple[int, int, int], dict] | None = None

    def __init__(self, path: PathLike):
        self._dir_path = Path(path)

    @property
    def name(self) -> str:
        """Return the basename of the directory."""
        return self._dir_path.name

    def __getattr__(self, item: str):
        # private/dunder attributes are never cache keys (also avoids recursion during copy/unpickling)
        if item.startswith("_"):
            raise AttributeError(item)
        try:
            return self[item]
        except KeyError as err:
            raise AttributeError(item) from err

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}<{self.as_str()}>"

    def __getitem__(self, key: str) -> ty.Any:
        return self.read_key(key)

    def __setitem__(self, key: str, value: bool):
        self.write_key(key, value)

    def __contains__(self, item):
        return item in self.read()

    def __iter__(self) -> ty.Iterator[str]:
        # iterate over keys like a dict; without this, Python falls back to __getitem__(0), (1), ...
        return iter(self.read())

    def __delitem__(self, key: str) -> None:
        data = self.read()
        if key in data:
            del data[key]
            self.write(data)

    def remove(self, key: str) -> None:
        """Remove a key from the cache."""
        data = self.read()
        if key in data:
            del data[key]
            self.write(data)

    def remove_multiple(self, *keys: str) -> None:
        """Remove multiple keys from the cache."""
        data = self.read()
        for key in keys:
            if key in data:
                del data[key]
        self.write(data)

    def _set_default(self):
        data = {}
        self.write(data)

    def clear(self):
        """Remove all keys from the cache."""
        self.write({})

    def keys(self):
        """Return all keys in cache."""
        return self.read().keys()

    def items(self) -> ty.ItemsView:
        """Return all items in cache."""
        return self.read().items()

    def update(self, **kwargs: ty.Any) -> None:
        """Update the cache with new key-value pairs."""
        data = self.read()
        data.update(**kwargs)
        self.write(data)

    def get(self, key: str, default=None):
        """Get key."""
        return self.get_key(key, default)

    @property
    def path(self) -> Path:
        """Get the path of the cache file."""
        return self._dir_path / self.FILENAME

    def exists(self) -> bool:
        """Check whether the cache file exists."""
        return self.path.exists()

    def as_str(self, sep="; ", exclude: tuple[str, ...] | None = None) -> str:
        """Get string representation of the cache entries."""
        if exclude is None:
            exclude = ()
        if self.exists():
            data = self.read()
            ret = ""
            n_stop = len(data) - 1
            for i, (k, v) in enumerate(data.items()):
                if k in exclude:
                    continue
                ret += f"{k}: {v}"
                if i != n_stop:
                    ret += sep
            return ret
        return ""

    def as_dict(self, exclude: tuple[str, ...] | None = None) -> dict:
        """Get dictionary representation of the flags."""
        if exclude is None:
            exclude = ()
        if self.exists():
            data = self.read()
            return {k: v for k, v in data.items() if k not in exclude}
        return {}

    def print_summary(self, name: str = "", pre: str = "\t", sep: str = "\n"):
        """Print summary about JSON store."""
        if name:
            print(name)
        data = self.read()
        if not data:
            print(f"{pre}<no data>")
        else:
            for k, v in data.items():
                print(f"{pre}{k}: {v}")

    @staticmethod
    def format_value(v) -> ty.Any:
        """Format value."""
        if isinstance(v, str):
            if v.lower() == "true":
                return True
            if v.lower() == "false":
                return False
            if v.isnumeric():
                return int(v)
            try:
                return float(v)
            except ValueError:
                return v
        return v

    def read(self) -> dict:
        """Read data (one `stat`; the file is only re-read when it changed since the last read)."""
        try:
            st = os.stat(self.path)
        except (FileNotFoundError, NotADirectoryError):  # what `Path.exists` treats as missing
            self._read_cache = None
            return {}
        signature = (st.st_mtime_ns, st.st_size, st.st_ino)
        cached = self._read_cache
        if cached is None or cached[0] != signature:
            try:
                data = read_json(self.path)
            except JSONDecodeError:
                warnings.warn(f"Failed to read JSON file: {self.path}", stacklevel=2)
                return {}
            cached = (signature, {k: self.format_value(v) for k, v in data.items()})
            self._read_cache = cached
        # callers mutate the result (e.g. `update`), so never hand out the cached object itself
        return copy.deepcopy(cached[1])

    def write(self, data: dict):
        """Write data to disk."""
        self._dir_path.mkdir(parents=True, exist_ok=True)
        write_json(self.path, data)
        self._read_cache = None

    def save(self, path: PathLike):
        """Save a copy of the cache to another path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, self.read())

    def _read_or_set_default(self) -> dict:
        """Read data, first calling `_set_default` when the cache file does not exist.

        An existing, non-empty file costs a single `stat` (the `exists` check only runs when `read` returned nothing).
        """
        data = self.read()
        if not data and not self.exists():
            self._set_default()
            data = self.read()
        return data

    def get_key(self, key: str, default=None):
        """Read a key from the cache file, returning `default` if the key is missing."""
        return self._read_or_set_default().get(key, default)

    def read_key(self, key: str):
        """Read a key from the cache file. Raises KeyError if the key is missing."""
        return self._read_or_set_default()[key]

    def write_key(self, key: str, value: float | str | bool):
        """Write a key to the cache file."""
        data = self._read_or_set_default()
        data[key] = value
        self.write(data)

    def get_for_keys(self, keys: list[str], default: ty.Any = None) -> dict[str, ty.Any]:
        """Get values for specified keys (the cache file is read only once)."""
        data = self._read_or_set_default()
        return {k: data.get(k, default) for k in keys}

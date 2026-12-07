"""Json source."""

from __future__ import annotations

import typing as ty
import warnings
from json import JSONDecodeError
from pathlib import Path

from koyo.json import read_json, write_json
from koyo.typing import PathLike


class JSONCache:
    """Cache that data is stored in a JSON file."""

    FILENAME: str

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
        """Read data."""
        if self.exists():
            try:
                data = read_json(self.path)
                return {k: self.format_value(v) for k, v in data.items()}
            except JSONDecodeError:
                warnings.warn(f"Failed to read JSON file: {self.path}", stacklevel=2)
        return {}

    def write(self, data: dict):
        """Write data to disk."""
        self._dir_path.mkdir(parents=True, exist_ok=True)
        write_json(self.path, data)

    def save(self, path: PathLike):
        """Save a copy of the cache to another path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, self.read())

    def get_key(self, key: str, default=None):
        """Read a key from the cache file, returning `default` if the key is missing."""
        if not self.exists():
            self._set_default()
        return self.read().get(key, default)

    def read_key(self, key: str):
        """Read a key from the cache file. Raises KeyError if the key is missing."""
        if not self.exists():
            self._set_default()
        return self.read()[key]

    def write_key(self, key: str, value: float | str | bool):
        """Write a key to the cache file."""
        if not self.exists():
            self._set_default()
        data = self.read()
        data[key] = value
        self.write(data)

    def get_for_keys(self, keys: list[str], default: ty.Any = None) -> dict[str, ty.Any]:
        """Get values for specified keys (the cache file is read only once)."""
        if not self.exists():
            self._set_default()
        data = self.read()
        return {k: data.get(k, default) for k in keys}

"""Tests for koyo.json_cache.JSONCache."""

import os

import pytest

from koyo import json_cache as json_cache_mod
from koyo.json_cache import JSONCache


class MyCache(JSONCache):
    FILENAME = "cache.json"


@pytest.fixture
def cache(tmp_path):
    return MyCache(tmp_path)


# ---------------------------------------------------------------------------
# Basic read / write
# ---------------------------------------------------------------------------


def test_setitem_getitem_roundtrip(cache):
    cache["key"] = "value"
    assert cache["key"] == "value"


def test_setitem_int(cache):
    cache["count"] = 42
    assert cache["count"] == 42


def test_setitem_bool(cache):
    cache["flag"] = True
    assert cache["flag"] is True


def test_setitem_float(cache):
    cache["pi"] = 3.14
    assert cache["pi"] == pytest.approx(3.14)


# ---------------------------------------------------------------------------
# __contains__
# ---------------------------------------------------------------------------


def test_contains_present(cache):
    cache["x"] = 1
    assert "x" in cache


def test_contains_absent(cache):
    assert "missing" not in cache


# ---------------------------------------------------------------------------
# __delitem__ / remove / remove_multiple
# ---------------------------------------------------------------------------


def test_delitem(cache):
    cache["a"] = 1
    del cache["a"]
    assert "a" not in cache


def test_remove(cache):
    cache["b"] = 2
    cache.remove("b")
    assert "b" not in cache


def test_remove_nonexistent(cache):
    # Should not raise
    cache.remove("nonexistent")


def test_remove_multiple(cache):
    cache["a"] = 1
    cache["b"] = 2
    cache["c"] = 3
    cache.remove_multiple("a", "b")
    assert "a" not in cache
    assert "b" not in cache
    assert "c" in cache


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


def test_clear_empties_cache(cache):
    cache["x"] = 1
    cache["y"] = 2
    cache.clear()
    assert list(cache.keys()) == []


# ---------------------------------------------------------------------------
# update
# ---------------------------------------------------------------------------


def test_update_merges_keys(cache):
    cache["a"] = 1
    cache.update(b=2, c=3)
    assert cache["a"] == 1
    assert cache["b"] == 2
    assert cache["c"] == 3


# ---------------------------------------------------------------------------
# get with default
# ---------------------------------------------------------------------------


def test_get_existing(cache):
    cache["k"] = 99
    assert cache.get("k") == 99


def test_get_default(cache):
    assert cache.get("missing", "default") == "default"


def test_get_default_none(cache):
    assert cache.get("missing") is None


# ---------------------------------------------------------------------------
# as_dict / as_str
# ---------------------------------------------------------------------------


def test_as_dict(cache):
    cache["a"] = 1
    cache["b"] = 2
    d = cache.as_dict()
    assert d == {"a": 1, "b": 2}


def test_as_dict_exclude(cache):
    cache["a"] = 1
    cache["b"] = 2
    d = cache.as_dict(exclude=("b",))
    assert "b" not in d
    assert "a" in d


def test_as_str(cache):
    cache["x"] = 10
    s = cache.as_str()
    assert "x" in s
    assert "10" in s


def test_as_str_empty(cache):
    assert cache.as_str() == ""


# ---------------------------------------------------------------------------
# format_value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("true", True),
        ("True", True),
        ("false", False),
        ("False", False),
        ("42", 42),
        ("3.14", 3.14),
        ("hello", "hello"),
        (123, 123),
        (True, True),
    ],
)
def test_format_value(raw, expected):
    result = MyCache.format_value(raw)
    assert result == expected


# ---------------------------------------------------------------------------
# keys / items
# ---------------------------------------------------------------------------


def test_keys(cache):
    cache["a"] = 1
    cache["b"] = 2
    assert set(cache.keys()) == {"a", "b"}


def test_items(cache):
    cache["a"] = 1
    pairs = dict(cache.items())
    assert pairs["a"] == 1


# ---------------------------------------------------------------------------
# exists / name / repr
# ---------------------------------------------------------------------------


def test_exists_false_initially(tmp_path):
    c = MyCache(tmp_path / "new_dir")
    assert not c.exists()


def test_exists_true_after_write(cache):
    cache["k"] = 1
    assert cache.exists()


def test_name(tmp_path):
    c = MyCache(tmp_path / "my_project")
    assert c.name == "my_project"


def test_repr(cache):
    assert "MyCache" in repr(cache)


def test_iter_yields_keys(cache):
    # without __iter__, `for k in cache` fell back to __getitem__(0) and raised KeyError
    cache["a"] = 1
    cache["b"] = 2
    assert sorted(cache) == ["a", "b"]
    assert {k for k in cache} == {"a", "b"}


def test_iter_empty(tmp_path):
    assert list(MyCache(tmp_path)) == []


def test_empty_cache_is_truthy(tmp_path):
    # no __len__ on purpose: `if reader.tags:` must keep meaning "has a cache object", not "has keys"
    assert bool(MyCache(tmp_path)) is True


# ---------------------------------------------------------------------------
# in-memory copy validated by the file's mtime/size/inode
# ---------------------------------------------------------------------------


@pytest.fixture
def fs_ops(monkeypatch):
    """Count `os.stat` calls on, and JSON reads of, cache files."""
    counts = {"stat": 0, "read": 0}
    real_stat, real_read = os.stat, json_cache_mod.read_json

    def stat(path, *args, **kwargs):
        if str(path).endswith(".json"):
            counts["stat"] += 1
        return real_stat(path, *args, **kwargs)

    def read_json(path):
        counts["read"] += 1
        return real_read(path)

    monkeypatch.setattr(json_cache_mod.os, "stat", stat)
    monkeypatch.setattr(json_cache_mod, "read_json", read_json)
    return counts


def test_access_costs_one_stat_and_file_is_read_once(cache, fs_ops):
    cache["a"] = 1
    fs_ops.update(stat=0, read=0)
    assert cache.get("a") == 1
    assert fs_ops == {"stat": 1, "read": 1}
    assert cache.get("a") == 1
    assert cache["a"] == 1
    assert "a" in cache
    assert fs_ops == {"stat": 4, "read": 1}


def test_cache_refreshes_after_external_write(cache, tmp_path):
    cache["a"] = 1
    assert cache["a"] == 1
    st = os.stat(cache.path)
    # in-place rewrite with the same size and inode: only the bumped mtime tells the change apart
    with open(cache.path, "w") as f_ptr:
        f_ptr.write('{"a": 2}')
    os.utime(cache.path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert cache["a"] == 2
    # another instance writing (atomic replace) is seen as well
    other = MyCache(tmp_path)
    other["a"] = 3
    assert cache["a"] == 3


def test_cache_refreshes_after_own_write_with_unchanged_mtime(cache):
    cache["a"] = 1
    assert cache["a"] == 1
    st = os.stat(cache.path)
    cache["a"] = 2  # same file size as before
    os.utime(cache.path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert cache["a"] == 2


def test_cached_data_is_not_shared_with_callers(cache):
    cache.write({"nested": [1, 2]})
    data = cache.read()
    data["nested"].append(3)
    data["new"] = True
    assert cache.read() == {"nested": [1, 2]}


def test_deleted_file_is_not_served_from_cache(cache):
    cache["a"] = 1
    assert cache.get("a") == 1
    cache.path.unlink()
    assert cache.read() == {}
    assert cache.get("a") is None
    assert cache.exists()  # `get` still creates the default (empty) file, as before


def test_missing_file_get_creates_default_file(tmp_path):
    c = MyCache(tmp_path / "new")
    assert c.get("x", 5) == 5
    assert c.exists()
    with pytest.raises(KeyError):
        c["x"]


def test_set_default_override_is_used(tmp_path):
    class DefaultCache(JSONCache):
        FILENAME = "default.json"

        def _set_default(self):
            self.write({"x": 1})

    c = DefaultCache(tmp_path)
    assert c.get("x") == 1
    c.write_key("y", 2)
    assert c.as_dict() == {"x": 1, "y": 2}

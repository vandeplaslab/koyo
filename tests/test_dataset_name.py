"""Tests for koyo.dataset_name."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from koyo.dataset_name import (
    ENV_KEY,
    DatasetName,
    check_path_budget,
    estimate_max_path,
    format_roi,
    raw_name,
    same_source,
    sanitize_stem,
)

# file with one dataset folder name per line, e.g. created by `ai-agents/scripts/collect_dataset_names.py`
GOLDEN_ENV = "KOYO_GOLDEN_DATASET_NAMES"

# Legacy name patterns seen in real data (stems anonymized).
LEGACY_NAMES = [
    "200222_Sample_roi=#0",
    "200222_Sample_roi=#all",
    "200222_Sample_roi=#132",
    "200222_Sample_roi=#0-3,5",
    "200222_Sample_roi=#0_mz=fix",
    "200222_Sample_roi=#1_mz=fix",
    "200222_Sample_roi=#0_dt=fix",
    "200222_Sample_roi=#0_im=fix",
    "200222_Sample_roi=#0_align=fix",
    "200222_Sample_roi=#0_dt=fix_mz=fix",
    "200222_Sample_roi=#0_dt=fix_repacked-v9",
    "200222_Sample_roi=#0_repacked",
    "200222_Sample_roi=#0_dt_calibrated=fix",
    "200222_Sample_roi=#0_mz=fix_mz=unfix",
    "200222_Sample_roi=#0_norm=TIC",
    "200222_Sample_roi=#0_roi_merged",
    "200222_Sample_roi=#0_merged",
    "example roi=#0",
]


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_KEY, raising=False)


@pytest.mark.parametrize(
    ("legacy", "v2"),
    [
        ("X_roi=#0", "X_roi-0"),
        ("X_roi=#all", "X_roi-all"),
        ("X_roi=#0-3,5", "X_roi-0to3+5"),
        ("X_roi=#0_mz=fix", "X_roi-0_al-mz"),
        ("X_roi=#0_dt=fix", "X_roi-0_al-im"),
        ("X_roi=#0_im=fix", "X_roi-0_al-im"),
        ("X_roi=#0_align=fix", "X_roi-0_al-mzim"),
        ("X_roi=#0_dt=fix_mz=fix", "X_roi-0_al-mzim"),
        ("X_roi=#0_dt_calibrated=fix", "X_roi-0_cal-im"),
        ("X_roi=#0_norm=TIC", "X_roi-0_norm-tic"),
        ("X_roi=#0_dt=fix_repacked-v9", "X_roi-0_al-im"),
        ("X_roi=#0_mz=fix_mz=unfix", "X_roi-0"),
        ("X_roi=#0_merged", "X-merged_roi-0"),
        ("example roi=#0", "example_roi-0"),
    ],
)
def test_legacy_to_v2(legacy: str, v2: str) -> None:
    name = DatasetName.parse(legacy + ".data")
    assert name.scheme == "legacy"
    assert name.format("v2") == v2
    assert name.format() == legacy
    assert DatasetName.parse(v2).key() == name.key()


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_legacy_round_trip(name: str) -> None:
    parsed = DatasetName.parse(name)
    assert parsed.scheme == "legacy"
    assert parsed.format("legacy") == name
    assert parsed.format() == name
    # v2 form parses back to the same content
    again = DatasetName.parse(parsed.format("v2"))
    assert again.scheme == "v2"
    assert (again.key(), again.align, again.cal, again.norm) == (parsed.key(), parsed.align, parsed.cal, parsed.norm)


@pytest.mark.parametrize(
    "name",
    [
        "X_roi-0",
        "X_roi-all",
        "X_roi-0to3+5",
        "X_roi-0_al-mz",
        "X_roi-0_al-im",
        "X_roi-0_al-mzim",
        "X_roi-0_al-im_cal-im",
        "X_roi-0_al-mzim_cal-im_norm-tic",
        "2026_12_05_SAMPLE-A_roi-0_al-mz",
    ],
)
def test_v2_round_trip(name: str) -> None:
    parsed = DatasetName.parse(f"/some/folder/{name}.data")
    assert parsed.scheme == "v2"
    assert parsed.format() == name
    assert str(parsed) == name


def test_v2_parsing_is_anchored_on_the_right() -> None:
    name = DatasetName.parse("liver_roi-1_al-mz_roi-0_al-im")
    assert name.stem == "liver_roi-1_al-mz"
    assert (name.roi, name.align) == ("0", "im")
    name = DatasetName.parse("liver_im_roi-0")
    assert (name.stem, name.align) == ("liver_im", None)


@pytest.mark.parametrize(
    "name", ["example", "ims", "EXAMPLE_SYNTHETIC_M", "D:\\DATA\\folder\\EXAMPLE.data", "kidney-multi"]
)
def test_unstructured_names(name: str) -> None:
    parsed = DatasetName.parse(name)
    assert parsed.scheme == "none"
    assert parsed.roi is None
    assert parsed.format() == parsed.format("v2") == parsed.stem


def test_unstructured_name_derivations_use_legacy_tokens() -> None:
    name = DatasetName.parse("example.data")
    assert name.with_align("mz").format() == "example_mz=fix"
    assert DatasetName.parse("example_mz=fix").is_mz_aligned
    assert DatasetName.parse("example_mz=fix").key() == name.key()


def test_new_names() -> None:
    assert DatasetName.new("2026.12.05 SAMPLE A", 0).format() == "2026_12_05-SAMPLE-A_roi-0"
    assert DatasetName.new("X", None).format() == "X_roi-all"
    assert DatasetName.new("X", [0, 1, 2, 3, 5]).format() == "X_roi-0to3+5"
    assert DatasetName.new("X", [0, 1, 2, 3, 5], scheme="legacy").format() == "X_roi=#0-3,5"


def test_new_names_follow_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_KEY, "legacy")
    assert DatasetName.new("X", 0).format() == "X_roi=#0"
    monkeypatch.setenv(ENV_KEY, "v2")
    assert DatasetName.parse("X_roi=#0").with_align("mz").format() == "X_roi-0_al-mz"
    assert DatasetName.parse("X_roi=#0_mz=fix").format("v2") == "X_roi-0_al-mz"


@pytest.mark.parametrize("env", ["v2", "legacy"])
def test_existing_names_ignore_env(monkeypatch: pytest.MonkeyPatch, env: str) -> None:
    # parsed names and their raw names point to folders on disk, so the environment variable must not change them
    monkeypatch.setenv(ENV_KEY, env)
    for name, raw in [("X_roi=#0_dt=fix", "X_roi=#0"), ("X_roi-0_al-mzim", "X_roi-0"), ("X_roi-0_repacked", "X_roi-0")]:
        assert DatasetName.parse(name).format() == name
        assert DatasetName.parse(name).raw.format() == raw
        assert raw_name(name) == raw


def test_steps_keep_the_input_scheme() -> None:
    v2 = DatasetName.parse("X_roi-0")
    assert v2.with_align("mz").format() == "X_roi-0_al-mz"
    assert v2.with_align("mz").with_align("im").format() == "X_roi-0_al-mzim"
    assert v2.with_align("mzim").without_align("mz").format() == "X_roi-0_al-im"
    assert v2.with_align("mz").without_align("mz").format() == "X_roi-0"
    assert v2.with_cal("im").format() == "X_roi-0_cal-im"
    assert v2.with_norm("0-95% TIC").format() == "X_roi-0_norm-095tic"

    legacy = DatasetName.parse("X_roi=#0")
    # the legacy spelling appends tokens exactly as the old writers did
    assert legacy.with_align("mz").format() == "X_roi=#0_mz=fix"
    assert legacy.with_align("im").with_align("mz").format() == "X_roi=#0_dt=fix_mz=fix"
    assert legacy.with_align("mzim").format() == "X_roi=#0_align=fix"
    assert legacy.with_align("mz").without_align("mz").format() == "X_roi=#0_mz=fix_mz=unfix"
    assert legacy.with_cal("im").format() == "X_roi=#0_dt_calibrated=fix"
    assert legacy.with_norm("TIC").format() == "X_roi=#0_norm=TIC"
    # the semantic content is the same in both schemes
    assert legacy.with_align("im").with_align("mz").format("v2") == "X_roi-0_al-mzim"


def test_with_roi() -> None:
    assert DatasetName.parse("X_roi-0").with_roi([0, 1, 2]).format() == "X_roi-0to2"
    assert DatasetName.parse("X_roi=#0").with_roi([0, 1, 2]).format() == "X_roi=#0-2"
    assert DatasetName.parse("example roi=#0").with_roi("all").format() == "example roi=#all"


def test_raw() -> None:
    assert raw_name("X_roi=#0_dt=fix_repacked-v9.data") == "X_roi=#0"
    assert raw_name("X_roi=#0_align=fix") == "X_roi=#0"
    assert raw_name("example roi=#0_mz=fix") == "example roi=#0"
    assert raw_name("X_roi-0_al-mzim_cal-im") == "X_roi-0"
    assert raw_name("example_mz=fix") == "example"
    assert raw_name("example") == "example"
    assert DatasetName.parse("X_roi=#0_merged").raw.format() == "X_roi=#0_merged"
    assert DatasetName.parse("X_roi-0").with_align("mz").raw.format() == "X_roi-0"
    assert DatasetName.parse("X_roi-0").with_align("mz").raw.format("legacy") == "X_roi=#0"


def test_same_source() -> None:
    assert same_source("X_roi=#0_dt=fix.data", "X_roi-0_al-mzim.data")
    assert same_source("X Y_roi=#0", "X-Y_roi-0")
    assert not same_source("X_roi=#0", "X_roi=#1")
    assert not same_source("X_roi=#0", "X_roi=#0_merged")


def test_roi_values() -> None:
    assert DatasetName.parse("X_roi=#0-3,5").roi_list == [0, 1, 2, 3, 5]
    assert DatasetName.parse("X_roi-all").roi_list == "all"
    assert DatasetName.parse("X").roi_list is None
    assert DatasetName.parse("X_roi=#7_mz=fix").roi_label == 7
    assert DatasetName.parse("X_roi-0to3+5").roi_label == "0-3,5"
    assert DatasetName.parse("X_roi=#all").roi_label == "all"


@pytest.mark.parametrize(
    ("roi", "expected"),
    [
        (None, "all"),
        ([], "all"),
        ("all", "all"),
        (3, "3"),
        ([3], "3"),
        ([5, 0, 1, 2, 3], "0to3+5"),
        ("0-3,5", "0to3+5"),
    ],
)
def test_format_roi(roi: object, expected: str) -> None:
    assert format_roi(roi) == expected  # type: ignore[arg-type]


def test_format_roi_numpy() -> None:
    np = pytest.importorskip("numpy")
    assert format_roi(np.int64(4)) == "4"
    assert format_roi(np.array([1, 2, 3])) == "1to3"


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("2026.12.05 SAMPLE A", "2026_12_05-SAMPLE-A"),
        ("a__b--c", "a_b-c"),
        ("_a(b)#c=_", "a-b-c"),
        ("plain_name-1", "plain_name-1"),
    ],
)
def test_sanitize_stem(stem: str, expected: str) -> None:
    assert sanitize_stem(stem) == expected


def test_flags() -> None:
    name = DatasetName.parse("X_roi=#0_align=fix")
    assert name.is_mz_aligned and name.is_im_aligned
    name = DatasetName.parse("X_roi-0_al-im")
    assert not name.is_mz_aligned and name.is_im_aligned


def test_path_budget(tmp_path: Path) -> None:
    short = tmp_path / "X_roi-0.data"
    assert estimate_max_path(short) == len(str(tmp_path / "X_roi-0.analysis")) + 1 + 100
    assert check_path_budget(short, strict=True) < 240

    long = tmp_path / ("a" * 200 + "_roi-0.data")
    with pytest.raises(ValueError, match="Windows"):
        check_path_budget(long, strict=True)
    with pytest.warns(UserWarning, match="Windows"):
        check_path_budget(long, strict=False)


def _golden_names() -> list[str]:
    path = os.environ.get(GOLDEN_ENV)
    if not path or not Path(path).exists():
        return []
    lines = Path(path).read_text().splitlines()
    return [line.strip() for line in lines if line.strip().endswith(".data")]


@pytest.mark.skipif(not _golden_names(), reason=f"set {GOLDEN_ENV} to a file with real dataset names")
def test_golden_names() -> None:
    names = _golden_names()
    new_names: dict[str, str] = {}
    collisions = []
    for folder in names:
        parsed = DatasetName.parse(folder)
        # every legacy name formats back to exactly the original
        assert parsed.format("legacy") == folder.removesuffix(".data").rsplit("\\", 1)[-1]
        if parsed.scheme != "none":
            new = parsed.format("v2")
            if new in new_names:
                collisions.append((new_names[new], folder))
            new_names[new] = folder
    # collisions are expected for some data (e.g. repacked copies); they are reported, never resolved silently
    print(f"{len(names)} names, {len(new_names)} v2 names, collisions: {collisions}")


def test_dropped_tokens_are_recorded() -> None:
    assert DatasetName.parse("X_roi=#0_dt=fix_repacked-v9").dropped == ("_repacked-v9",)
    assert DatasetName.parse("X_roi=#0_sparse_opt").dropped == ("_sparse_opt",)
    assert DatasetName.parse("X_roi=#0_mz=fix").dropped == ()

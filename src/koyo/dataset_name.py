"""Parse and format imaging mass spectrometry dataset names.

Two naming schemes are supported:

- ``v2`` (current): ``<stem>_roi-<sel>[_al-<what>][_cal-<what>][_norm-<name>]``, e.g. ``sample_roi-0_al-mzim``.
- ``legacy``: ``<stem>_roi=#<sel>[_mz=fix][_dt=fix][_align=fix]...``, e.g. ``sample_roi=#0_align=fix``.

Names that follow neither scheme parse with ``scheme="none"``: the whole name is the stem and there is no ROI.

The default scheme is controlled by the ``IMSPY_DATASET_NAMING`` environment variable (``v2`` or ``legacy``):

- unset: new datasets use ``v2``; datasets derived from an existing one (alignment, calibration, ...) keep the scheme
  of their input, so legacy projects stay consistent;
- ``legacy`` or ``v2``: every name is formatted in that scheme.

See ``ai-agents/dataset-naming.md`` for the full specification.
"""

from __future__ import annotations

import numbers
import os
import re
import sys
import typing as ty
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

Scheme = ty.Literal["v2", "legacy", "none"]
FormatScheme = ty.Literal["v2", "legacy"]

ENV_KEY = "IMSPY_DATASET_NAMING"
#: Folder suffixes that are removed before parsing.
SUFFIXES = (".data", ".analysis")
#: Characters reserved for paths inside ``<name>.data`` and ``<name>.analysis``.
INTERNAL_PATH_RESERVE = 100
#: Above this full path length a warning is emitted.
PATH_WARN_LENGTH = 240
#: Windows ``MAX_PATH`` minus the terminating null character.
PATH_MAX_LENGTH = 259

_ALIGN_VALUES = ("mz", "im", "mzim")
_ROI_V2 = r"all|\d+(?:to\d+)?(?:\+\d+(?:to\d+)?)*"
_V2_PATTERN = re.compile(
    rf"^(?P<stem>.+?)_roi-(?P<roi>{_ROI_V2})"
    r"(?:_al-(?P<al>mzim|mz|im))?"
    r"(?:_cal-(?P<cal>mzim|mz|im))?"
    r"(?:_norm-(?P<norm>[a-z0-9]+))?$"
)
_LEGACY_ROI = re.compile(r"[_ ]roi=#(?P<roi>all|\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)$")
# legacy tokens are removed from the end of the name, so more specific tokens must come first
_LEGACY_TOKENS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"_dt_calibrated=fix$"), "cal:im"),
    (re.compile(r"_mz=fix$"), "al:mz"),
    (re.compile(r"_(?:dt|im)=fix$"), "al:im"),
    (re.compile(r"_align=fix$"), "al:mzim"),
    (re.compile(r"_mz=unfix$"), "unal:mz"),
    (re.compile(r"_(?:dt|im)=unfix$"), "unal:im"),
    (re.compile(r"_align=unfix$"), "unal:mzim"),
    (re.compile(r"_repacked(?:-[A-Za-z0-9.]+)?$"), "drop"),
    (re.compile(r"_sparse(?:_opt)?$"), "drop"),
    (re.compile(r"_roi_merged$"), "drop"),
    (re.compile(r"_merged$"), "merged"),
    (re.compile(r"_norm=(?P<value>[^=]+?)$"), "norm"),
)
_LEGACY_ALIGN_TOKEN = {"mz": "_mz=fix", "im": "_dt=fix", "mzim": "_align=fix"}
_LEGACY_UNALIGN_TOKEN = {"mz": "_mz=unfix", "im": "_dt=unfix", "mzim": "_align=unfix"}
_LEGACY_CAL_TOKEN = {"mz": "_mz_calibrated=fix", "im": "_dt_calibrated=fix", "mzim": "_mzim_calibrated=fix"}


def sanitize_stem(name: str) -> str:
    """Return a stem that only uses ``[A-Za-z0-9_-]``.

    Periods become ``_``, spaces and other characters become ``-``, runs of ``_`` or ``-`` collapse to one and leading
    or trailing ``_``/``-`` are removed.
    """
    name = str(name).replace(".", "_").replace(" ", "-")
    name = re.sub(r"[^A-Za-z0-9_-]", "-", name)
    name = re.sub(r"_{2,}", "_", name)
    name = re.sub(r"-{2,}", "-", name)
    return name.strip("_-")


def sanitize_value(value: str) -> str:
    """Return a lowercase ``[a-z0-9]`` value for use in a ``key-value`` part of a name."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _bunch(rois: ty.Iterable[int]) -> list[tuple[int, int]]:
    """Group integers into sorted, consecutive ``(first, last)`` ranges."""
    values = sorted({int(v) for v in rois})
    groups: list[tuple[int, int]] = []
    for value in values:
        if groups and value == groups[-1][1] + 1:
            groups[-1] = (groups[-1][0], value)
        else:
            groups.append((value, value))
    return groups


def format_roi(roi: int | str | ty.Iterable[int] | None) -> str:
    """Return the v2 ROI selection, e.g. ``0``, ``all`` or ``0to3+5``.

    ``None``, ``"all"`` and an empty sequence mean all ROIs. Legacy (``0-3,5``) and v2 strings are accepted.
    """
    if roi is None:
        return "all"
    if isinstance(roi, str):
        roi = roi.strip().removeprefix("#")
        if roi == "all" or roi == "":
            return "all"
        if re.fullmatch(_ROI_V2, roi):
            return roi
        return format_roi(_parse_roi_list(roi.replace("-", "to").replace(",", "+")))
    if isinstance(roi, numbers.Integral):
        return str(int(roi))
    groups = _bunch(roi)
    if not groups:
        return "all"
    return "+".join(str(a) if a == b else f"{a}to{b}" for a, b in groups)


def _parse_roi_list(sel: str) -> list[int]:
    """Expand a v2 ROI selection into a list of integers."""
    values: list[int] = []
    for part in sel.split("+"):
        if "to" in part:
            first, last = part.split("to")
            values.extend(range(int(first), int(last) + 1))
        else:
            values.append(int(part))
    return values


def _roi_to_legacy(sel: str) -> str:
    """Convert a v2 ROI selection (``0to3+5``) to the legacy form (``0-3,5``)."""
    return sel.replace("to", "-").replace("+", ",")


def _roi_from_legacy(sel: str) -> str:
    """Convert a legacy ROI selection (``0-3,5``) to the v2 form (``0to3+5``)."""
    return sel.replace("-", "to").replace(",", "+")


def _merge(current: str | None, what: str) -> str:
    """Merge alignment/calibration values, keeping ``mz`` before ``im``."""
    if what not in _ALIGN_VALUES:
        raise ValueError(f"Expected one of {_ALIGN_VALUES}, got '{what}'.")
    return "".join(p for p in ("mz", "im") if p in (current or "") or p in what)


def _remove(current: str | None, what: str) -> str | None:
    """Remove alignment/calibration values."""
    if what not in _ALIGN_VALUES:
        raise ValueError(f"Expected one of {_ALIGN_VALUES}, got '{what}'.")
    remaining = "".join(p for p in ("mz", "im") if p in (current or "") and p not in what)
    return remaining or None


def env_scheme() -> FormatScheme | None:
    """Return the scheme forced through ``IMSPY_DATASET_NAMING``, if any."""
    value = os.environ.get(ENV_KEY, "").strip().lower()
    if value in ("v2", "legacy"):
        return ty.cast(FormatScheme, value)
    return None


def default_scheme() -> FormatScheme:
    """Return the scheme used for new datasets (``v2`` unless ``IMSPY_DATASET_NAMING`` says otherwise)."""
    return env_scheme() or "v2"


@dataclass(frozen=True)
class DatasetName:
    """Parsed dataset name.

    Create instances with `DatasetName.parse` (existing datasets) or `DatasetName.new` (new conversions). Methods that
    describe a processing step (`with_align`, `with_cal`, ...) return a new instance that keeps the scheme of the
    input, so that `format` gives a name that is consistent with the rest of the project.
    """

    stem: str
    roi: str | None = None
    align: str | None = None
    cal: str | None = None
    norm: str | None = None
    scheme: Scheme = "v2"
    #: Legacy tokens that the v2 name drops, as spelled in the name (e.g. ``_repacked-v9``, ``_sparse``).
    dropped: tuple[str, ...] = ()
    #: Exact legacy spelling of this name. Set for legacy (and unparsed) names so that they round-trip exactly.
    legacy: str | None = None
    #: Legacy spelling of the unprocessed dataset (stem and ROI, without processing tokens).
    legacy_raw: str | None = None
    #: Legacy text in front of ``roi=#``, including the separator (``_`` or a space).
    legacy_prefix: str | None = None
    #: True for names read from disk (`parse`) and their `raw` names. They always format in their own scheme, so that
    #: they point to the folder that exists; only new and derived names follow ``IMSPY_DATASET_NAMING``.
    existing: bool = field(default=False, compare=False)

    # ------------------------------------------------------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def new(
        cls, stem: str, roi: int | str | ty.Iterable[int] | None = None, scheme: FormatScheme | None = None
    ) -> DatasetName:
        """Create the name of a new dataset (e.g. a conversion of a raw file).

        Parameters
        ----------
        stem : str
            Name of the source, e.g. the raw file name without extension. It is sanitized for the v2 scheme.
        roi : int | str | Iterable[int] | None
            Region(s) of interest; ``None`` or an empty sequence means all ROIs.
        scheme : {"v2", "legacy"}, optional
            Scheme to use; defaults to `default_scheme`.
        """
        scheme = scheme or default_scheme()
        sel = format_roi(roi)
        if scheme == "legacy":
            legacy = f"{stem}_roi=#{_roi_to_legacy(sel)}"
            return cls(
                stem=str(stem), roi=sel, scheme="legacy", legacy=legacy, legacy_raw=legacy, legacy_prefix=f"{stem}_"
            )
        return cls(stem=sanitize_stem(stem), roi=sel, scheme="v2")

    @classmethod
    def parse(cls, name: str | os.PathLike[str]) -> DatasetName:
        """Parse a dataset name or path.

        Only the last path component is used, and a ``.data`` or ``.analysis`` suffix is removed. Parsing never fails:
        names that follow neither scheme are returned with ``scheme="none"``.
        """
        return replace(cls._parse(_strip_suffix(name)), existing=True)

    @classmethod
    def _parse(cls, name: str) -> DatasetName:
        match = _V2_PATTERN.match(name)
        if match:
            return cls._from_v2_match(match)

        remainder = name
        tokens: list[tuple[str, str | None]] = []  # (kind, value), collected from the end
        found_token = True
        while found_token:
            found_token = False
            for pattern, kind in _LEGACY_TOKENS:
                token_match = pattern.search(remainder)
                if token_match and token_match.start() > 0:
                    tokens.append((kind, token_match.groupdict().get("value", token_match.group(0))))
                    remainder = remainder[: token_match.start()]
                    found_token = True
                    break
        tokens.reverse()

        legacy_raw = remainder + ("_merged" if any(kind == "merged" for kind, _ in tokens) else "")
        roi_match = _LEGACY_ROI.search(remainder)
        if roi_match and roi_match.start() > 0:
            base = cls(
                stem=remainder[: roi_match.start()],
                roi=_roi_from_legacy(roi_match.group("roi")),
                scheme="legacy",
                legacy=name,
                legacy_raw=legacy_raw,
                legacy_prefix=remainder[: roi_match.start() + 1],
            )
        elif tokens:
            v2_match = _V2_PATTERN.match(remainder)
            if v2_match:
                # a v2 name with legacy decorations such as `_repacked`
                base = replace(cls._from_v2_match(v2_match), legacy=name, legacy_raw=legacy_raw)
            else:
                base = cls(stem=remainder, scheme="legacy", legacy=name, legacy_raw=legacy_raw)
        else:
            return cls(stem=name, scheme="none", legacy=name, legacy_raw=name)

        align, cal, norm, stem = base.align, base.cal, base.norm, base.stem
        dropped: list[str] = list(base.dropped)
        for kind, value in tokens:
            if kind.startswith("al:"):
                align = _merge(align, kind[3:])
            elif kind.startswith("unal:"):
                align = _remove(align, kind[5:])
            elif kind.startswith("cal:"):
                cal = _merge(cal, kind[4:])
            elif kind == "norm":
                norm = sanitize_value(value or "") or None
            elif kind == "merged":
                stem = f"{stem}-merged"
            else:
                dropped.append(value or kind)  # the token itself, e.g. `_repacked-v9`
        dropped_tokens = tuple(dropped)
        return replace(base, stem=stem, align=align, cal=cal, norm=norm, dropped=dropped_tokens)

    @classmethod
    def _from_v2_match(cls, match: re.Match[str]) -> DatasetName:
        return cls(
            stem=match.group("stem"),
            roi=match.group("roi"),
            align=match.group("al"),
            cal=match.group("cal"),
            norm=match.group("norm"),
            scheme="v2",
        )

    # ------------------------------------------------------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------------------------------------------------------
    def resolve_scheme(self, scheme: FormatScheme | None = None) -> FormatScheme:
        """Return the scheme `format` would use."""
        if scheme:
            return scheme
        forced = env_scheme()
        if forced and not self.existing:
            return forced
        return "legacy" if self.scheme == "none" else ty.cast(FormatScheme, self.scheme)

    def format(self, scheme: FormatScheme | None = None) -> str:
        """Return the folder name without the ``.data`` suffix.

        Parameters
        ----------
        scheme : {"v2", "legacy"}, optional
            Scheme to use. By default, the scheme of this name; new and derived names use ``IMSPY_DATASET_NAMING``
            instead when it is set. Names without a ROI (``scheme="none"``) cannot be written in the v2 scheme and
            always use their legacy spelling.
        """
        if scheme is None and self.existing and self.legacy is not None:
            return self.legacy  # exact spelling of a folder on disk, e.g. `X_roi-0_repacked`
        if self.resolve_scheme(scheme) == "v2" and self.roi is not None:
            return self._format_v2()
        return self._format_legacy()

    def _format_v2(self) -> str:
        parts = [sanitize_stem(self.stem), f"roi-{self.roi}"]
        if self.align:
            parts.append(f"al-{self.align}")
        if self.cal:
            parts.append(f"cal-{self.cal}")
        if self.norm:
            parts.append(f"norm-{self.norm}")
        return "_".join(parts)

    def _format_legacy(self) -> str:
        if self.legacy is not None:
            return self.legacy
        name = self.stem
        if self.roi is not None:
            name += f"_roi=#{_roi_to_legacy(self.roi)}"
        if self.align:
            name += _LEGACY_ALIGN_TOKEN[self.align]
        if self.cal:
            name += _LEGACY_CAL_TOKEN[self.cal]
        if self.norm:
            name += f"_norm={self.norm}"
        return name

    def to_path(self, parent: str | os.PathLike[str], scheme: FormatScheme | None = None) -> Path:
        """Return ``<parent>/<name>.data``."""
        return Path(parent) / f"{self.format(scheme)}.data"

    def __str__(self) -> str:
        return self.format()

    # ------------------------------------------------------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------------------------------------------------------
    def key(self) -> tuple[str, str | None]:
        """Return ``(stem, roi)``: the identity of the acquisition, independent of scheme and processing."""
        return sanitize_stem(self.stem), self.roi

    def same_source(self, other: DatasetName | str | os.PathLike[str]) -> bool:
        """Return True if ``other`` is the same acquisition (same stem and ROI), regardless of processing."""
        if not isinstance(other, DatasetName):
            other = DatasetName.parse(other)
        return self.key() == other.key()

    @property
    def raw(self) -> DatasetName:
        """Return the unprocessed dataset this one was derived from (same stem and ROI, no processing)."""
        if self.legacy_raw is None:
            return replace(self, align=None, cal=None, norm=None, dropped=(), legacy=None)
        return replace(self, align=None, cal=None, norm=None, dropped=(), legacy=self.legacy_raw)

    @property
    def roi_list(self) -> list[int] | ty.Literal["all"] | None:
        """Return the ROIs as a list of integers, ``"all"`` or ``None`` when the name has no ROI."""
        if self.roi is None:
            return None
        if self.roi == "all":
            return "all"
        return _parse_roi_list(self.roi)

    @property
    def roi_label(self) -> int | str | None:
        """Return the ROI as it was used before v2: an ``int`` for one ROI, ``"all"``, or the legacy selection."""
        if self.roi is None:
            return None
        if self.roi.isdigit():
            return int(self.roi)
        if self.roi == "all":
            return "all"
        return _roi_to_legacy(self.roi)

    @property
    def is_mz_aligned(self) -> bool:
        """Return True if the name says the dataset is m/z aligned."""
        return "mz" in (self.align or "")

    @property
    def is_im_aligned(self) -> bool:
        """Return True if the name says the dataset is ion mobility aligned."""
        return "im" in (self.align or "")

    # ------------------------------------------------------------------------------------------------------------------
    # Processing steps
    # ------------------------------------------------------------------------------------------------------------------
    def with_roi(self, roi: int | str | ty.Iterable[int] | None) -> DatasetName:
        """Return the name with a different ROI selection (e.g. after merging ROIs)."""
        sel = format_roi(roi)
        prefix = self.legacy_prefix if self.legacy_prefix is not None else f"{self.stem}_"
        legacy = f"{prefix}roi=#{_roi_to_legacy(sel)}"
        return replace(self, roi=sel, legacy=legacy, legacy_raw=legacy, legacy_prefix=prefix, existing=False)

    def with_align(self, what: str) -> DatasetName:
        """Return the name after m/z (``"mz"``), ion mobility (``"im"``) or both (``"mzim"``) alignment."""
        return self._step(align=_merge(self.align, what), token=_LEGACY_ALIGN_TOKEN[what])

    def without_align(self, what: str) -> DatasetName:
        """Return the name after undoing an alignment."""
        return self._step(align=_remove(self.align, what), token=_LEGACY_UNALIGN_TOKEN[what])

    def with_cal(self, what: str) -> DatasetName:
        """Return the name after a calibration that produced a new dataset (``"mz"``, ``"im"`` or ``"mzim"``)."""
        return self._step(cal=_merge(self.cal, what), token=_LEGACY_CAL_TOKEN[what])

    def with_norm(self, name: str) -> DatasetName:
        """Return the name after baking a normalization into the intensities."""
        value = sanitize_value(name)
        if not value:
            raise ValueError(f"Normalization name '{name}' has no usable characters.")
        return self._step(norm=value, token=f"_norm={name}")

    def _step(self, token: str, **changes: ty.Any) -> DatasetName:
        """Apply a processing step; the legacy spelling appends the step's token, as the old writers did."""
        legacy = self._format_legacy() + token
        legacy_raw = self.legacy_raw if self.legacy_raw is not None else self.raw._format_legacy()
        return replace(self, legacy=legacy, legacy_raw=legacy_raw, existing=False, **changes)


def _strip_suffix(name: str | os.PathLike[str]) -> str:
    """Return the last path component without a dataset suffix."""
    text = os.fspath(name).rstrip("/\\")
    text = re.split(r"[/\\]", text)[-1] if ("/" in text or "\\" in text) else text
    for suffix in SUFFIXES:
        if text.endswith(suffix):
            return text[: -len(suffix)]
    return text


def parse(name: str | os.PathLike[str]) -> DatasetName:
    """Parse a dataset name or path. Shortcut for `DatasetName.parse`."""
    return DatasetName.parse(name)


def raw_name(name: str | os.PathLike[str]) -> str:
    """Return the name of the unprocessed dataset, e.g. ``x_roi=#0`` for ``x_roi=#0_dt=fix.data``."""
    return DatasetName.parse(name).raw.format()


def same_source(a: str | os.PathLike[str] | DatasetName, b: str | os.PathLike[str] | DatasetName) -> bool:
    """Return True if two names refer to the same acquisition (stem and ROI), regardless of processing and scheme."""
    first = a if isinstance(a, DatasetName) else DatasetName.parse(a)
    return first.same_source(b)


def estimate_max_path(data_dir: str | os.PathLike[str]) -> int:
    """Estimate the longest full path that the dataset and its ``.analysis`` folder will produce."""
    analysis = Path(data_dir).absolute()
    analysis = analysis.with_name(_strip_suffix(analysis.name) + ".analysis")
    return len(str(analysis)) + 1 + INTERNAL_PATH_RESERVE


def check_path_budget(data_dir: str | os.PathLike[str], strict: bool | None = None) -> int:
    """Check that a new dataset will not produce paths that are too long for Windows.

    Parameters
    ----------
    data_dir : PathLike
        Path of the ``.data`` folder that is about to be created.
    strict : bool, optional
        Raise instead of warning when the limit is exceeded. Defaults to True on Windows only, because data is often
        synced from macOS/Linux to Windows.

    Returns
    -------
    int
        Estimated longest path.
    """
    if strict is None:
        strict = sys.platform == "win32"
    n = estimate_max_path(data_dir)
    if n > PATH_MAX_LENGTH:
        message = (
            f"Dataset '{data_dir}' will create paths of about {n} characters, more than Windows allows"
            f" ({PATH_MAX_LENGTH}). Use a shorter output folder or dataset name."
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message, stacklevel=2)
    elif n > PATH_WARN_LENGTH:
        warnings.warn(
            f"Dataset '{data_dir}' will create paths of about {n} characters, close to the Windows limit"
            f" ({PATH_MAX_LENGTH}).",
            stacklevel=2,
        )
    return n

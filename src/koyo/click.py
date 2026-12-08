"""Override click group to enable ordering."""

from __future__ import annotations

import glob
import os
import re
import sys
import traceback
import typing as ty
from ast import literal_eval
from pathlib import Path

import click
from loguru import logger
from natsort import natsorted

from koyo.typing import PathLike

ALLOW_EXTRA_ARGS = {"help_option_names": ["-h", "--help"], "ignore_unknown_options": True, "allow_extra_args": True}


class ByteSize(click.ParamType):
    """Byte count given as an integer or with a binary suffix, e.g. ``512KiB``, ``1M`` or ``2GB``."""

    name = "size"

    def convert(self, value, param, ctx) -> int:  # type: ignore[no-untyped-def]
        if isinstance(value, int):
            return value
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)(?:i?b)?\s*", str(value), flags=re.IGNORECASE)
        if match is None:
            self.fail(f"{value!r} is not a size such as 4096, 512KiB, 1MiB or 2GiB", param, ctx)
        number, unit = match.groups()
        return int(float(number) * 1024 ** ("kmgt".index(unit.lower()) + 1 if unit else 0))


class LazyChoice(click.Choice):
    """`click.Choice` whose options are computed on first use instead of at import time.

    Use it when building the list of choices is expensive (e.g. it requires importing heavy modules), so that the
    cost is only paid when the option is parsed or its help is rendered.

    Parameters
    ----------
    get_choices : Callable[[], Iterable[str]]
        Function returning the allowed values. It is called once and the result is cached.
    case_sensitive : bool
        Whether matching is case-sensitive.
    """

    def __init__(self, get_choices: ty.Callable[[], ty.Iterable[str]], case_sensitive: bool = True) -> None:
        # `click.Choice.__init__` is not called because it would evaluate `choices` eagerly
        self._get_choices = get_choices
        self._choices: tuple[str, ...] | None = None
        self.case_sensitive = case_sensitive

    @property  # type: ignore[override]
    def choices(self) -> tuple[str, ...]:
        """Return the allowed values, computing them on first access."""
        if self._choices is None:
            self._choices = tuple(self._get_choices())
        return self._choices


def expand_data_dirs(input_dir: str) -> list[str]:
    """Expand a path that may contain a glob wildcard into a list of matches.

    Parameters
    ----------
    input_dir : str
        Directory path, optionally containing ``*`` wildcards.

    Returns
    -------
    list of str
        Matched paths, or a single-element list with the original string if no
        wildcard is present.
    """
    if "*" in input_dir:
        return list(glob.glob(input_dir))
    return [input_dir]


def parse_paths(input_dirs: list[PathLike], absolute: bool = False, sort: bool = False) -> list[str]:
    """Expand a list of paths, resolving any glob patterns.

    Parameters
    ----------
    input_dirs : list of PathLike
        Input paths; each entry may contain ``*`` wildcards.
    absolute : bool, optional
        If ``True``, convert all results to absolute paths.
    sort : bool, optional
        If ``True``, return paths in natural sort order.

    Returns
    -------
    list of str
        Flattened, optionally sorted list of resolved path strings.
    """
    result = []
    for path in input_dirs:
        path = str(path)
        # clean-up paths
        if path.endswith("/"):
            path = path[0:-1]
        path = expand_data_dirs(path)
        if isinstance(path, list):
            result.extend(path)
    if absolute:
        result = [os.path.abspath(path) for path in result]
    if result and sort:
        return natsorted(result)
    return result


def cli_parse_paths(ctx, param, value) -> list[str]:
    """Click callback that expands glob patterns in the given paths (unsorted)."""
    return parse_paths(value)


def cli_parse_paths_sort(ctx, param, value) -> list[str]:
    """Click callback that expands glob patterns in the given paths and returns them naturally sorted."""
    return parse_paths(value, sort=True)


def cli_parse_paths_sort_auto_glob(ctx, param, value) -> list[str]:
    """Click callback that, if a single directory is given, expands it to its contents, then sorts naturally."""
    if len(value) == 1 and Path(value[0]).is_dir():
        value = [f"{value[0]}/*"]
    return parse_paths(value, sort=True)


def with_plugins(plugins, **kwargs):
    """A decorator to register external CLI commands to an instance of `click.Group()`.

    Parameters
    ----------
    plugins : iter
        An iterable of entry-point-like objects, each with a `load()` method and a `name`.
    kwargs : **kwargs, optional
        Additional keyword arguments passed to `group.add_command`.

    Returns
    -------
    decorator
        A function that takes a `click.Group()`, registers the plugins on it and returns the group.
    """

    def decorator(group):
        if not isinstance(group, click.Group):
            raise TypeError("Plugins can only be attached to an instance of click.Group()")  # noqa: TRY003

        for entry_point in plugins or ():
            try:
                group.add_command(entry_point.load(), **kwargs)
            except Exception:  # noqa: BLE001
                # Catch this so a busted plugin doesn't take down the CLI.
                # Handled by registering a dummy command that does nothing
                # other than explain the error.
                group.add_command(BrokenCommand(entry_point.name))

        return group

    return decorator


class BrokenCommand(click.Command):
    """Broken command.

    Rather than completely crash the CLI when a broken plugin is loaded, this
    class provides a modified help message informing the user that the plugin is
    broken and they should contact the owner.  If the user executes the plugin
    or specifies `--help` a traceback is reported showing the exception the
    plugin loader encountered.
    """

    def __init__(self, name):
        """Define the special help messages after instantiating a `click.Command()`."""
        click.Command.__init__(self, name)

        util_name = os.path.basename((sys.argv and sys.argv[0]) or __file__)

        if os.environ.get("CLICK_PLUGINS_HONESTLY"):  # pragma no cover
            icon = "\U0001f4a9"
        else:
            icon = "\u2020"

        self.help = (
            "\nWarning: entry point could not be loaded. Contact its author for help.\n\n\b\n" + traceback.format_exc()
        )
        self.short_help = icon + f" Warning: could not load plugin. See `{util_name} {self.name} --help`."

    def invoke(self, ctx):
        """Print the traceback instead of doing nothing."""
        click.echo(self.help, color=ctx.color)
        ctx.exit(1)

    def parse_args(self, ctx, args):
        return args


_verbosity_options = [
    click.option(
        "--verbose",
        "-v",
        "verbosity",
        default=1,
        count=True,
        help="Verbose output. This is an additive flag, e.g. `-vvv`.",
    ),
    click.option("--quiet", "-q", "verbosity", flag_value=0, help="Minimal output"),
    click.option("--debug", "verbosity", flag_value=5, help="Maximum output"),
]


def verbosity_options(func: ty.Callable) -> ty.Callable:
    """Verbosity options."""
    for option in reversed(_verbosity_options):
        func = option(func)
    return func


def dev_options(func: ty.Callable) -> ty.Callable:
    """Setup dev options."""
    from koyo.system import IS_PYINSTALLER

    if not IS_PYINSTALLER:
        func = click.option(
            "--dev",
            help="Flag to indicate that CLI should run in development mode and catch all errors.",
            default=False,
            is_flag=True,
            show_default=True,
        )(func)
    return func


def repr_filelist(filelist: ty.Sequence[PathLike]) -> str:
    """Return a semicolon-separated string of filenames (without directories).

    Parameters
    ----------
    filelist : sequence of PathLike
        Paths whose basenames should be joined.

    Returns
    -------
    str
        Basenames joined by ``"; "``.
    """
    res = [Path(file).name for file in filelist]
    return "; ".join(res)


def repr_iterable(iterable: ty.Sequence[ty.Any]):
    """Return a compact representation of a sequence for display purposes.

    Parameters
    ----------
    iterable : sequence
        Any sequence.  If it has more than 10 elements, a count summary is
        returned instead of the full sequence.

    Returns
    -------
    str or sequence or None
        Original sequence (≤10 items), ``"<n> items..."`` summary (>10 items),
        or ``None`` if *iterable* is not a ``Sequence``.
    """
    if iterable is None:
        return iterable
    if isinstance(iterable, ty.Sequence):
        n = len(iterable)
        if n > 10:
            return f"{n} items..."
        return iterable
    return None


def append(table: list[tuple[str, str, str]], name: str = "", param: str = "", value: ty.Any = "") -> None:
    """Append to table."""
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str) and len(value) > 120:
        value = "..." + str(value)[-120:]
    elif isinstance(value, (list, tuple)):
        value = repr_iterable(value)
    elif isinstance(value, bool):
        value = str(value)
    elif value is None:
        value = "<no value>"
    table.append((name, param, value))


def format_value(description: str, args: str, value: ty.Any) -> list[tuple[str, str, str]]:
    """Format value."""
    res = []
    # lists should be printed as multiple rows
    if isinstance(value, (tuple, list)):
        if len(value) > 0:
            append(res, description, args, value[0])
            for v in value[1::]:
                append(res, "", "", v)
        else:
            append(res, description, args, "<no value>")
    # dicts should be printed as multiple rows
    elif isinstance(value, dict):
        if len(value) > 0:
            for i, (k, v) in enumerate(value.items()):
                if i == 0:
                    append(res, description, args, f"{k}={v}")
                else:
                    append(res, "", "", f"{k}={v}")
        else:
            append(res, description, args, "<no value>")
    else:
        append(res, description, args, value)
    return res


def get_args_from_option(option: ty.Callable) -> str:
    """Return argument information from option."""
    if not hasattr(option, "__closure__"):
        raise ValueError(f"Option {option} does not have closure.")  # noqa: TRY003
    closure = option.__closure__
    if closure is None:
        raise ValueError(f"Option {option} does not have closure.")  # noqa: TRY003

    option_names: list[str] = []
    for cell in closure:
        if isinstance(cell.cell_contents, tuple):
            option_names = [value for value in cell.cell_contents if isinstance(value, str) and value.startswith("-")]
            if option_names:
                break
    if not option_names:
        raise ValueError(f"Could not extract option arguments from {option}.")  # noqa: TRY003
    option_names.sort(key=lambda value: (len(value.lstrip("-")), value))
    return "/".join(option_names)


class Parameter:
    """Parameter object."""

    __slots__ = ["args", "description", "value"]

    def __init__(self, description: str, args: str | ty.Callable | None, value: ty.Any | None = None):
        self.description = description
        self.args = get_args_from_option(args) if callable(args) else args
        self.value = value

    def with_value(self, value: ty.Any, description: str | None = None, args: str | None = None) -> Parameter:
        """Set the value of the parameter and return self."""
        return Parameter(description or self.description, args or self.args, value)

    def to_list(self) -> list[tuple[str, str, str]]:
        """Return formatted version of the value."""
        if self.value is not None:
            return format_value(self.description, self.args, self.value)
        return [(self.description, self.args, "<no value>")]


class Parameters:
    """Parameters class."""

    @classmethod
    def p(cls, description: str, args: str, value: ty.Any):
        """Return Parameter instance."""
        return Parameter(description, args, value)


def print_parameters(*parameters: Parameter, log: bool = True, silent: bool = False):
    """Print parameters as table."""
    from tabulate import tabulate

    if silent:
        return

    table = []
    for param in parameters:
        table.extend(param.to_list())
    table = tabulate(table, headers=["Name", "Parameter", "Value"], tablefmt="github")
    if not log:
        print(table)
    else:
        for line in table.split("\n"):
            logger.info(line)


def exception_msg(msg: str):
    """Log an error message together with the current exception traceback."""
    logger.exception(msg)


def error_msg(msg: str):
    """Display error message."""
    logger.error(msg)


def warning_msg(msg: str):
    """Display warning message."""
    logger.warning(msg)


def info_msg(msg: str):
    """Display info message."""
    logger.info(msg)


def success_msg(msg: str):
    """Display success message."""
    logger.info(msg)


def expand_dirs(input_dir: str) -> ty.Sequence[str]:
    """Expand data directory."""
    if "*" in str(input_dir):
        return glob.glob(input_dir)
    if isinstance(input_dir, (str, Path)):
        return [str(input_dir)]
    if isinstance(input_dir, ty.Sequence):
        return [str(path) for path in input_dir]
    return input_dir


# noinspection PyUnusedLocal
def arg_parse_path(ctx, param, value) -> list[Path]:
    """Click callback that strips quotes and trailing slashes, expands glob patterns and returns absolute Paths."""
    if value is None:
        return []
    res: list[str] = []
    if isinstance(value, (str, Path)):
        value = [value]
    for path in value:
        path = str(path).replace("'", "").replace('"', "")
        if path.endswith("/"):
            path = path[:-1]
        res.extend(expand_dirs(path))
    return [Path(path).absolute() for path in res]


# noinspection PyUnusedLocal
def arg_split_str(ctx, param, value):
    """Split a comma-separated string into a list of stripped strings (or None)."""
    if value is None:
        return None
    return [arg.strip() for arg in value.split(",")]


# noinspection PyUnusedLocal
def arg_split_float(ctx, param, value):
    """Split a comma-separated string into a list of floats (or None)."""
    if value is None:
        return None
    return [float(arg.strip()) for arg in value.split(",")]


# noinspection PyUnusedLocal
def arg_split_int(ctx, param, value):
    """Split a comma-separated string into a list of ints (or None)."""
    if value is None:
        return None
    return [int(arg.strip()) for arg in value.split(",")]


# noinspection PyUnusedLocal
def arg_parse_env(ctx, param, value) -> list[list[str]] | tuple[None, None]:
    """Split argument into environment variables."""
    if value is None:
        return None, None
    return [v.split("=", maxsplit=1) for v in value]


def parse_int_with_range(int_range: str) -> list[int]:
    """Parse a compact integer-range string into a flat list of integers.

    Supports comma-separated values and ranges expressed with ``":"`` or
    ``"-"`` as the separator.  An optional third component sets the step.

    Parameters
    ----------
    int_range : str
        Range specification, e.g. ``"1,3,5:10,20-25:2"``.

    Returns
    -------
    list of int
        Expanded list of integer values.

    Examples
    --------
    >>> parse_int_with_range("1,3,5:7")
    [1, 3, 5, 6, 7]
    >>> parse_int_with_range("0:10:2")
    [0, 2, 4, 6, 8, 10]
    """
    if int_range is None:
        return []
    int_range = int_range.replace(" ", "")
    int_range_separated = int_range.split(",")

    res = []
    for range_separated in int_range_separated:
        splitter = ":" if ":" in range_separated else "-"
        range_split = range_separated.split(splitter)
        if len(range_split) == 1:
            res.append(int(range_split[0]))
        elif len(range_split) in [2, 3]:
            start, end, step = int(range_split[0]), int(range_split[1]) + 1, 1
            if len(range_split) == 3:
                step = int(range_split[2])
            res.extend(list(range(start, end, step)))
        else:
            print(f"Skipped {range_separated} - could not parse it")
    return res


# noinspection PyUnusedLocal
def arg_parse_int_with_range(ctx, param, value: str):
    """Click callback that parses an integer range string (see `parse_int_with_range`) into a list of ints."""
    if value is None:
        return None
    return parse_int_with_range(value)


def arg_parse_int_with_range_multi(ctx, param, value: tuple[str]):
    """Click callback that parses several integer range strings, returning one list of ints per entry."""
    if value is None:
        return None
    return [parse_int_with_range(v) for v in value]


def arg_parse_int_with_range_multi_merge(ctx, param, value: tuple[str]):
    """Click callback that parses several integer range strings and merges them into one flat list of ints."""
    if value is None:
        return None

    res = []
    for v in arg_parse_int_with_range_multi(ctx, param, value):
        res.extend(v)
    return res


# noinspection PyUnusedLocal
def parse_values(ctx, param, value: str):
    """Parse values and return them as list of potential options."""
    if isinstance(value, str):
        return [literal_eval(val) for val in value.split(",")]
    return [literal_eval(val) for val in value]


def timed_iterator(
    iterable: ty.Iterable,
    text: str = "Task executed in",
    func: ty.Callable = info_msg,
    silent: bool = False,
    is_filename: bool = False,
):
    """Yield items from *iterable* while logging per-item timing statistics.

    Parameters
    ----------
    iterable : iterable
        Items to iterate over.  Materialized to a list internally to count
        total items.
    text : str, optional
        Prefix shown in each log message.
    func : callable, optional
        Logging function used to emit messages (default: ``info_msg``).
    silent : bool, optional
        If ``True``, suppress all timing output.
    is_filename : bool, optional
        If ``True``, appends the basename of each item to *text*.

    Yields
    ------
    item
        Each element of *iterable* in order.
    """
    from koyo.timer import format_human_time_s, measure_time

    total = 0
    iterable = list(iterable)
    n_tasks = len(iterable)
    for i, item in enumerate(iterable, start=1):
        with measure_time() as timer:
            yield item
        if not silent:
            # update timing
            execution_time = timer()
            total += execution_time
            avg = total / i
            remaining = avg * (n_tasks - i)
            _text = text if not is_filename else text + f" ({os.path.basename(item)})"
            avg = f"avg={format_human_time_s(avg)}; "
            rem = f"rem={format_human_time_s(remaining)}; " if remaining > 0 else ""
            tot = f"tot={format_human_time_s(total)}"
            func(f"[{i}/{n_tasks}] {_text} {format_human_time_s(execution_time)} [{avg}{rem}{tot}]")


def parse_arg(arg: str, key: str) -> tuple[str, ty.Any]:
    """Parse argument."""
    try:
        if key:
            arg = arg.split(key)[1]
        name, value = arg.split("=", maxsplit=1)
        # try parsing value - it will fail if string value was provided
        try:
            value = literal_eval(value)
        # try wrapping value, so it can be evaluated as string literal
        except ValueError:
            value = f'"{value}"'
            value = literal_eval(value)
        except SyntaxError:
            pass
        return name, value  # noqa: TRY300
    except ValueError:
        raise ValueError(f"Could not parse argument {arg}")  # noqa: B904,TRY003


def parse_extra_args(extra_args: tuple[str, ...] | None) -> dict[str, ty.Any]:
    """Parse ``key=value`` strings into a dictionary.

    Parameters
    ----------
    extra_args : tuple of str or None
        Sequence of ``"key=value"`` tokens.  Arguments without ``"="`` are
        skipped with an informational log message.  When the same key appears
        more than once, values are collected into a list.

    Returns
    -------
    dict
        Parsed keyword arguments.
    """
    kwargs: dict[str, ty.Any] = {}
    if extra_args is None:
        return kwargs
    for arg in extra_args:
        if "=" not in arg:
            info_msg(f"Skipping argument {arg} as it does not contain '='")
            continue
        name, value = parse_arg(arg, "")
        if name in kwargs:
            if not isinstance(kwargs[name], list):
                kwargs[name] = [kwargs[name]]
            kwargs[name].append(value)
        else:
            kwargs[name] = value
    return kwargs


def parse_args_with_keys(
    extra_args: tuple[str] | None,
    fields: tuple[str, ...],
    clean: bool = False,
) -> dict[str, ty.Any] | tuple[dict[str, ty.Any], list[str] | tuple[str, ...] | None]:
    """Parse extra parameters."""
    extra_kwargs = {}
    if extra_args is None:
        if clean:
            return extra_kwargs, extra_args
        return extra_kwargs
    extra_args_ = []
    for arg in extra_args:
        if any(arg.startswith(k) for k in fields):
            for k in fields:
                if arg.startswith(k):
                    name, value = parse_arg(arg, k)
                    extra_kwargs[name] = value
                    break
        else:
            extra_args_.append(arg)
    if clean:
        return extra_kwargs, extra_args_
    return extra_kwargs


def parse_fig_args(
    extra_args: tuple[str] | None,
    clean: bool = False,
) -> dict[str, ty.Any] | tuple[dict[str, ty.Any], list[str] | tuple[str, ...] | None]:
    """Parse extra parameters."""
    return parse_args_with_keys(extra_args, ("--fig:", "--f:"), clean)


@ty.overload
def parse_env_args(extra_args: tuple[str, ...] | None, clean: ty.Literal[False] = False) -> dict[str, ty.Any]: ...


@ty.overload
def parse_env_args(
    extra_args: tuple[str, ...] | None, clean: ty.Literal[True]
) -> tuple[dict[str, ty.Any], list[str] | tuple[str, ...] | None]: ...


def parse_env_args(
    extra_args: tuple[str, ...] | None,
    clean: bool = False,
) -> dict[str, ty.Any] | tuple[dict[str, ty.Any], list[str] | tuple[str, ...] | None]:
    """Parse extra environment variables."""
    env_kwargs = {}
    if extra_args is None:
        if clean:
            return env_kwargs, extra_args
        return env_kwargs

    parsed_extra_args = []
    for arg in extra_args:
        if arg.startswith("--env:"):
            name, value = parse_arg(arg, "--env:")
            env_kwargs[name] = value
        else:
            parsed_extra_args.append(arg)
    if clean:
        return env_kwargs, parsed_extra_args
    return env_kwargs


def set_env_args(**kwargs: ty.Any) -> None:
    """Set environment variables."""
    for name, value in kwargs.items():
        os.environ[name] = str(value)
        logger.info(f"Set environment variable: {name}={value}")


def set_env_args_from_tuples(env_vars: tuple[str | None, str | None]) -> None:
    """Set environment variables."""
    for name, value in env_vars:
        if name is None or value is None:
            continue
        os.environ[name] = str(value)
        logger.info(f"Set environment variable: {name}={value}")


def filter_kwargs(*allowed: str, **kwargs: ty.Any) -> dict[str, ty.Any]:
    """Return only the kwargs whose keys appear in *allowed*.

    Parameters
    ----------
    *allowed : str
        Whitelisted keyword argument names.
    **kwargs : Any
        Keyword arguments to filter.

    Returns
    -------
    dict
        Subset of *kwargs* restricted to keys in *allowed*.
    """
    return {key: value for key, value in kwargs.items() if key in allowed}


def exit_with_error(skip_error: bool = False) -> int | None:
    """Exit the process via `sys.exit`, with code 0 if `skip_error` is True, otherwise 1. Never returns."""
    import sys

    if skip_error:
        return sys.exit()
    return sys.exit(1)


def select_from_list(
    item_list: list[ty.Any],
    text: str = "Please select one of the options from the list",
    auto_select: str = "off",
    default: int = -1,
) -> int:
    """Select an index from the list.

    The list is assumed to be sorted in ascending order of creation time, so the oldest item is first and the
    newest is last. A single-item list always returns index 0. With ``auto_select="off"`` the user is prompted,
    ``"newest"`` returns the last index and ``"oldest"`` returns the first index. Otherwise ``default`` is returned.
    """
    if item_list:
        if len(item_list) == 1:
            return 0
        if auto_select.lower() == "off":
            return click.prompt(text, type=click.INT, default=default)
        if auto_select.lower() == "newest":
            return len(item_list) - 1
        if auto_select.lower() == "oldest":
            return 0
    return default


# Commonly used click options
extra_args_ = click.argument("extra_args", nargs=-1, type=click.UNPROCESSED)
env_var_ = click.option(
    "-e",
    "--env",
    type=str,
    multiple=True,
    help="Environment variables to set. Values should be set as KEY=VALUE (e.g. --env KEY=VALUE).",
    callback=arg_parse_env,
)

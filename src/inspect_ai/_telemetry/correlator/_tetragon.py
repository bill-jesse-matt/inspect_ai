"""Tetragon process events, parsed from its JSON export."""

import json
import re
from collections import Counter
from datetime import datetime
from typing import Any, Iterable, Literal, NamedTuple, cast

from .._ids import EXEC_MARKER_ENV

EventKind = Literal["process_exec", "process_exit", "process_kprobe"]
EVENT_KINDS: tuple[EventKind, ...] = ("process_exec", "process_exit", "process_kprobe")

CLONE_PARENT = 0x8000
"""`CLONE_PARENT` in the `flags` argument of `kernel_clone`."""


class Process(NamedTuple):
    """A process as Tetragon describes it in an event's `process`, `parent` or `ancestors`."""

    exec_id: str
    """Unique per host and boot; a new `execve` in the same PID gets a new one."""
    parent_exec_id: str | None
    pid: int | None
    """Host PID."""
    binary: str | None
    container: str | None
    """`docker`: the container ID truncated by Tetragon, or `None` outside a container."""
    start_time: int | None
    """Nanoseconds since the epoch, by the Tetragon host's clock."""
    marker: str | None
    """`INSPECT_EXEC_ID` from the recorded environment. Set only when Tetragon records it."""


class Event(NamedTuple):
    """A process exec, exit or kprobe event."""

    kind: EventKind
    time: int | None
    """Nanoseconds since the epoch. Exit times can precede their process's `start_time`."""
    process: Process
    parent: Process | None
    """`None` when Tetragon couldn't look up the parent."""
    ancestors: tuple[Process, ...]
    clone_flags: int | None
    """For a kprobe on `kernel_clone`, its `flags` argument."""
    raw: dict[str, Any]
    """The event as exported."""

    @property
    def clone_parent(self) -> bool:
        """Whether this is a `kernel_clone` call with `CLONE_PARENT`."""
        return self.clone_flags is not None and bool(self.clone_flags & CLONE_PARENT)


class Throttle(NamedTuple):
    """A `process_throttle` event.

    Tetragon sends one when its `--cgroup-rate` limit starts or stops dropping
    a cgroup's process events.
    """

    started: bool
    cgroup: str
    time: int | None

    @property
    def container_id(self) -> str | None:
        """The Docker container ID in the cgroup's name, if there is one."""
        match = _CONTAINER_ID.search(self.cgroup)
        return match.group(0) if match is not None else None


_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")


class ParsedEvents(NamedTuple):
    events: list[Event]
    skipped: Counter[str]
    """Lines that weren't parsed: unknown event types by type, `invalid JSON`, and
    `malformed <kind>` for known types with no process or a field of the wrong type."""
    throttles: list[Throttle]


def parse_events(lines: Iterable[str]) -> ParsedEvents:
    """Parse Tetragon's JSON export, one event per line.

    Args:
        lines: Lines of the export. Blank lines are ignored.
    """
    events: list[Event] = []
    skipped: Counter[str] = Counter()
    throttles: list[Throttle] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            skipped["invalid JSON"] += 1
            continue
        if not isinstance(obj, dict):
            skipped["invalid JSON"] += 1
            continue
        kind = next((k for k in EVENT_KINDS if k in obj), None)
        if kind is None and "process_throttle" in obj:
            throttle = _parse_throttle(obj)
            if throttle is None:
                skipped["malformed process_throttle"] += 1
            else:
                throttles.append(throttle)
            continue
        if kind is None:
            skipped[_unknown_type(obj)] += 1
            continue
        event = _parse_event(kind, obj)
        if event is None:
            skipped[f"malformed {kind}"] += 1
        else:
            events.append(event)
    return ParsedEvents(events, skipped, throttles)


def _parse_throttle(obj: dict[str, Any]) -> Throttle | None:
    body = obj["process_throttle"]
    if not isinstance(body, dict) or not isinstance(body.get("cgroup"), str):
        return None
    kind = body.get("type")
    if kind not in ("THROTTLE_START", "THROTTLE_STOP"):
        return None
    try:
        time = _optional_time(obj.get("time"))
    except _Malformed:
        return None
    return Throttle(kind == "THROTTLE_START", body["cgroup"], time)


class PeekedEvent(NamedTuple):
    time: int | None
    """Nanoseconds since the epoch, or `None` if the line has no valid time."""
    container: str | None
    """The process's `docker` field, or `None` for a process outside a container."""


# `tetra getevents` puts a space after some separators; the export file doesn't.
_PEEK_TIME = re.compile(r'"time":\s*"([^"]+)"')
_PEEK_DOCKER = re.compile(r'"docker":\s*"([^"]*)"')
_PEEK_PARENT = re.compile(r'"parent":\s*\{')


def peek_event(line: str) -> PeekedEvent:
    """Read an event's time and container without parsing its JSON.

    For events that are discarded unparsed, so the cost is a few searches. In
    Tetragon's protojson the process comes before its parent, and the event's
    own `time` is the last string-valued `time` (namespaces have `"time":{`).
    """
    times = _PEEK_TIME.findall(line)
    try:
        time = parse_time(times[-1]) if times else None
    except ValueError:
        time = None
    docker = _PEEK_DOCKER.search(line)
    parent = _PEEK_PARENT.search(line)
    container = (
        docker.group(1)
        if docker is not None and (parent is None or docker.start() < parent.start())
        else None
    )
    return PeekedEvent(time, container or None)


def parse_time(value: str) -> int:
    """Return an RFC 3339 time with up to nanosecond precision as nanoseconds since the epoch.

    Args:
        value: The time, e.g. `2026-12-08T21:54:49.493734188Z`.
    """
    match = _TIME.fullmatch(value)
    if match is None:
        raise ValueError(f"Invalid time: {value!r}")
    seconds, fraction, zone = match.groups()
    zone = "+00:00" if zone == "Z" else zone
    whole = datetime.fromisoformat(seconds + zone)
    return int(whole.timestamp()) * 1_000_000_000 + int((fraction or "").ljust(9, "0"))


_TIME = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)")


def _unknown_type(obj: dict[str, Any]) -> str:
    keys = [
        k for k in obj if k not in ("node_name", "time", "cluster_name", "node_labels")
    ]
    return keys[0] if keys else "event without a type"


class _Malformed(ValueError):
    pass


def _parse_event(kind: EventKind, obj: dict[str, Any]) -> Event | None:
    body = obj[kind]
    try:
        if not isinstance(body, dict):
            raise _Malformed(kind)
        process = _parse_process(body.get("process"))
        if process is None:
            raise _Malformed("process")
        ancestors = body.get("ancestors") or []
        if not isinstance(ancestors, list):
            raise _Malformed("ancestors")
        return Event(
            kind=kind,
            time=_optional_time(obj.get("time")),
            process=process,
            # Missing when Tetragon couldn't look up the parent.
            parent=_parse_process(body.get("parent")),
            ancestors=tuple(p for p in map(_parse_process, ancestors) if p is not None),
            clone_flags=_clone_flags(body) if kind == "process_kprobe" else None,
            raw=obj,
        )
    except _Malformed:
        return None


def _parse_process(value: object) -> Process | None:
    if value is None or value == {}:
        return None
    if not isinstance(value, dict):
        raise _Malformed("process")
    p = cast(dict[str, Any], value)
    exec_id = _optional_str(p.get("exec_id"))
    if exec_id is None:
        raise _Malformed("exec_id")
    pid = p.get("pid")
    if pid is not None and (not isinstance(pid, int) or isinstance(pid, bool)):
        raise _Malformed("pid")
    return Process(
        exec_id=exec_id,
        parent_exec_id=_optional_str(p.get("parent_exec_id")),
        pid=pid,
        binary=_optional_str(p.get("binary")),
        container=_optional_str(p.get("docker")),
        start_time=_optional_time(p.get("start_time")),
        marker=_marker(p.get("environment_variables")),
    )


def _marker(variables: object) -> str | None:
    if variables is None:
        return None
    if not isinstance(variables, list):
        raise _Malformed("environment_variables")
    for variable in variables:
        if isinstance(variable, dict) and variable.get("Key") == EXEC_MARKER_ENV:
            return _optional_str(variable.get("Value"))
    return None


def _clone_flags(body: dict[str, Any]) -> int | None:
    if body.get("function_name") != "kernel_clone":
        return None
    args = body.get("args") or []
    if not isinstance(args, list):
        raise _Malformed("args")
    for arg in args:
        if isinstance(arg, dict) and arg.get("label") == "flags":
            # With `resolve: "flags"`, Tetragon exports the value as a decimal string.
            value = arg.get("size_arg", arg.get("int_arg"))
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            if isinstance(value, str) and value.isdecimal():
                return int(value)
            raise _Malformed("flags")
    return None


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _Malformed(repr(value))
    return value or None


def _optional_time(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _Malformed("time")
    try:
        return parse_time(value)
    except ValueError as ex:
        raise _Malformed("time") from ex

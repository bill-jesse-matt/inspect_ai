"""Events dropped before attribution: by the child's bounded queue, and by Tetragon.

The child discards Tetragon events when its queue is full, and Tetragon drops
events when its export queue or the kernel ring buffer is full, which it
reports only through Prometheus counters. `DropWindows` collects both as time
windows, merged per source and container, and the child reports them to
Inspect as `EventsDropped` messages, which become `telemetry_gap` records.
"""

import threading
import time
import urllib.request
from dataclasses import dataclass
from logging import getLogger
from typing import Callable, Protocol

from ._protocol import DropSource, EventsDropped
from ._tetragon import peek_event

logger = getLogger(__name__)

DEFAULT_QUIET = 1.0
"""Seconds without a drop before a window is reported."""
DEFAULT_MAX_OPEN = 5.0
"""Seconds after which a window is reported even while drops continue."""

TETRAGON_DROP_COUNTERS: dict[str, DropSource] = {
    "tetragon_notify_overflowed_events_total": "tetragon_export",
    "tetragon_observer_ringbuf_events_lost_total": "tetragon_ringbuf",
}
METRICS_TIMEOUT = 2.0


@dataclass
class _Window:
    start_ns: int
    end_ns: int
    count: int | None
    opened_at: float
    last_at: float


class DropCounter(Protocol):
    """Reads a count of dropped events; polled from the child's drop reporter."""

    def poll(self, drops: "DropWindows") -> None:
        """Add the drops since the previous poll to `drops`."""
        ...

    def stats(self) -> dict[str, int]:
        """Totals for the child's `stats` messages."""
        ...


class DropWindows:
    """Dropped events not yet reported, as windows per source and container.

    The child's event reader adds the events it discards, and its drop
    reporter adds Tetragon's drops and takes the windows that are due. Those
    are different threads, so a lock protects the windows.
    """

    def __init__(
        self,
        *,
        quiet: float = DEFAULT_QUIET,
        max_open: float = DEFAULT_MAX_OPEN,
        clock: Callable[[], float] = time.monotonic,
        wall_clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        self._quiet = quiet
        self._max_open = max_open
        self._clock = clock
        self._wall_clock_ns = wall_clock_ns
        self._lock = threading.Lock()
        self._windows: dict[tuple[DropSource, str | None], _Window] = {}
        self._throttled: dict[str, int] = {}
        """Start of the unreported part of each ongoing throttle, by container."""
        # Written only by the event reader.
        self.discarded = 0
        self.discarded_host = 0
        """Discarded events from processes outside containers, which the
        correlator ignores, so they aren't reported."""

    def discard(self, line: str) -> None:
        """Count an event line the child's queue had no room for."""
        self.discarded += 1
        peeked = peek_event(line)
        if peeked.container is None:
            self.discarded_host += 1
            return
        at = peeked.time if peeked.time is not None else self._wall_clock_ns()
        self.add("correlator_queue", peeked.container, at, at, 1)

    def add(
        self,
        source: DropSource,
        container: str | None,
        start_ns: int,
        end_ns: int,
        count: int | None,
    ) -> None:
        """Add dropped events to the window for their source and container."""
        with self._lock:
            self._add(source, container, start_ns, end_ns, count)

    def throttle(self, container: str, started: bool, at: int) -> None:
        """Start or stop a throttle of a container's events.

        An ongoing throttle is reported as it continues, like other drops. A
        stop without a start, as when the child started during a throttle,
        adds nothing, since the time before the child started is a gap of its
        own.
        """
        with self._lock:
            if started:
                self._throttled.setdefault(container, at)
                return
            start = self._throttled.pop(container, None)
            if start is not None:
                self._add("tetragon_throttle", container, start, max(start, at), None)

    def _add(
        self,
        source: DropSource,
        container: str | None,
        start_ns: int,
        end_ns: int,
        count: int | None,
    ) -> None:
        now = self._clock()
        window = self._windows.get((source, container))
        if window is None:
            self._windows[(source, container)] = _Window(
                start_ns, end_ns, count, now, now
            )
        else:
            window.start_ns = min(window.start_ns, start_ns)
            window.end_ns = max(window.end_ns, end_ns)
            if window.count is not None and count is not None:
                window.count += count
            window.last_at = now

    def take_due(self, everything: bool = False) -> list[EventsDropped]:
        """Remove and return the windows to report now.

        A window is due once no drop has been added to it for `quiet` seconds,
        or it has been open for `max_open` seconds.

        Args:
            everything: Return all windows, as at shutdown.
        """
        now = self._clock()
        now_ns = self._wall_clock_ns()
        with self._lock:
            for container, start in self._throttled.items():
                self._add(
                    "tetragon_throttle", container, start, max(start, now_ns), None
                )
                self._throttled[container] = max(start, now_ns)
            due = [
                key
                for key, window in self._windows.items()
                if everything
                or now - window.last_at >= self._quiet
                or now - window.opened_at >= self._max_open
            ]
            windows = [(key, self._windows.pop(key)) for key in due]
        return [
            EventsDropped(
                source=source,
                container=container,
                start_ns=window.start_ns,
                end_ns=window.end_ns,
                count=window.count,
            )
            for (source, container), window in windows
        ]


def parse_drop_counters(text: str) -> dict[str, float]:
    """Read Tetragon's drop counters from its Prometheus metrics, summed over labels.

    Raises:
        ValueError: A counter is missing, or a value isn't a number.
    """
    values: dict[str, float] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(" ")
        name = name.split("{", 1)[0]
        if name in TETRAGON_DROP_COUNTERS:
            values[name] = values.get(name, 0.0) + float(rest.rsplit(" ", 1)[-1])
    missing = TETRAGON_DROP_COUNTERS.keys() - values.keys()
    if missing:
        raise ValueError(f"Tetragon's metrics have no {', '.join(sorted(missing))}.")
    return values


def fetch_metrics(url: str) -> str:
    with urllib.request.urlopen(url, timeout=METRICS_TIMEOUT) as response:
        text: str = response.read().decode()
        return text


class TetragonDrops:
    """Turns increases in Tetragon's drop counters into drop windows.

    Each increase is a window from the previous successful read to this one,
    by this process's clock. A failed read is retried at the next poll, whose
    window then covers both intervals.
    """

    def __init__(
        self,
        url: str,
        *,
        fetch: Callable[[str], str] = fetch_metrics,
        wall_clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        self._url = url
        self._fetch = fetch
        self._wall_clock_ns = wall_clock_ns
        self._previous: dict[str, float] | None = None
        self._previous_ns = 0
        self.errors = 0
        # Every key is present from the start, so the worker can read the
        # dict while this is updated from the drop reporter's thread.
        self.totals: dict[DropSource, int] = dict.fromkeys(
            TETRAGON_DROP_COUNTERS.values(), 0
        )
        """Events dropped by Tetragon since the first read, by source."""

    def stats(self) -> dict[str, int]:
        return {
            **{f"{source}_dropped": n for source, n in self.totals.items()},
            "metrics_errors": self.errors,
        }

    def poll(self, drops: DropWindows) -> None:
        now = self._wall_clock_ns()
        try:
            values = parse_drop_counters(self._fetch(self._url))
        except (OSError, ValueError) as ex:
            self.errors += 1
            if self.errors == 1:
                logger.warning(
                    f"Reading Tetragon's metrics from {self._url} failed: {ex}"
                )
            return
        if self._previous is not None:
            for name, source in TETRAGON_DROP_COUNTERS.items():
                delta = values[name] - self._previous[name]
                # A lower value means Tetragon restarted and its counters reset.
                count = int(values[name] if delta < 0 else delta)
                if count > 0:
                    self.totals[source] += count
                    drops.add(source, None, self._previous_ns, now, count)
        self._previous, self._previous_ns = values, now

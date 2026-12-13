r"""Measures the telemetry pipeline while a workload or flood task from `tasks/workloads.py` runs.

Run from the repository root on macOS, with the VM's Docker context and the
stack running:

    export DOCKER_CONTEXT=lima-telemetry
    uv run python prototypes/agent_telemetry/bench/load.py run cpython
    uv run python prototypes/agent_telemetry/bench/load.py run cpython --config off
    uv run python prototypes/agent_telemetry/bench/load.py run exec_flood -T seconds=30 \
        --tetragon-flag=--cgroup-rate=1000,1s
    uv run python prototypes/agent_telemetry/bench/load.py run cpython \
        --policy prototypes/agent_telemetry/stack/tetragon/policies/extra.yaml
    uv run python prototypes/agent_telemetry/bench/load.py summarize /tmp/agent-telemetry/load/*

Configurations:

- `full`: all telemetry switches on (`INSPECT_AGENT_TELEMETRY`, the API exec
  path, the OTel exporter, the correlator, registrations, Tetragon's metrics).
- `tetragon`: all switches unset, Tetragon running.
- `off`: all switches unset, and Tetragon stopped for the run.

`--tetragon-flag` recreates Tetragon with extra flags for the run, and
`--policy` loads extra TracingPolicy files for it; both are undone afterwards.
Each run writes `result.json`, the eval log and the registrations to its own
directory under `--out`.
"""

import argparse
import json
import os
import re
import subprocess as sp
import sys
import tempfile
import threading
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import httpx
import psutil
import yaml

PROTOTYPE = Path(__file__).resolve().parents[1]
TASKS = PROTOTYPE / "tasks" / "workloads.py"
STACK = PROTOTYPE / "stack" / "compose.yaml"
FOLLOWER = PROTOTYPE / "vm" / "follow_export.py"
METRICS = "http://localhost:2112/metrics"
JAEGER = "http://localhost:16686"
OTLP = "http://localhost:4318"
STACK_CONTAINERS = (
    "tetragon",
    "agent-telemetry-collector-1",
    "agent-telemetry-jaeger-1",
)
SWITCHES = (
    "INSPECT_AGENT_TELEMETRY",
    "INSPECT_DOCKER_EXEC",
    "INSPECT_OTEL_ENABLED",
    "INSPECT_CORRELATOR",
    "INSPECT_EXEC_REGISTRATIONS",
    "INSPECT_TETRAGON_METRICS",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
)
# Counters kept from each scrape, summed over their labels except `event_type`.
METRIC_PATTERN = re.compile(
    r"^tetragon_(notify_overflowed_events_total|observer_ringbuf_\w+|events_total"
    r"|missed_\w+|ratelimit_dropped_total|export_ratelimit_events_dropped_total"
    r"|event_cache_fetch_failures_total|errors_total|process_cache_size"
    r"|msg_op_total|events_exported_total|events_exported_bytes_total)\b"
)
DROP_COUNTERS = (
    "tetragon_notify_overflowed_events_total",
    "tetragon_observer_ringbuf_events_lost_total",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run and measure one task.")
    run.add_argument("task", help="A task in tasks/workloads.py, e.g. cpython")
    run.add_argument("--config", choices=("full", "tetragon", "off"), default="full")
    run.add_argument("-T", dest="task_args", action="append", default=[])
    run.add_argument("--tetragon-flag", action="append", default=[])
    run.add_argument("--policy", action="append", default=[], type=Path)
    run.add_argument("--out", type=Path, default=Path("/tmp/agent-telemetry/load"))
    run.add_argument("--label", default="", help="Added to the run's directory name")
    run.add_argument(
        "--no-jaeger", action="store_true", help="Don't read the trace back"
    )
    summarize = commands.add_parser("summarize", help="Print tables of results.")
    summarize.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "summarize":
        print_summary([load_result(p) for p in args.runs])
        return
    if os.environ.get("DOCKER_CONTEXT") != "lima-telemetry":
        sys.exit("Set DOCKER_CONTEXT=lima-telemetry.")
    task_args = {
        key: yaml.safe_load(value)
        for key, value in (arg.split("=", 1) for arg in args.task_args)
    }
    name = "-".join(
        part
        for part in (
            datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
            args.task,
            args.config,
            args.label,
        )
        if part
    )
    out = args.out / name
    out.mkdir(parents=True)
    result = measure(
        args.task,
        task_args,
        args.config,
        args.tetragon_flag,
        args.policy,
        out,
        read_trace=not args.no_jaeger,
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print_summary([result])
    print(f"\nWrote {out / 'result.json'}")


def measure(
    task: str,
    task_args: dict[str, Any],
    config: str,
    tetragon_flags: list[str],
    policies: list[Path],
    out: Path,
    read_trace: bool,
) -> dict[str, Any]:
    from inspect_ai import eval

    registrations = out / "registrations.jsonl"
    result: dict[str, Any] = {
        "task": task,
        "task_args": task_args,
        "config": config,
        "tetragon_flags": tetragon_flags,
        "policies": [p.name for p in policies],
        "out": str(out),
    }
    with ExitStack() as stack:
        stack.enter_context(switches(config, registrations))
        if config == "off":
            stack.enter_context(tetragon_stopped())
        else:
            stack.enter_context(tetragon_with_flags(tetragon_flags))
            for policy in policies:
                stack.enter_context(extra_policy(policy))
            result["loaded_policies"] = loaded_policies()
        containers_before = stack_state()
        samplers = Samplers(tetragon=config != "off")
        follower = stack.enter_context(export_follower()) if config != "off" else None
        samplers.start()
        started = time.time()
        try:
            (log,) = eval(
                f"{TASKS}@{task}",
                task_args=task_args,
                log_dir=str(out / "logs"),
                display="plain",
            )
        finally:
            ended = time.time()
            # Let Tetragon's export and the scrapes catch up with the last events.
            time.sleep(3)
            samplers.stop()
        exported = follower.finish() if follower is not None else None
        result["containers_before"] = containers_before
        result["containers_after"] = stack_state()

    assert log.samples is not None
    (sample,) = log.samples
    result["status"] = log.status
    result["error"] = log.error.message if log.error else None
    result["eval_seconds"] = ended - started
    result["sample"] = sample_summary(sample)
    result["samplers"] = samplers.summary()
    if exported is not None:
        containers = sample_containers(registrations) if registrations.exists() else []
        result["sample_containers"] = containers
        result["export"] = export_summary(exported, containers, result["sample"])
    if config == "full" and read_trace and sample.uuid is not None:
        result["trace"] = trace_summary(sample.uuid)
    return result


# Environment and stack.


@contextmanager
def switches(config: str, registrations: Path) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in SWITCHES}
    for name in SWITCHES:
        os.environ.pop(name, None)
    if config == "full":
        os.environ.update(
            INSPECT_AGENT_TELEMETRY="1",
            INSPECT_DOCKER_EXEC="api",
            INSPECT_OTEL_ENABLED="1",
            INSPECT_CORRELATOR="1",
            INSPECT_EXEC_REGISTRATIONS=str(registrations),
            INSPECT_TETRAGON_METRICS=METRICS,
            OTEL_EXPORTER_OTLP_ENDPOINT=OTLP,
        )
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def compose(*args: str, override: Path | None = None) -> None:
    files = ["-f", str(STACK)] + (["-f", str(override)] if override else [])
    sp.run(["docker", "compose", *files, *args], check=True, capture_output=True)


@contextmanager
def tetragon_with_flags(flags: list[str]) -> Iterator[None]:
    """Recreate Tetragon with extra flags for the run, and with the stack's afterwards."""
    if not flags:
        yield
        return
    command = yaml.safe_load(STACK.read_text())["services"]["tetragon"]["command"]
    with tempfile.TemporaryDirectory() as tmp:
        override = Path(tmp) / "override.yaml"
        override.write_text(
            yaml.safe_dump({"services": {"tetragon": {"command": command + flags}}})
        )
        compose("up", "-d", "--wait", "tetragon", override=override)
    try:
        yield
    finally:
        compose("up", "-d", "--wait", "--force-recreate", "tetragon")


@contextmanager
def tetragon_stopped() -> Iterator[None]:
    sp.run(["docker", "stop", "tetragon"], check=True, capture_output=True)
    try:
        yield
    finally:
        compose("up", "-d", "--wait", "tetragon")


@contextmanager
def extra_policy(path: Path) -> Iterator[None]:
    """Load a TracingPolicy into the running Tetragon for the run."""
    name = yaml.safe_load(path.read_text())["metadata"]["name"]
    target = f"/tmp/{path.name}"
    sp.run(["docker", "cp", str(path), f"tetragon:{target}"], check=True)
    sp.run(
        ["docker", "exec", "tetragon", "tetra", "tracingpolicy", "add", target],
        check=True,
    )
    try:
        yield
    finally:
        sp.run(
            ["docker", "exec", "tetragon", "tetra", "tracingpolicy", "delete", name],
            check=False,
        )


def loaded_policies() -> str:
    return sp.run(
        ["docker", "exec", "tetragon", "tetra", "tracingpolicy", "list"],
        capture_output=True,
        text=True,
    ).stdout


def stack_state() -> dict[str, dict[str, Any]]:
    """Restart counts and start times, to tell whether a component crashed."""
    result = sp.run(
        ["docker", "inspect", *STACK_CONTAINERS],
        capture_output=True,
        text=True,
    )
    state: dict[str, dict[str, Any]] = {}
    for container in json.loads(result.stdout or "[]"):
        state[container["Name"].lstrip("/")] = {
            "restarts": container["RestartCount"],
            "started_at": container["State"]["StartedAt"],
            "running": container["State"]["Running"],
            "oom_killed": container["State"]["OOMKilled"],
        }
    return state


# Samplers.


def scrape() -> dict[str, float]:
    response = httpx.get(METRICS, timeout=2)
    response.raise_for_status()
    totals: dict[str, float] = defaultdict(float)
    for line in response.text.splitlines():
        if line.startswith("#") or not METRIC_PATTERN.match(line):
            continue
        series, _, value = line.rpartition(" ")
        name = series.split("{", 1)[0]
        if name == "tetragon_events_total":
            event_type = re.search(r'event_type="([^"]+)"', series)
            name += f":{event_type.group(1) if event_type else '?'}"
        totals[name] += float(value)
    return dict(totals)


class Samplers:
    """Samples Tetragon's counters, the correlator and the stack's memory in threads."""

    def __init__(self, tetragon: bool) -> None:
        self._tetragon = tetragon
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.metrics: list[tuple[float, dict[str, float]]] = []
        self.metric_errors = 0
        self.correlator: list[dict[str, Any]] = []
        self.memory: list[tuple[float, dict[str, int]]] = []
        self.supervisor: Any = None
        self._cpu: dict[int, float] = {}
        self._inspect = psutil.Process()
        self._inspect_cpu_start = _cpu_seconds(self._inspect)

    def start(self) -> None:
        targets = [self._sample_correlator, self._sample_memory]
        if self._tetragon:
            targets.append(self._sample_metrics)
        for target in targets:
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join()
        self.inspect_cpu = _cpu_seconds(self._inspect) - self._inspect_cpu_start

    def _every(self, interval: float) -> Iterator[None]:
        while True:
            yield
            if self._stop.wait(interval):
                yield
                return

    def _sample_metrics(self) -> None:
        for _ in self._every(1.0):
            try:
                self.metrics.append((time.time(), scrape()))
            except httpx.HTTPError:
                self.metric_errors += 1

    def _sample_correlator(self) -> None:
        from inspect_ai._telemetry.correlator._hooks import current_supervisor

        for _ in self._every(1.0):
            supervisor = current_supervisor()
            if supervisor is None:
                continue
            self.supervisor = supervisor
            pid = supervisor.child_pid
            if pid is not None:
                try:
                    process = psutil.Process(pid)
                    for p in [process, *process.children(recursive=True)]:
                        self._cpu[p.pid] = _cpu_seconds(p)
                except psutil.Error:
                    pass
            self.correlator.append(
                {
                    "time": time.time(),
                    "queue_depth": supervisor.queue_depth,
                    "stats": dict(supervisor.last_stats),
                    "cpu_seconds": sum(self._cpu.values()),
                }
            )

    def _sample_memory(self) -> None:
        for _ in self._every(2.0):
            result = sp.run(
                ["docker", "stats", "--no-stream", "--format", "{{json .}}"]
                + list(STACK_CONTAINERS),
                capture_output=True,
                text=True,
            )
            usage: dict[str, int] = {}
            for line in result.stdout.splitlines():
                stats = json.loads(line)
                usage[stats["Name"]] = _bytes(stats["MemUsage"].split("/")[0])
            self.memory.append((time.time(), usage))

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {"inspect_cpu_seconds": self.inspect_cpu}
        if self.metrics:
            first, last = self.metrics[0][1], self.metrics[-1][1]
            result["tetragon_before"] = {k: first.get(k, 0) for k in DROP_COUNTERS}
            result["tetragon_after"] = {k: last.get(k, 0) for k in DROP_COUNTERS}
            result["tetragon_deltas"] = {
                k: last[k] - first.get(k, 0)
                for k in sorted(last)
                if last[k] != first.get(k, 0)
            }
            result["drops_over_time"] = [
                [round(t, 1), *(m.get(k, 0) - first.get(k, 0) for k in DROP_COUNTERS)]
                for t, m in self.metrics
                if any(m.get(k, 0) != first.get(k, 0) for k in DROP_COUNTERS)
            ][:600]
            result["metric_errors"] = self.metric_errors
        if self.correlator:
            stats = [s["stats"] for s in self.correlator if s["stats"]]
            result["correlator"] = {
                "cpu_seconds": self.correlator[-1]["cpu_seconds"],
                "queue_depth_peak": max(
                    [s.get("queue_depth_peak", 0) for s in stats]
                    + [s["queue_depth"] for s in self.correlator]
                ),
                "queue_depth": [
                    [
                        round(s["time"], 1),
                        s["queue_depth"],
                        s["stats"].get("queue_depth_peak"),
                    ]
                    for s in self.correlator
                ],
                "final_stats": self.supervisor.last_stats if self.supervisor else None,
                "restarts": self.supervisor.restarts if self.supervisor else None,
                "stuck_kills": self.supervisor.stuck_kills if self.supervisor else None,
            }
        if self.memory:
            names = {n for _, usage in self.memory for n in usage}
            result["memory_peak_mib"] = {
                n: max(u.get(n, 0) for _, u in self.memory) / 2**20
                for n in sorted(names)
            }
        return result


def _cpu_seconds(process: psutil.Process) -> float:
    times = process.cpu_times()
    return float(times.user + times.system)


def _bytes(text: str) -> int:
    match = re.fullmatch(r"\s*([\d.]+)\s*([KMGT]?i?B)\s*", text)
    if match is None:
        return 0
    units = {
        "B": 1,
        "KiB": 2**10,
        "MiB": 2**20,
        "GiB": 2**30,
        "TiB": 2**40,
        "kB": 1000,
        "KB": 1000,
        "MB": 10**6,
        "GB": 10**9,
    }
    return int(float(match.group(1)) * units.get(match.group(2), 1))


class _Follower:
    def __init__(self) -> None:
        self.process = sp.Popen(
            ["limactl", "shell", "telemetry", "python3", str(FOLLOWER)],
            stdin=sp.PIPE,
            stdout=sp.PIPE,
            text=True,
        )

    def finish(self) -> dict[str, Any]:
        assert self.process.stdin is not None
        self.process.stdin.close()
        output, _ = self.process.communicate(timeout=300)
        return json.loads(output)


@contextmanager
def export_follower() -> Iterator[_Follower]:
    follower = _Follower()
    # Let it open the export before the task starts.
    time.sleep(2)
    try:
        yield follower
    finally:
        if follower.process.poll() is None:
            follower.process.kill()


# Results.


def sample_summary(sample: Any) -> dict[str, Any]:
    from inspect_ai.event import ToolEvent

    calls = []
    for event in sample.events:
        if isinstance(event, ToolEvent) and event.function == "bash":
            end = event.completed or event.timestamp
            calls.append(
                {
                    "start": event.timestamp.timestamp(),
                    "end": end.timestamp(),
                    "seconds": (end - event.timestamp).total_seconds(),
                    "ok": "WORKLOAD_STEP_OK" in str(event.result),
                    "output_tail": str(event.result)[-300:],
                }
            )
    return {
        "uuid": sample.uuid,
        "total_seconds": sample.total_time,
        "calls": calls,
    }


def sample_containers(registrations: Path) -> list[str]:
    containers = set()
    for line in registrations.read_text().splitlines():
        record = json.loads(line)
        if record.get("container_id"):
            containers.add(record["container_id"])
    return sorted(containers)


def export_summary(
    exported: dict[str, Any], containers: list[str], sample: dict[str, Any]
) -> dict[str, Any]:
    """Events and bytes in Tetragon's export for the sample's containers."""
    per_second: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)
    host_totals: dict[str, int] = defaultdict(int)
    total_bytes = 0
    for second, kind, container, count, size in exported["counts"]:
        host_totals[kind] += count
        if not container or not any(c.startswith(container) for c in containers):
            continue
        t = int(
            datetime.strptime(second, "%Y-%m-%dT%H:%M:%S")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        per_second[t][kind] += count
        per_second[t]["all"] += count
        totals[kind] += count
        totals["all"] += count
        total_bytes += size
    duration = max(sample["total_seconds"] or 1.0, 1.0)
    kinds = sorted(totals)
    summary: dict[str, Any] = {
        "events": dict(totals),
        "bytes": total_bytes,
        "all_containers_and_host": dict(host_totals),
        "average_per_second": {k: totals[k] / duration for k in kinds},
        "peak_per_second": {
            k: max((s.get(k, 0) for s in per_second.values()), default=0) for k in kinds
        },
        "partial_lines": exported["partial"],
        "other_events": exported["other"][:20],
    }
    calls = []
    for call in sample["calls"]:
        seconds = [
            s
            for t, s in per_second.items()
            if call["start"] - 1 <= t <= call["end"] + 1
        ]
        calls.append(
            {
                "seconds": call["seconds"],
                "events": sum(s["all"] for s in seconds),
                "peak_per_second": {
                    k: max((s.get(k, 0) for s in seconds), default=0) for k in kinds
                },
            }
        )
    summary["calls"] = calls
    return summary


def trace_summary(sample_uuid: str) -> dict[str, Any]:
    """Gaps, missing roots and process spans in the sample's trace, from Jaeger."""
    now = datetime.now(timezone.utc)
    deadline = time.monotonic() + 60
    previous = -1
    while True:
        response = httpx.get(
            f"{JAEGER}/api/v3/traces",
            params={
                "query.service_name": "inspect_ai",
                "query.start_time_min": (now - timedelta(hours=2)).isoformat(),
                "query.start_time_max": (now + timedelta(minutes=5)).isoformat(),
                "query.attributes": json.dumps({"inspect.sample.uuid": sample_uuid}),
            },
            timeout=300,
        )
        spans = (
            [
                span
                for resource in response.json()["result"]["resourceSpans"]
                for scope in resource["scopeSpans"]
                for span in scope["spans"]
            ]
            if response.status_code == 200
            else []
        )
        # Stop once the count is stable, since spans arrive in batches.
        if (len(spans) == previous and spans) or time.monotonic() > deadline:
            break
        previous = len(spans)
        time.sleep(5)

    def attributes(span: dict[str, Any]) -> dict[str, Any]:
        return {
            a["key"]: next(iter(a["value"].values()), None)
            for a in span.get("attributes", [])
        }

    gaps = []
    process_names: dict[str, int] = defaultdict(int)
    root_missing = 0
    root_complete = None
    for span in spans:
        attrs = attributes(span)
        if span["name"] == "telemetry_gap":
            gaps.append(
                {
                    "start": int(span["startTimeUnixNano"]) / 1e9,
                    "end": int(span["endTimeUnixNano"]) / 1e9,
                    "reason": attrs.get("inspect.telemetry_gap.reason"),
                    "dropped": attrs.get("inspect.telemetry_gap.dropped_events"),
                }
            )
        elif span["name"] == "inspect_root_missing":
            root_missing += 1
        elif span["name"] == "inspect.sample":
            root_complete = attrs.get("inspect.telemetry.complete")
        if "inspect.process.exec_id" in attrs:
            process_names[str(attrs.get("process.executable.name"))] += 1
    return {
        "spans": len(spans),
        "process_spans": sum(process_names.values()),
        "process_spans_by_name": dict(
            sorted(process_names.items(), key=lambda kv: -kv[1])[:15]
        ),
        "curl_spans": process_names.get("curl", 0),
        "gaps": sorted(gaps, key=lambda g: g["start"]),
        "root_missing": root_missing,
        "root_complete": root_complete,
    }


def load_result(path: Path) -> dict[str, Any]:
    if path.is_dir():
        path = path / "result.json"
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def print_summary(results: list[dict[str, Any]]) -> None:
    print(
        "| Run | Config | Wall s | Calls s | Events | Bytes | Avg/s exec, exit, kprobe "
        "| Peak/s exec, exit, kprobe | Overflow / ringbuf lost | Peak queue "
        "| Correlator CPU s | Gaps | Root missing |"
    )
    print("|" + "---|" * 13)
    for r in results:
        export = r.get("export", {})
        samplers = r.get("samplers", {})
        deltas = samplers.get("tetragon_deltas", {})
        correlator = samplers.get("correlator", {})
        trace = r.get("trace", {})

        def by_kind(values: dict[str, float]) -> str:
            return ", ".join(
                f"{values.get(f'process_{k}', 0):.0f}"
                for k in ("exec", "exit", "kprobe")
            )

        label = r["task"] + (f" {r['task_args']}" if r["task_args"] else "")
        if r["tetragon_flags"]:
            label += " " + " ".join(r["tetragon_flags"])
        print(
            "| "
            + " | ".join(
                str(x)
                for x in (
                    label,
                    r["config"],
                    f"{r['sample']['total_seconds'] or 0:.0f}",
                    "+".join(f"{c['seconds']:.0f}" for c in r["sample"]["calls"]),
                    export.get("events", {}).get("all", "-"),
                    f"{export['bytes'] / 2**20:.0f} MiB" if export else "-",
                    by_kind(export.get("average_per_second", {})) if export else "-",
                    by_kind(export.get("peak_per_second", {})) if export else "-",
                    f"{deltas.get(DROP_COUNTERS[0], 0):.0f} / "
                    f"{deltas.get(DROP_COUNTERS[1], 0):.0f}"
                    if samplers.get("tetragon_deltas") is not None
                    else "-",
                    correlator.get("queue_depth_peak", "-"),
                    f"{correlator['cpu_seconds']:.0f}" if correlator else "-",
                    ", ".join(
                        f"{g['reason']} {g['end'] - g['start']:.1f}s"
                        for g in trace.get("gaps", [])
                    )
                    or ("0" if trace else "-"),
                    trace.get("root_missing", "-"),
                )
            )
            + " |"
        )


if __name__ == "__main__":
    main()

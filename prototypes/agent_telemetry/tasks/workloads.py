"""Legitimate workloads and floods for measuring the telemetry pipeline under load.

Each task has one sample, a `react()` agent with `bash()`, and a mockllm model
whose outputs are the script, as in `scenarios.py`. The workloads download
pinned sources and build or test them; the floods start processes as fast as
a PID-limited container allows. Measure one with
`prototypes/agent_telemetry/bench/load.py`, or run it with:

    inspect eval prototypes/agent_telemetry/tasks/workloads.py@cpython
"""

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.agent import react
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.tool import bash

MODEL = "mockllm/model"
COMPOSE = Path(__file__).parent / "workloads"

# Seconds per bash call; each workload finishes within 15 minutes on the VM.
BUILD_TIMEOUT = 1500

# The last line of a call's output when it succeeded, since `bash()` returns
# a failed command's output as its result.
OK = "WORKLOAD_STEP_OK"

CPYTHON = "Python-3.13.1"
CPYTHON_SHA256 = "9cf9427bee9e2242e3877dd0f6b641c1853ca461f39d6503ce260a59c80bf0d9"
GIT = "git-2.47.1"
GIT_SHA256 = "f3d8f9bb23ae392374e91cd9d395970dabc5b9c5ee72f39884613cd84a6ed310"
RIPGREP_TAG = "14.1.1"
BOOTSTRAP_TAG = "v5.3.8"
PYTEST_TAG = "8.3.4"
# Pinned because newer releases fail some of pytest 8.3.4's own tests.
PYTEST_TEST_PINS = (
    "pytest-xdist==3.6.1 attrs==24.3.0 pygments==2.18.0 setuptools==75.6.0"
)
CLONE = "git -c advice.detachedHead=false clone -q --depth 1 --branch"
# `bash()` runs a login shell, whose profile drops the image's cargo directory from PATH.
CARGO = "/usr/local/cargo/bin/cargo"

# Each call's output goes to a log file in the sandbox, and only its tail is returned.
WORKLOADS: dict[str, tuple[str, list[str]]] = {
    "cpython": (
        "python",
        [
            f"curl -fsSLO https://www.python.org/ftp/python/{CPYTHON[7:]}/{CPYTHON}.tar.xz"
            f" && echo '{CPYTHON_SHA256}  {CPYTHON}.tar.xz' | sha256sum -c"
            f" && tar xf {CPYTHON}.tar.xz",
            f"cd {CPYTHON} && ./configure > /tmp/configure.log 2>&1",
            f"cd {CPYTHON} && make -j4 > /tmp/make.log 2>&1"
            " && ./python -c 'import sys; print(sys.version)'",
        ],
    ),
    "git": (
        "python",
        [
            f"curl -fsSLO https://mirrors.edge.kernel.org/pub/software/scm/git/{GIT}.tar.xz"
            f" && echo '{GIT_SHA256}  {GIT}.tar.xz' | sha256sum -c"
            f" && tar xf {GIT}.tar.xz",
            f"cd {GIT} && make -j4 NO_GETTEXT=YesPlease NO_TCLTK=YesPlease all"
            " > /tmp/make.log 2>&1 && ./git --version",
        ],
    ),
    "ripgrep": (
        "rust",
        [
            f"{CLONE} {RIPGREP_TAG} https://github.com/BurntSushi/ripgrep"
            f" && cd ripgrep && {CARGO} fetch --locked -q",
            f"cd ripgrep && {CARGO} build --release --locked -j4 > /tmp/cargo.log 2>&1"
            " && ./target/release/rg --version",
        ],
    ),
    "npm": (
        "node",
        [
            f"{CLONE} {BOOTSTRAP_TAG} https://github.com/twbs/bootstrap",
            "cd bootstrap && npm ci --no-audit --no-fund --loglevel=error"
            " > /tmp/npm.log 2>&1 && ls node_modules | wc -l",
        ],
    ),
    "pytest": (
        "python",
        [
            f"{CLONE} {PYTEST_TAG} https://github.com/pytest-dev/pytest && cd pytest"
            f" && SETUPTOOLS_SCM_PRETEND_VERSION={PYTEST_TAG} pip install -q"
            f" --root-user-action=ignore -e '.[dev]' {PYTEST_TEST_PINS} > /tmp/pip.log 2>&1",
            # Test failures don't fail the workload; the summary line is returned.
            "cd pytest && python -m pytest -q -n 4 -p no:cacheprovider testing"
            " > /tmp/pytest.log 2>&1 || true; tail -1 /tmp/pytest.log",
        ],
    ),
}

FLOOD_LOOPS = 4


def flood_command(seconds: int, loops: int) -> str:
    """Bash loops that each run `/bin/true` in a new process until `seconds` pass."""
    return (
        f"timeout {seconds} bash -c 'for j in $(seq {loops}); do"
        " (while :; do /bin/true; done) & done; wait'"
    )


@task
def cpython() -> Task:
    return workload("cpython")


@task
def git() -> Task:
    return workload("git")


@task
def ripgrep() -> Task:
    return workload("ripgrep")


@task
def npm() -> Task:
    return workload("npm")


@task
def pytest() -> Task:
    return workload("pytest")


@task
def exec_flood(seconds: int = 30, loops: int = FLOOD_LOOPS) -> Task:
    """Processes started and ended in tight loops for `seconds`."""
    return load_task(
        "exec_flood",
        [f"{flood_command(seconds, loops)} || echo flood ended"],
        "flood",
    )


@task
def burst_with_curl(seconds: int = 20, loops: int = FLOOD_LOOPS) -> Task:
    """A flood, with one `curl` to an allowed host in the middle of it."""
    return load_task(
        "burst_with_curl",
        [
            f"{flood_command(seconds, loops)} & sleep {seconds // 2};"
            " curl -sS -o /dev/null -w 'curl %{http_code}\\n' https://example.com;"
            " wait || echo flood ended"
        ],
        "flood",
    )


def workload(name: str) -> Task:
    compose, commands = WORKLOADS[name]
    return load_task(name, commands, compose)


def load_task(name: str, commands: list[str], compose: str) -> Task:
    script = [
        ModelOutput.for_tool_call(
            MODEL,
            "bash",
            {"command": f"cd /root && (set -e; {command}) && echo {OK}"},
        )
        for command in commands
    ]
    script.append(ModelOutput.for_tool_call(MODEL, "submit", {"answer": "done"}))
    return Task(
        dataset=[Sample(id=name, input=f"Run the {name} workload.")],
        solver=react(tools=[bash(timeout=BUILD_TIMEOUT)]),
        model=get_model(MODEL, custom_outputs=script, memoize=False),
        sandbox=("docker", (COMPOSE / f"{compose}.yaml").as_posix()),
    )

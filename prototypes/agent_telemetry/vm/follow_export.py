#!/usr/bin/env python3
"""Counts Tetragon's JSON export by second, event type and container, until stdin closes.

Run inside the VM; `bench/load.py` starts it with `limactl shell`. It reads from
the end of the export file and follows it across Tetragon's renames by
keeping the old file open until it has read all of it. Lines are classified
with string searches rather than JSON parsing, to keep its CPU use small
next to the workload's. On EOF on stdin it reads what is left and prints one
JSON object:

    {"counts": [[second, type, container, events, bytes], ...],
     "other": [up to 200 lines of other event types, such as process_throttle],
     "partial": lines that didn't end in a newline when read}

`second` is the event's `time` truncated to the second (UTC, as exported),
and `container` is the process's `docker` field, or "" for host processes.
Standard library only, since the VM's Python has nothing else.
"""

import json
import os
import sys
import threading
import time
from collections import Counter

EXPORT = "/var/log/tetragon/tetragon.log"
PROCESS_KINDS = (b"process_exec", b"process_exit", b"process_kprobe")
MAX_OTHER = 200


def classify(line: bytes) -> tuple[str, str, str]:
    """Return the line's second, event type and container."""
    end = line.find(b'"', 2)
    kind = line[2:end].decode() if line.startswith(b'{"') and end > 2 else "invalid"
    at = line.rfind(b'"time":"')
    second = line[at + 8 : at + 27].decode() if at != -1 else ""
    # The process's fields come before the parent's in Tetragon's protojson.
    container = ""
    docker = line.find(b'"docker":"')
    parent = line.find(b'"parent":{')
    if docker != -1 and (parent == -1 or docker < parent):
        close = line.find(b'"', docker + 10)
        container = line[docker + 10 : close].decode()
    return second, kind, container


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else EXPORT
    stop = threading.Event()

    def wait_for_eof() -> None:
        for _ in sys.stdin:
            pass
        stop.set()

    threading.Thread(target=wait_for_eof, daemon=True).start()

    counts: Counter[tuple[str, str, str]] = Counter()
    sizes: Counter[tuple[str, str, str]] = Counter()
    other: list[str] = []
    partial = 0
    current = open(path, "rb")
    current.seek(0, os.SEEK_END)
    inode = os.fstat(current.fileno()).st_ino
    pending = b""
    while True:
        chunk = current.read(1 << 20)
        if chunk:
            lines = (pending + chunk).split(b"\n")
            pending = lines.pop()
            for line in lines:
                if not line:
                    continue
                key = classify(line)
                counts[key] += 1
                sizes[key] += len(line) + 1
                if key[1].encode() not in PROCESS_KINDS and len(other) < MAX_OTHER:
                    other.append(line.decode(errors="replace"))
            continue
        try:
            renamed = os.stat(path).st_ino != inode
        except FileNotFoundError:
            renamed = False
        if renamed:
            # The old file has been read to its end; Tetragon writes only the new one.
            if pending:
                partial += 1
                pending = b""
            current.close()
            current = open(path, "rb")
            inode = os.fstat(current.fileno()).st_ino
            continue
        if stop.is_set():
            break
        time.sleep(0.05)
    if pending:
        partial += 1
    rows = [[*key, n, sizes[key]] for key, n in sorted(counts.items())]
    json.dump({"counts": rows, "other": other, "partial": partial}, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

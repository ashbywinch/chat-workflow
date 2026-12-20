#!/usr/bin/env python3
"""Run a command with a hard timeout."""

import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path

# Running a script puts its own directory on sys.path, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_reporting import EvalEntry  # noqa: E402 — follows the sys.path insert above


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a command with timeout and propagate exit code"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        required=True,
        help="Timeout in seconds before terminating the command",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to run after --",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]

    if not command:
        print("No command specified", file=sys.stderr)
        return 2

    _env = dict(os.environ)
    _env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        env=_env,
    )

    def _stream(chunk_bytes: int = 4096) -> None:
        """Forward raw chunks as they arrive, not line-buffered.

        unittest's default output is a stream of dots with no newlines; a
        readline() loop would hold them until the next failure or test name.
        Reading the pipe directly in 4 KiB chunks makes the run legible while
        it is happening: small enough to surface output promptly, large enough
        not to issue one syscall per byte.
        """
        assert process.stdout is not None
        fd = process.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, chunk_bytes)
            except OSError:
                break
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()

    reader = threading.Thread(target=_stream, daemon=True)
    reader.start()

    timed_out = False
    try:
        process.wait(timeout=args.timeout)
        reader.join(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        print(
            f"\n✕ TIMED OUT after {args.timeout}s",
            file=sys.stderr,
            flush=True,
        )
        timed_out = True

    # Print the eval summary from every worker's report file. Parallel workers
    # append to their own file, so no two processes share a writer; a repeated
    # test keeps its last line rather than being counted twice.
    entries: dict[str, EvalEntry] = {}
    for report_path in sorted((Path("test-results")).glob("eval-report*.txt")):
        for line in report_path.read_text().splitlines():
            entry = EvalEntry.from_line(line)
            if entry is not None:
                entries[entry.test_name] = entry
    if entries:
        total_s = sum(entry.duration_s for entry in entries.values())
        total_tok = sum(entry.total_tok for entry in entries.values())
        tag = "⏰ PARTIAL (timed out)" if timed_out else "✓"
        print(
            f"\n{tag}  {len(entries)} tests  {total_s:.0f}s  {total_tok:,} tok",
            flush=True,
        )

    return 124 if timed_out else (process.returncode or 0)


if __name__ == "__main__":
    raise SystemExit(main())

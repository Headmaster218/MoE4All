"""Cooperative resource/performance admission for commands, with atomic registration.

Resource holders may overlap. Performance holders exclude all other heavy work.
An OS file lock protects the short admission transaction; JSON markers describe
long-lived occupancy. Abandoned markers fail closed and are never auto-deleted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

DEFAULT_ROOT = Path(r"D:\AIinfr\infr\local-work\runtime\infr\resource-coordination")


@contextmanager
def admission_gate(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "admission.guard").open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        if os.name == "nt":
            import msvcrt
            while True:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.025)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


class Lease:
    def __init__(self, root: Path, kind: str, owner: str, timeout: float = 3600):
        if kind not in ("resource", "performance"):
            raise ValueError("Unknown lock kind")
        self.root = Path(root)
        self.kind = kind
        self.owner = owner
        self.timeout = timeout
        self.token = uuid.uuid4().hex
        self.marker = self.root / f"{kind}-{self.token}.json"
        self.pending = self.root / f"pending-{self.token}.json"
        self.held = False
        self.data = dict(kind=kind, owner=owner, token=self.token,
                         pid=os.getpid(), created_at=time.time())

    def _write(self, path):
        with path.open("x", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2)

    def _remove_own(self, path):
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")).get("token") != self.token:
                raise RuntimeError("Refusing to remove a foreign lock")
            path.unlink()

    def acquire(self):
        if self.held:
            raise RuntimeError("Lease already held")
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                with admission_gate(self.root):
                    if self.kind == "performance" and not self.pending.exists():
                        self._write(self.pending)
                    resources = list(self.root.glob("resource-*.json"))
                    performances = list(self.root.glob("performance-*.json"))
                    waiting = sorted(self.root.glob("pending-*.json"),
                                     key=lambda p: (p.stat().st_mtime_ns, p.name))
                    allowed = not performances
                    if self.kind == "resource":
                        allowed = allowed and not waiting
                    else:
                        allowed = allowed and not resources and waiting[0] == self.pending
                    if allowed:
                        self._write(self.marker)
                        self.held = True
                        self._remove_own(self.pending)
                        return self
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for {self.kind} admission")
                time.sleep(0.1)
        except BaseException:
            self.release()
            raise

    def release(self):
        with admission_gate(self.root):
            self._remove_own(self.pending)
            self._remove_own(self.marker)
            self.held = False

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_):
        self.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("resource", "performance"), required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--cwd", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A command is required after --")
    try:
        with Lease(args.root, args.kind, args.owner, args.timeout) as lease:
            print(json.dumps(dict(event="lock-acquired", kind=args.kind,
                                  marker=str(lease.marker), pid=os.getpid())), flush=True)
            child = subprocess.Popen(command, cwd=args.cwd)
            try:
                return child.wait()
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
                raise
    except TimeoutError as error:
        print(str(error), file=sys.stderr)
        return 75


if __name__ == "__main__":
    sys.exit(main())

"""Cross-process admission tests; all synthetic locks live in an isolated temp root."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from resource_lock import Lease


class CoordinationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="two-class-lock-")
        self.root = Path(self.tmp.name)
        self.children = []

    def tearDown(self):
        for child, done in self.children:
            done.touch()
        for child, _ in self.children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait()
        self.tmp.cleanup()

    def wait_for(self, predicate, seconds=10):
        deadline = time.monotonic() + seconds
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail("Timed out waiting for actor progress")
            time.sleep(0.02)

    def actor(self, kind, name):
        ready = self.root / (name + ".ready")
        done = self.root / (name + ".done")
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                  "actor", str(self.root), kind, str(ready), str(done)])
        self.children.append((child, done))
        return child, ready, done

    def test_resources_overlap_in_distinct_processes(self):
        with Lease(self.root, "resource", "parent"):
            child, ready, _ = self.actor("resource", "second")
            self.wait_for(ready.exists)
            self.assertIsNone(child.poll())
            self.assertEqual(len(list(self.root.glob("resource-*.json"))), 2)

    def test_performance_waits_for_every_resource_and_blocks_new_arrivals(self):
        first = Lease(self.root, "resource", "one").acquire()
        second = Lease(self.root, "resource", "two").acquire()
        try:
            perf, perf_ready, perf_done = self.actor("performance", "perf")
            self.wait_for(lambda: bool(list(self.root.glob("pending-*.json"))))
            third, third_ready, _ = self.actor("resource", "third")
            first.release()
            self.assertFalse(perf_ready.exists())
            self.assertFalse(third_ready.exists())
            second.release()
            self.wait_for(perf_ready.exists)
            self.assertFalse(third_ready.exists())
            self.assertEqual(len(list(self.root.glob("performance-*.json"))), 1)
            self.assertEqual(len(list(self.root.glob("resource-*.json"))), 0)
            perf_done.touch()
            self.assertEqual(perf.wait(timeout=10), 0)
            self.wait_for(third_ready.exists)
            self.assertIsNone(third.poll())
        finally:
            first.release()
            second.release()

    def test_performance_excludes_performance_and_resource(self):
        with Lease(self.root, "performance", "parent"):
            _, resource_ready, _ = self.actor("resource", "resource")
            _, performance_ready, _ = self.actor("performance", "performance")
            self.wait_for(lambda: bool(list(self.root.glob("pending-*.json"))))
            self.assertFalse(resource_ready.exists())
            self.assertFalse(performance_ready.exists())
        self.wait_for(performance_ready.exists)
        self.assertFalse(resource_ready.exists())

    def test_timeout_removes_own_waiter_without_releasing_another_owner(self):
        with Lease(self.root, "resource", "parent") as parent:
            with self.assertRaises(TimeoutError):
                Lease(self.root, "performance", "timed-out", timeout=0).acquire()
            self.assertTrue(parent.marker.exists())
            self.assertFalse(list(self.root.glob("pending-*.json")))

    def test_exception_releases_only_own_marker(self):
        with Lease(self.root, "resource", "other") as other:
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with Lease(self.root, "resource", "mine"):
                    raise RuntimeError("test failure")
            self.assertEqual(list(self.root.glob("resource-*.json")), [other.marker])

    def test_command_failure_propagates_and_releases(self):
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("resource_lock.py")),
                                 "--kind", "resource", "--owner", "failed-command",
                                 "--root", str(self.root), "--",
                                 sys.executable, "-c", "raise SystemExit(7)"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(json.loads(result.stdout)["kind"], "resource")
        self.assertFalse(list(self.root.glob("resource-*.json")))


if __name__ == "__main__":
    if sys.argv[1:2] == ["actor"]:
        _, _, root, kind, ready, done = sys.argv
        with Lease(Path(root), kind, Path(ready).stem, timeout=20):
            Path(ready).touch()
            while not Path(done).exists():
                time.sleep(0.02)
    else:
        unittest.main()

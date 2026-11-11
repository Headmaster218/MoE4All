#!/usr/bin/env python3
"""Exercise the publisher's real artifact locator with a mocked GitHub API."""

from fnmatch import fnmatchcase
import json
from pathlib import Path
import re
import shutil
import subprocess
import textwrap
import unittest

import release_ci


WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
COMMIT = "1" * 40
VERSION = "1.2.3"


def job_text(workflow, job):
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    match = re.search(r"(?ms)^  " + re.escape(job) + r":\n(.*?)(?=^  [\w-]+:|\Z)", text)
    if not match:
        raise AssertionError("Missing workflow job: " + job)
    return match.group(1)


def matrix_entries(text):
    entries = {}
    for match in re.finditer(r"(?m)^          - arch: (\S+)\n((?:            [^\n]+\n)+)", text):
        entries[match.group(1)] = {
            key: value.strip("'\"")
            for key, value in re.findall(r"(?m)^            ([\w-]+): (.*)$", match.group(2))
        }
    return entries


class ReleasePipelineTests(unittest.TestCase):
    def artifacts(self, omit=None, expired=None, version=VERSION):
        result = []
        for platform in release_ci.PLATFORMS:
            if platform == omit:
                continue
            name = release_ci.expected_archive(platform, version)
            name = name.removesuffix(".tar.gz").removesuffix(".zip")
            result.append({"name": name, "expired": platform == expired})
        return result

    def locate(self, runs, artifacts):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is required to exercise actions/github-script")
        match = re.search(r"(?ms)^          script: \|\n(.*)", job_text("release.yml", "locate"))
        self.assertIsNotNone(match)
        script = textwrap.dedent(match.group(1))
        payload = {"runs": runs, "artifacts": artifacts, "commit": COMMIT, "version": VERSION}
        harness = """
const assert = require('node:assert/strict');
const outputs = {};
const context = {repo: {owner: 'Headmaster218', repo: 'MoE4All'}, sha: input.commit};
process.env.VERSION = input.version;
const core = {notice() {}, setOutput(key, value) { outputs[key] = value; }};
const listWorkflowRunArtifacts = () => {};
const github = {
  rest: {actions: {
    async listWorkflowRuns(options) {
      assert.equal(options.workflow_id, 'release-validation.yml');
      assert.equal(options.head_sha, input.commit);
      assert.equal(options.status, 'success');
      return {data: {workflow_runs: input.runs}};
    },
    listWorkflowRunArtifacts,
  }},
  async paginate(method, options) {
    assert.equal(method, listWorkflowRunArtifacts);
    return input.artifacts[String(options.run_id)] || [];
  },
};
(async () => {
  const execute = new (Object.getPrototypeOf(async function() {}).constructor)(
    'github', 'context', 'core', script);
  await execute(github, context, core);
  process.stdout.write(JSON.stringify(outputs));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(
            [node], input="const input = " + json.dumps(payload) + ";\nconst script = "
            + json.dumps(script) + ";\n" + harness,
            text=True, capture_output=True, check=True, timeout=20,
        )
        return json.loads(result.stdout)

    def run_record(self, run_id=1, commit=COMMIT, conclusion="success"):
        return {"id": run_id, "head_sha": commit, "conclusion": conclusion}

    def test_locate_promotes_complete_exact_sha_four_platform_build(self):
        self.assertEqual(
            {"run-id": "1", "source": "validated"},
            self.locate([self.run_record()], {"1": self.artifacts()}),
        )

    def test_locate_rebuilds_when_any_platform_is_missing_or_expired(self):
        for platform in release_ci.PLATFORMS:
            for kind in ("omit", "expired"):
                with self.subTest(platform=platform, kind=kind):
                    self.assertEqual(
                        {"run-id": "", "source": "rebuilt"},
                        self.locate([self.run_record()], {"1": self.artifacts(**{kind: platform})}),
                    )

    def test_locate_rejects_different_sha_failed_run_and_version(self):
        runs = [self.run_record(1, "2" * 40), self.run_record(2, conclusion="failure"),
                self.run_record(3)]
        self.assertEqual(
            {"run-id": "", "source": "rebuilt"},
            self.locate(runs, {"1": self.artifacts(), "2": self.artifacts(),
                               "3": self.artifacts(version="1.2.2")}),
        )

    def test_locate_can_use_earlier_complete_run_after_legacy_three_platform_run(self):
        self.assertEqual(
            {"run-id": "2", "source": "validated"},
            self.locate([self.run_record(1), self.run_record(2)],
                        {"1": self.artifacts(omit="linux-aarch64"), "2": self.artifacts()}),
        )

    def test_locate_rebuilds_without_validation_runs(self):
        self.assertEqual({"run-id": "", "source": "rebuilt"}, self.locate([], {}))

    def test_linux_validation_and_fallback_use_same_native_release_matrix(self):
        for workflow in ("release-validation.yml", "release.yml"):
            self.assertIn("uses: ./.github/workflows/release-linux.yml", job_text(workflow, "linux"))
        package = job_text("release-linux.yml", "package")
        self.assertEqual(
            {"x86_64": "ubuntu-22.04", "aarch64": "ubuntu-22.04-arm"},
            dict(re.findall(r"- arch: (\S+)\n\s+runner: (\S+)", package)),
        )
        self.assertIn("test \"$(getconf GNU_LIBC_VERSION)\" = 'glibc 2.35'", package)
        # All matrix variants must produce manifests, checksums and attestations.
        for token in ("--platform linux-${{ matrix.arch }}", "--commit \"$GITHUB_SHA\"",
                      "dist/release-manifest-linux-${{ matrix.arch }}.json",
                      "dist/${{ steps.release.outputs.archive }}.sha256",
                      "actions/attest-build-provenance@", "fail-fast: false"):
            self.assertIn(token, package)

    def test_arm_ci_remains_required_but_submission_only_prs_skip_compilation(self):
        for job in ("clippy", "test", "cpu-goldens", "build"):
            with self.subTest(job=job):
                text = job_text("ci.yml", job)
                self.assertIn("if: needs.classify.outputs.submission_only != 'true'", text)
                self.assertEqual(
                    {"x86_64": "ubuntu-26.04", "aarch64": "ubuntu-26.04-arm"},
                    dict(re.findall(r"- arch: (\S+)\n\s+runner: (\S+)", text)),
                )
                self.assertIn("shared-key: ${{ matrix.cache-key }}", text)
                self.assertEqual(
                    {"x86_64": "workspace-v1", "aarch64": "linux-aarch64"},
                    {arch: values["cache-key"] for arch, values in matrix_entries(text).items()},
                )
                self.assertIn("needs." + job + ".result", job_text("ci.yml", "gate"))

    def test_release_caches_reuse_x86_names_and_isolate_arm(self):
        package = job_text("release-linux.yml", "package")
        fields = ("cache-key", "shaderc-key", "shaderc-path", "codec-key-arch")
        self.assertEqual(
            {
                "x86_64": ("linux-release-x86-64-glibc235", "shaderc-linux-ubuntu2204-v2026.3",
                           "shaderc-2026.3", "x64"),
                "aarch64": ("linux-release-aarch64-glibc235", "shaderc-linux-aarch64-ubuntu2204-v2026.3",
                            "shaderc-aarch64-2026.3", "aarch64"),
            },
            {arch: tuple(values[field] for field in fields)
             for arch, values in matrix_entries(package).items()},
        )
        for token in (
            "shared-key: ${{ matrix.cache-key }}",
            "path: ${{ runner.temp }}/${{ matrix.shaderc-path }}",
            "key: ${{ matrix.shaderc-key }}",
            'bash scripts/install-shaderc-linux.sh "$RUNNER_TEMP/${{ matrix.shaderc-path }}"',
            'echo "$RUNNER_TEMP/${{ matrix.shaderc-path }}/bin" >> "$GITHUB_PATH"',
            "key: image-codecs-v1-ubuntu-22.04-${{ matrix.codec-key-arch }}-${{ hashFiles('scripts/build-image-codecs.py') }}",
        ):
            self.assertIn(token, package)

    def test_release_validation_triggers_versions_collectors_and_script_tests(self):
        workflow = (WORKFLOWS / "release-validation.yml").read_text(encoding="utf-8")
        paths = re.search(r"(?m)^    paths:\n((?:      - [^\n]+\n)+)", workflow)
        self.assertIsNotNone(paths)
        patterns = re.findall(r"(?m)^      - '([^']+)'$", paths.group(1))
        for path in (
            "Cargo.toml", "Cargo.lock", "scripts/benchmark-hardware.sh",
            "scripts/benchmark-hardware.ps1", "crates/infr-cli/src/benchmark_hardware.rs",
            "crates/infr-cli/src/main.rs", "scripts/test_benchmark_hardware.py",
            "scripts/test_release_pipeline.py", "scripts/test-wizard-reminders.sh",
            "scripts/Test-WizardStartupPolicy.ps1", "scripts/run-release-100-benchmark.test.cjs",
        ):
            with self.subTest(trigger=path):
                self.assertTrue(any(fnmatchcase(path, pattern) for pattern in patterns), path)
        for path in ("README.md", "README_EN.md", "documentation/guide/linux-build-and-run.md",
                     "scripts/README.md", "benchmark-database/v1/2026-11/report.m4b"):
            with self.subTest(no_trigger=path):
                self.assertFalse(any(fnmatchcase(path, pattern) for pattern in patterns), path)

    def test_native_arm_ci_covers_collector_smoke_and_wizard_reminders(self):
        tests = job_text("ci.yml", "test")
        self.assertIn("bash scripts/smoke-linux-wizard.sh", tests)
        self.assertIn("bash scripts/test-wizard-reminders.sh", tests)
        smoke = (WORKFLOWS.parent.parent / "scripts" / "smoke-linux-wizard.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("scripts/test_benchmark_hardware.py", smoke)
        self.assertIn("bash scripts/smoke-linux-wizard.sh", job_text("release-linux.yml", "package"))


if __name__ == "__main__":
    unittest.main()

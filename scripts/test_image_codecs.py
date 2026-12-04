#!/usr/bin/env python3
"""Regression coverage for the pinned dav1d MSVC backport and source checks."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "build_image_codecs", Path(__file__).with_name("build-image-codecs.py"))
codecs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codecs)

HEADER = "#pragma warning(push)\n#if defined(__clang__) && __has_include_next(<stdatomic.h>)\n#endif\n"


class ImageCodecTests(unittest.TestCase):
    def test_backport_is_idempotent_and_preserves_other_content(self):
        patched = codecs.dav1d_msvc_compat(HEADER)
        self.assertEqual(patched.count("#define __has_include_next(x) 0"), 1)
        self.assertEqual(codecs.dav1d_msvc_compat(patched), patched)
        self.assertTrue(patched.startswith("#pragma warning(push)\n"))
        self.assertTrue(patched.endswith("#endif\n"))

    def test_unexpected_header_is_rejected(self):
        with self.assertRaises(ValueError):
            codecs.dav1d_msvc_compat("unexpected contents")

    def test_git_checkout_accepts_only_the_exact_backport(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            header = root / codecs.DAV1D_MSVC_HEADER
            header.parent.mkdir(parents=True)
            header.write_text(HEADER, encoding="utf-8")

            def git(*args):
                return subprocess.check_output(["git", "-C", str(root), *args], text=True)

            git("init", "--quiet")
            git("config", "core.autocrlf", "false")
            git("config", "user.name", "Codec test")
            git("config", "user.email", "codec-test@example.invalid")
            git("add", ".")
            git("-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "fixture")
            revision = git("rev-parse", "HEAD").strip()
            codecs.verify_git_source("dav1d", root, revision)
            header.write_text(codecs.dav1d_msvc_compat(HEADER), encoding="utf-8")
            codecs.verify_git_source("dav1d", root, revision)
            codecs.verify_git_source("dav1d", root, revision)

            with self.assertRaisesRegex(ValueError, "revision"):
                codecs.verify_git_source("dav1d", root, "0" * 40)
            with self.assertRaisesRegex(ValueError, "Modified"):
                codecs.verify_git_source("libheif", root, revision)

            extra = root / "unexpected.txt"
            extra.write_text("untracked", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Modified"):
                codecs.verify_git_source("dav1d", root, revision)
            extra.unlink()

            git("add", ".")
            with self.assertRaisesRegex(ValueError, "Modified"):
                codecs.verify_git_source("dav1d", root, revision)
            git("reset", "--quiet")
            header.write_text(codecs.dav1d_msvc_compat(HEADER) + "// unrelated edit\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Modified"):
                codecs.verify_git_source("dav1d", root, revision)


if __name__ == "__main__":
    unittest.main()

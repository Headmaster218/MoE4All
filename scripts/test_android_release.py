"""No NDK/device/download required. Native ABI/device validation is additional."""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zipfile

import android_release as android


def elf(machine=183, alignment=16384):
    value = bytearray(256)
    value[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<HH", value, 16, 3, machine)
    struct.pack_into("<Q", value, 32, 64)
    struct.pack_into("<HH", value, 54, 56, 1)
    struct.pack_into("<IIQQQQQQ", value, 64, 1, 5, 0, 0, 0, len(value), len(value), alignment)
    return value


class AndroidReleaseTests(unittest.TestCase):
    def test_rejects_wrong_arch_and_non_16k_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "lib.so"
            for data in (b"not an ELF", elf(machine=62), elf(alignment=4096)):
                file.write_bytes(data)
                with self.assertRaises(ValueError):
                    android.elf_info(file)
            file.write_bytes(elf())
            self.assertEqual(android.elf_info(file)["load_alignments"], [16384])

    def test_sdk_allowlist_hashes_and_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            ndk, repo, target = root / "ndk", root / "repo", root / "target"
            ndk.mkdir()
            (ndk / "source.properties").write_text(f"Pkg.Revision = {android.NDK_REVISION}\n")
            (ndk / "NOTICE").write_text("NDK notice")
            tools = android.ndk_tools(ndk)
            tools.parent.mkdir(parents=True)
            (tools.parent / "NOTICE").write_text("toolchain notice")
            for name, data in {
                "Cargo.toml": b'[workspace.package]\nversion="1.4.0"\n',
                "LICENSE": b"license", "documentation/platforms/android.md": b"readme",
                "crates/infr-android/include/moe4all_android.h": b"header",
                # Must not be packaged by a recursive directory walk.
                "private.m4b": b"private", "model.gguf": b"model",
            }.items():
                file = repo / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
            artifact = target / android.TARGET / "release/libmoe4all_android.so"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(elf())
            symbols = "\n".join(f"0 T {name}" for name in android.ABI_EXPORTS)
            def tool(command, **kwargs):
                if "--defined-only" in command:
                    return symbols
                if "--strip-unneeded" in command:
                    Path(command[command.index("-o") + 1]).write_bytes(artifact.read_bytes())
                return ""

            with patch.object(android, "checked", side_effect=tool):
                dest = android.package(repo, ndk, target, root / "output", "a" * 40)
            with zipfile.ZipFile(dest) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(set(archive.namelist()), set(manifest["files"]) | {"manifest.json"})
                self.assertFalse(manifest["apk"])
                self.assertEqual(manifest["commit"], "a" * 40)
                for name, info in manifest["files"].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), info["sha256"])
            with patch.object(android, "checked", side_effect=tool):
                with self.assertRaises(FileExistsError):
                    android.package(repo, ndk, target, root / "output", "a" * 40)

    def test_ndk_revision_is_not_silently_changed(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "source.properties").write_text("Pkg.Revision = wrong\n")
            with self.assertRaises(ValueError):
                android.ndk_tools(root)


if __name__ == "__main__":
    unittest.main()

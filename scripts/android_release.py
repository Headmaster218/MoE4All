"""Build/package the APP-independent Android arm64 foundation (no Gradle or APK).

Requires an already installed NDK r30, Rust Android target and glslc. All output,
Cargo cache and temporary directories must be provided explicitly by the caller.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile
import zipfile

TARGET = "aarch64-linux-android"
NDK_REVISION = "30.0.16248370"
API = 28
ABI_EXPORTS = ("m4a_android_abi_version", "m4a_android_call", "m4a_android_buffer_release")


def source_identity(repo: Path) -> str:
    # Also identifies an uncommitted but frozen local snapshot, without claiming it is HEAD.
    files = [repo / name for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")]
    files += [p for p in (repo / "crates").rglob("*") if p.is_file()]
    digest = hashlib.sha256()
    for file in sorted(files):
        if file.is_file():
            digest.update(file.relative_to(repo).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def ndk_tools(root: Path) -> Path:
    props = (root / "source.properties").read_text(encoding="utf-8")
    revision = next((x.split("=", 1)[1].strip() for x in props.splitlines()
                     if x.startswith("Pkg.Revision")), None)
    if revision != NDK_REVISION:
        raise ValueError(f"expected NDK {NDK_REVISION}, got {revision}")
    host = {"Windows": "windows-x86_64", "Linux": "linux-x86_64"}.get(platform.system())
    if not host:
        raise ValueError("build host must be Windows or Linux x86_64")
    return root / "toolchains/llvm/prebuilt" / host / "bin"


def elf_info(binary: Path) -> dict:
    data = binary.read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("expected little-endian ELF64")
    elf_type, machine = struct.unpack_from("<HH", data, 16)
    if machine != 183 or elf_type != 3:
        raise ValueError("expected AArch64 shared object / PIE")
    phoff = struct.unpack_from("<Q", data, 32)[0]
    phentsize, phnum = struct.unpack_from("<HH", data, 54)
    if phentsize < 56 or not phnum or phoff + phentsize * phnum > len(data):
        raise ValueError("invalid ELF program headers")
    loads = []
    for i in range(phnum):
        fields = struct.unpack_from("<IIQQQQQQ", data, phoff + i * phentsize)
        if fields[0] == 1:
            alignment = fields[7]
            if alignment < 16384 or alignment & (alignment - 1):
                raise ValueError("ELF load segment is not 16 KiB page compatible")
            if fields[2] % alignment != fields[3] % alignment:
                raise ValueError("ELF load offset/address alignment mismatch")
            loads.append(alignment)
    if not loads:
        raise ValueError("ELF has no load segments")
    return {"machine": "AArch64", "elf_type": elf_type, "load_alignments": loads}


def checked(command: list[str], **kwargs) -> str:
    result = subprocess.run(command, check=True, text=True, encoding="utf-8", **kwargs)
    return result.stdout or ""


def build(repo: Path, ndk: Path, target_dir: Path, temp: Path, cargo_home: Path,
          rust_sysroot: Path | None = None, lint: bool = False,
          packages: tuple[str, ...] = ("infr-android", "infr-cli")) -> None:
    tools = ndk_tools(ndk)
    suffix = ".exe" if os.name == "nt" else ""
    wrapper = ".cmd" if os.name == "nt" else ""
    for directory in (target_dir, temp, cargo_home):
        directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CC", "CXX", "CFLAGS", "CXXFLAGS"):
        env.pop(key, None)
    flags = [f"--sysroot={rust_sysroot}"] if rust_sysroot else []
    flags += ["-C", f"link-arg=--target=aarch64-linux-android{API}",
              "-C", "link-arg=-Wl,-z,max-page-size=16384"]
    env.update({
        "CARGO_TARGET_DIR": str(target_dir), "CARGO_HOME": str(cargo_home),
        "TEMP": str(temp), "TMP": str(temp), "TMPDIR": str(temp),
        "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER": str(tools / f"clang{suffix}"),
        "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags),
        "CC_aarch64_linux_android": str(tools / f"aarch64-linux-android{API}-clang{wrapper}"),
        "CXX_aarch64_linux_android": str(tools / f"aarch64-linux-android{API}-clang++{wrapper}"),
        "AR_aarch64_linux_android": str(tools / f"llvm-ar{suffix}"),
    })
    # Discovery/metadata/session integration uses the same engine kernels as desktop.
    if lint:
        checked(["cargo", "clippy", "--release", "--locked", "--target", TARGET,
                 "-p", "infr-android", "-p", "infr-cli", "--all-targets", "--", "-D", "warnings"],
                cwd=repo, env=env)
    checked(["cargo", "build", "--release", "--locked", "--target", TARGET,
             *(v for package in packages for v in ("-p",package))], cwd=repo, env=env)


def package(repo: Path, ndk: Path, target_dir: Path, output: Path, commit: str,
            temp_root: Path | None = None) -> Path:
    tools = ndk_tools(ndk)
    suffix = ".exe" if os.name == "nt" else ""
    artifact = target_dir / TARGET / "release/libmoe4all_android.so"
    elf = elf_info(artifact)
    symbols = checked([str(tools / f"llvm-nm{suffix}"), "-D", "--defined-only", str(artifact)],
                      capture_output=True)
    names = {line.split()[-1] for line in symbols.splitlines() if line.split()}
    if not set(ABI_EXPORTS) <= names:
        raise ValueError("missing Android foundation C ABI exports")
    dynamic = checked([str(tools / f"llvm-readelf{suffix}"), "-d", str(artifact)], capture_output=True)
    needed = [x.split("[", 1)[1].split("]", 1)[0] for x in dynamic.splitlines() if "(NEEDED)" in x]
    allowed = {"libdl.so", "liblog.so", "libm.so", "libc.so", "libc++_shared.so"}
    if set(needed) - allowed:
        raise ValueError(f"unexpected Android runtime dependencies: {set(needed) - allowed}")
    output.mkdir(parents=True, exist_ok=True)
    scratch = temp_root if temp_root is not None else output
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="android-sdk-", dir=scratch) as temporary:
        stripped = Path(temporary) / artifact.name
        checked([str(tools / f"llvm-strip{suffix}"), "--strip-unneeded", "-o", str(stripped), str(artifact)])
        elf_info(stripped)
        native_library = stripped.read_bytes()
    files = {
        "jniLibs/arm64-v8a/libmoe4all_android.so": native_library,
        "include/moe4all_android.h": (repo / "crates/infr-android/include/moe4all_android.h").read_bytes(),
        "README.md": (repo / "documentation/platforms/android.md").read_bytes(),
        "LICENSE": (repo / "LICENSE").read_bytes(),
        "NOTICE.ndk": (ndk / "NOTICE").read_bytes(),
        "NOTICE.toolchain": (tools.parent / "NOTICE").read_bytes(),
    }
    if "libc++_shared.so" in needed:
        runtime = tools.parent / "sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
        elf_info(runtime)
        files["jniLibs/arm64-v8a/libc++_shared.so"] = runtime.read_bytes()
    # Ask Cargo's manifest only for the version: no build/cache writes or optional tools.
    import tomllib
    version = tomllib.loads((repo / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
    manifest = {"schema_version": 1, "kind": "android-native-foundation", "version": version,
                "commit": commit, "source_sha256": source_identity(repo),
                "abi_version": 1, "target": TARGET, "android_abi": "arm64-v8a",
                "min_api": API, "ndk_revision": NDK_REVISION, "elf": elf, "needed": needed,
                "inference_session_jni": True, "apk": False,
                "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                          for name, data in files.items()}}
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"MoE4All-Android-arm64-v{version}-native-sdk.zip"
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite retained package: {dest}")
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--ndk", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--temp", type=Path, required=True)
    parser.add_argument("--cargo-home", type=Path, required=True)
    parser.add_argument("--rust-sysroot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--package-only", action="store_true")
    parser.add_argument("--lint", action="store_true", help="also cross-check Android code/tests with Clippy")
    args = parser.parse_args()
    for name in ("repo", "ndk", "target_dir", "temp", "cargo_home", "output", "rust_sysroot"):
        value = getattr(args, name)
        if value is not None and (not value.is_absolute() or ".." in value.parts):
            parser.error(f"{name} must be an absolute path without parent traversal")
    if not args.package_only:
        build(args.repo, args.ndk, args.target_dir, args.temp, args.cargo_home, args.rust_sysroot, args.lint)
    print(package(args.repo, args.ndk, args.target_dir, args.output, args.commit, args.temp))


if __name__ == "__main__":
    main()

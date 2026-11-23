"""Build a fixed-placement Vulkan/Hexagon probe using existing caches and NDK.

Run this command under the workspace resource admission wrapper. No SDK, model,
driver, system settings or phone installation is changed by this script.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request
import re

TAG = "b12549"
ARCHIVES = {
    "android": ("android-arm64-snapdragon", "fd848ac5fdb1d43d5268b9bf4624fd7f02808d6ef2fccd9bd098bb0ae574ea2e"),
    "linux": ("linux-arm64-snapdragon", "415e062df6dcb4400cec9fb4bd7c53fec73ab84b65bf048afbe2e4a4b1e5a943"),
}
LIBRARIES = ("libggml-base.so", "libggml-hexagon.so", "libggml-htp-v73.so", "libggml-htp-v75.so")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runtime(cache, platform):
    name, sha = ARCHIVES[platform]
    archive = cache / f"{platform}.tar.gz"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/llama-{TAG}-bin-{name}.tar.gz"
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        urllib.request.urlretrieve(url, partial)
        if digest(partial) != sha:
            raise ValueError("downloaded kernel runtime SHA256 mismatch")
        partial.replace(archive)
    if digest(archive) != sha:
        raise ValueError("cached kernel runtime SHA256 mismatch")
    return archive, url, sha


def package(archive, binary, output, ndk, platform, htp_runtime=None):
    overrides = None
    if htp_runtime is not None:
        overrides = json.loads((htp_runtime / "manifest.json").read_text(encoding="utf-8"))
        if overrides.get("source_commit") != "8af68d486" or overrides.get("patch") != "htp-mmap-mask64-v1":
            raise ValueError("HTP override must be the qualified pinned mapping-mask build")
        arch = overrides.get("arch")
        if arch not in ("v73", "v75") or set(overrides.get("files", {})) != {f"libggml-htp-{arch}.so"}:
            raise ValueError("unexpected HTP override files")
        name = f"libggml-htp-{arch}.so"
        if digest(htp_runtime / name) != overrides["files"][name].get("sha256"):
            raise ValueError("HTP override checksum mismatch")
    (output / "lib").mkdir(parents=True, exist_ok=True)
    old_manifest = output / "manifest.json"
    old = json.loads(old_manifest.read_text(encoding="utf-8")) if old_manifest.exists() else {}
    for name in ("libggml.so", "libc++_shared.so"):
        obsolete = output / "lib" / name
        if obsolete.exists():
            record = old.get("files", {}).get(str(obsolete.relative_to(output)), {})
            if record.get("sha256") != digest(obsolete):
                raise ValueError(f"refusing to remove an unrecognized obsolete probe library: {obsolete}")
            obsolete.unlink()
    shutil.copy2(binary, output / "npu-probe")
    # Extract exact regular files only; never trust archive paths or links.
    with tarfile.open(archive, "r:gz") as tar:
        for name in LIBRARIES:
            member = tar.getmember(f"llama-{TAG}/lib/{name}")
            if not member.isfile():
                raise ValueError(f"unexpected non-file runtime member: {name}")
            with tar.extractfile(member) as source, (output / "lib" / name).open("wb") as dest:
                shutil.copyfileobj(source, dest)
    if overrides is not None:
        name = f"libggml-htp-{overrides['arch']}.so"
        shutil.copy2(htp_runtime / name, output / "lib" / name)
    if platform == "android":
        tools = ndk / "toolchains/llvm/prebuilt/windows-x86_64/bin"
        readelf = tools / "llvm-readelf.exe"
        nm = tools / "llvm-nm.exe"
        # The pinned GGML host libraries are self-contained, but the checked
        # C++ bridge in a newly built Rust probe may require the NDK runtime.
        # Package that exact dependency when needed, rather than relying on a
        # vendor copy already present on the test phone.
        host_elfs = [output / "npu-probe", output / "lib/libggml-base.so", output / "lib/libggml-hexagon.so"]
        if any("[libc++_shared.so]" in subprocess.check_output(
                [str(readelf), "-d", str(elf)], text=True) for elf in host_elfs):
            cxx = tools.parent / "sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
            shutil.copy2(cxx, output / "lib/libc++_shared.so")
            shutil.copy2(tools.parent / "NOTICE", output / "NOTICE.ndk-toolchain.txt")
        exported = set()
        for name in ("libggml-base.so", "libggml-hexagon.so"):
            symbols = subprocess.check_output([str(nm), "-D", "--defined-only", str(output / "lib" / name)], text=True)
            exported.update(line.split()[-1] for line in symbols.splitlines() if line.split())
        ffi = Path(__file__).resolve().parents[1] / "crates/infr-hexagon/src/ffi.rs"
        required = set(re.findall(r"^    (ggml_\w+):", ffi.read_text(encoding="utf-8"), re.MULTILINE))
        required.discard("ggml_backend_init")
        required.add("ggml_backend_hexagon_reg")
        if not required <= exported:
            raise ValueError(f"native runtime lacks required exports: {required - exported}")
        for elf in [output / "npu-probe", *(output / "lib").glob("*.so")]:
            result = subprocess.run([str(readelf), "-d", str(elf)], check=True, capture_output=True, text=True)
            print(f"ELF {elf.name}: " + " ".join(line.strip() for line in result.stdout.splitlines() if "NEEDED" in line))
            if "htp-v" not in elf.name:
                needed = set(re.findall(r"Shared library: \[(.*?)\]", result.stdout))
                available = {p.name for p in (output / "lib").glob("*.so")} | {"libc.so", "libm.so", "libdl.so", "liblog.so"}
                if not needed <= available:
                    raise ValueError(f"unresolved host dependencies in {elf.name}: {needed - available}")
        for elf in (output / "npu-probe", output / "lib/libggml-base.so", output / "lib/libggml-hexagon.so"):
            subprocess.run([str(tools / "llvm-strip.exe"), "--strip-debug", str(elf)], check=True)
    launcher = '''#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$root/lib;/vendor/lib/rfsa/adsp;/vendor/dsp;/usr/lib/rfsa/adsp"
exec "$root/npu-probe" --runtime-dir "$root/lib" "$@"
'''
    (output / "run.sh").write_text(launcher, encoding="utf-8", newline="\n")
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ndk", type=Path, required=True)
    parser.add_argument("--rust-sysroot", type=Path, required=True)
    parser.add_argument("--htp-runtime", type=Path, help="Optional output from build-hexagon-htp.py; other DSP architectures stay pinned")
    args = parser.parse_args()
    root, repo = args.work_root.resolve(), args.repo.resolve()
    for path in (args.output, args.rust_sysroot, args.ndk):
        if not path.is_absolute() or ".." in path.parts:
            parser.error("all paths must be absolute without parent traversal")
    args.output.resolve().relative_to(root / "bin")
    temp = root / "tmp/infr" / args.output.parent.name
    target = root / "build-cache/rust/rust-1.97.1-aarch64-linux-android-ndk30-api28"
    cache = root / f"build-cache/dependencies/hexagon/{TAG}"
    for path in (temp, cache, args.output):
        path.mkdir(parents=True, exist_ok=True)
    tools = args.ndk / "toolchains/llvm/prebuilt/windows-x86_64/bin"
    env = os.environ.copy()
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CC", "CXX", "CFLAGS", "CXXFLAGS"):
        env.pop(key, None)
    env.update({
        "CARGO_TARGET_DIR": str(target), "CARGO_HOME": str(root / "build-cache/dependencies/cargo"),
        "TEMP": str(temp), "TMP": str(temp), "TMPDIR": str(temp),
        "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER": str(tools / "clang.exe"),
        "CARGO_ENCODED_RUSTFLAGS": "\x1f".join([f"--sysroot={args.rust_sysroot}", "-C", "link-arg=--target=aarch64-linux-android28", "-C", "link-arg=-Wl,-z,max-page-size=16384"]),
        "CC_aarch64_linux_android": str(tools / "aarch64-linux-android28-clang.cmd"),
        "CXX_aarch64_linux_android": str(tools / "aarch64-linux-android28-clang++.cmd"),
        "AR_aarch64_linux_android": str(tools / "llvm-ar.exe"),
    })
    subprocess.run(["cargo", "build", "--offline", "--locked", "--release", "--target", "aarch64-linux-android", "-p", "infr-hexagon", "--example", "npu-probe", "--features", "vulkan"], cwd=repo, env=env, check=True)
    archive, url, sha = runtime(cache, "android")
    overrides = package(archive, target / "aarch64-linux-android/release/examples/npu-probe", args.output, args.ndk, "android", args.htp_runtime)
    license_path = cache / "LICENSE-llama.cpp"
    if not license_path.exists():
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{TAG}/LICENSE", license_path)
    shutil.copy2(license_path, args.output / "LICENSE-llama.cpp.txt")
    shutil.copy2(repo / "scripts/test-npu-android.ps1", args.output / "Test-NPU.ps1")
    (args.output / "Test-NPU.cmd").write_text('@echo off\r\npowershell.exe -NoLogo -NoProfile -File "%~dp0Test-NPU.ps1"\r\npause\r\n', encoding="ascii")
    (args.output / "README.txt").write_text("MoE4All fixed multi-backend NPU probe\n\nNot hardware-validated yet. Requires working vendor CDSP firmware/FastRPC.\nPush this directory to /data/local/tmp/moe4all-npu-probe, then:\n  chmod +x /data/local/tmp/moe4all-npu-probe/npu-probe\n  sh /data/local/tmp/moe4all-npu-probe/run.sh --mode hexagon --rows 1 --repeat 10\n  sh /data/local/tmp/moe4all-npu-probe/run.sh --mode mixed --rows 4 --repeat 10\nOptional: --model /sdcard/Qwen3.5-2B-Q4_K_M.gguf --layer 0\nModes: cpu reference; hexagon = CPU outer stages + NPU FFN; mixed = Vulkan outer stages + NPU FFN.\nTests a complete FFN block, not text generation. ADB shell success does not establish normal App permissions.\nLibraries v73/v75 are included; IQ9 Linux needs the Linux build of the host program and libraries.\n", encoding="utf-8")
    files = {str(p.relative_to(args.output)): {"sha256": digest(p), "bytes": p.stat().st_size} for p in args.output.rglob("*") if p.is_file() and p.name != "manifest.json"}
    (args.output / "manifest.json").write_text(json.dumps({"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(), "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()), "kernel_runtime_tag": TAG, "kernel_runtime_source": url, "kernel_archive_sha256": sha, "htp_override": overrides, "npu_hardware_validated": False, "files": files}, indent=2), encoding="utf-8")
    print(f"Prepared Android probe: {args.output}")


if __name__ == "__main__":
    main()

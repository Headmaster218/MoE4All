#!/usr/bin/env python3
"""Build the pinned DSP library with the 64-slot mapping-mask correction.

Requires an existing Linux Hexagon SDK 6.7 / tools 21 installation, CMake and
Ninja. No downloads or host-runtime changes. Call under resource admission;
source must be a disposable snapshot, not a Git checkout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

SOURCE = "8af68d486"
MAIN_SHA = "410cbd3cb86fda18a0523964183966ca71cc1612749483618436c4d9e9a2f813"
CONTEXT_SHA = "fe55745bc7f7c9b5bf0279791c5da4be8659bf6de3adb501bf15b762df2ba2a4"
ARCHIVE_SHA = "6650bfb6e9fb730d7c5baf649de5f1dfd8813632dae13948eb557d84059fc59c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patched_main(original):
    replacements = (
        ("uint32_t *m_reuse", "uint64_t *m_reuse"),
        ("*m_reuse |= (1 << i);", "*m_reuse |= (UINT64_C(1) << i);"),
        ("uint32_t m_reuse = 0;", "uint64_t m_reuse = 0;"),
        ("m_reuse & (1<<i)", "m_reuse & (UINT64_C(1)<<i)"),
        ("#define MAIN_THREAD_STACK_SIZE 32768",
         '#define MAIN_THREAD_STACK_SIZE 32768\n\n_Static_assert(HTP_MAX_MMAPS <= 64, "mapping reuse mask is too small");'),
    )
    result = original
    for before, after in replacements:
        if result.count(before) != 1:
            raise ValueError("unrecognized pinned DSP source; refusing a partial patch")
        result = result.replace(before, after)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "source-archive", "sdk", "work-root", "work", "cache", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arch", required=True, choices=("v73", "v75"))
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    # All producer locations are explicit. The original source is an input
    # snapshot; patch it in place only after checking its complete identity.
    for name, category in (("source", "staging"), ("work", "tmp"),
                           ("cache", "build-cache"), ("output", "bin")):
        getattr(args, name).relative_to(args.work_root / category)
    if args.output.exists():
        raise ValueError("refusing to overwrite a frozen runtime")
    if shutil.disk_usage(args.work_root).free < 1024 ** 3:
        raise ValueError("need 1 GiB free build headroom")
    htp = args.source / "ggml/src/ggml-hexagon/htp"
    target = htp / "main.c"
    raw = target.read_bytes()
    # normalize only the archive's newline convention when checking identity
    normalized = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != MAIN_SHA or sha(htp / "htp-ctx.h") != CONTEXT_SHA:
        raise ValueError("requires pristine b12549 DSP source and 64-slot context")
    if sha(args.source_archive) != ARCHIVE_SHA:
        raise ValueError("source archive does not match pinned b12549")
    checked = 0
    with tarfile.open(args.source_archive, "r:gz") as archive:
        for member in archive:
            relative = Path(*Path(member.name).parts[1:])
            name = relative.as_posix()
            required = (name.startswith("ggml/src/ggml-hexagon/htp/")
                        or name.startswith("ggml/include/")
                        or name.startswith("ggml/src/") and len(relative.parts) == 3 and name.endswith(".h"))
            if not member.isfile() or not required:
                continue
            local = (args.source / relative).resolve()
            local.relative_to(args.source)
            if local.read_bytes().replace(b"\r\n", b"\n") != archive.extractfile(member).read():
                raise ValueError("changed source snapshot: " + name)
            checked += 1
    if checked < 100:
        raise ValueError("incomplete pinned source snapshot")
    patched = patched_main(normalized.decode("utf-8")).encode("utf-8")
    args.work.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    tools = args.sdk / "tools/HEXAGON_Tools/21.0.04"
    env = os.environ.copy()
    env.update(TMPDIR=str(args.work), TEMP=str(args.work), TMP=str(args.work),
               HEXAGON_SDK_ROOT=str(args.sdk), HEXAGON_TOOLS_ROOT=str(tools))
    # Restore the snapshot even after failed compilation. The manifest identifies
    # the exact compiled source and patch, not the restored input file.
    try:
        target.write_bytes(patched)
        subprocess.run([
            "cmake", "-S", str(htp), "-B", str(args.cache), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY",
            "-DCMAKE_TOOLCHAIN_FILE=" + str(htp / "cmake-toolchain.cmake"),
            "-DHEXAGON_SDK_ROOT=" + str(args.sdk), "-DHEXAGON_TOOLS_ROOT=" + str(tools),
            "-DHEXAGON_HTP_DEBUG=OFF", "-DDSP_VERSION=" + args.arch,
            "-DPREBUILT_LIB_DIR=toolv21_" + args.arch,
        ], env=env, check=True)
        subprocess.run(["cmake", "--build", str(args.cache), "--parallel", "2"], env=env, check=True)
        library = args.cache / ("libggml-htp-" + args.arch + ".so")
        args.output.mkdir(parents=True)
        shutil.copy2(library, args.output / library.name)
        manifest = {
            "source_commit": SOURCE, "sdk": "6.7.0.0", "tools": "21.0.04",
            "patch": "htp-mmap-mask64-v1", "arch": args.arch,
            "pristine_main_sha256": MAIN_SHA,
            "source_archive_sha256": ARCHIVE_SHA, "verified_source_files": checked,
            "compiled_main_sha256": hashlib.sha256(patched).hexdigest(),
            "files": {library.name: {"sha256": sha(library), "bytes": library.stat().st_size}},
            "hardware_acceptance": "required separately; compilation is not device acceptance",
        }
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    finally:
        target.write_bytes(raw)


if __name__ == "__main__":
    main()

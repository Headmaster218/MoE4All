"""Build the complete Android host with the pinned optional Hexagon kernels.

Run under the workspace resource lease. Reuses the existing NDK/Rust/SDK caches;
does not install anything, download a model or change a connected device.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode=True
import android_release


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ("sdk","jdk","ndk","target-dir","cargo-home","rust-sysroot","work","runtime","keystore","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--skip-native-build",action="store_true")
    parser.add_argument("--debug",action="store_true",help="Enable WebView diagnostics for a local test APK")
    args=parser.parse_args()
    for name,value in vars(args).items():
        if isinstance(value,Path):setattr(args,name,value.resolve())
    root=Path(__file__).resolve().parents[1]
    source_before=android_release.source_identity(root)
    args.work.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.runtime/"manifest.json").read_text(encoding="utf-8"))
    # Runtime input is the builder's checksum-qualified, minimal library bundle.
    files={key.replace("\\","/"):value for key,value in manifest.get("files",{}).items()}
    for name in ("libggml-base.so","libggml-hexagon.so","libggml-htp-v73.so","libggml-htp-v75.so"):
        file=args.runtime/"lib"/name
        record=files.get("lib/"+name,{})
        if hashlib.sha256(file.read_bytes()).hexdigest()!=record.get("sha256"):
            raise ValueError("unqualified native runtime: "+name)
    tools=android_release.ndk_tools(args.ndk)
    suffix=".exe" if os.name=="nt" else ""
    exports=set()
    for name in ("libggml-base.so","libggml-hexagon.so"):
        data=subprocess.check_output([str(tools/("llvm-nm"+suffix)),"-D","--defined-only",str(args.runtime/"lib"/name)],text=True)
        exports.update(line.split()[-1] for line in data.splitlines() if line.split())
        android_release.elf_info(args.runtime/"lib"/name)
    required=set(re.findall(r"^    (ggml_\w+):",(root/"crates/infr-hexagon/src/ffi.rs").read_text(encoding="utf-8"),re.MULTILINE));required.discard("ggml_backend_init");required.add("ggml_backend_hexagon_reg")
    if not required<=exports:raise ValueError("runtime lacks native exports: "+str(required-exports))
    if not args.skip_native_build:
        android_release.build(root,args.ndk,args.target_dir,args.work/"tmp",args.cargo_home,args.rust_sysroot,packages=("infr-android",))
        if android_release.source_identity(root)!=source_before:
            raise RuntimeError("Source changed during compilation; rebuild using the same cache before packaging")
    binary=args.target_dir/android_release.TARGET/"release/libmoe4all_android.so"
    android_release.elf_info(binary)
    env=os.environ.copy();env.update(TEMP=str(args.work),TMP=str(args.work),TMPDIR=str(args.work))
    subprocess.run([sys.executable,str(root/"scripts/android_app.py"),"--sdk",str(args.sdk),"--jdk",str(args.jdk),"--ndk",str(args.ndk),
        "--native-lib",str(binary),"--work",str(args.work/"apk"),"--output",str(args.output),"--keystore",str(args.keystore),"--npu-runtime",str(args.runtime)]+(["--debug"] if args.debug else []),check=True,env=env)
    provenance={"commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
        "source_sha256":source_before,"runtime_manifest":manifest,"debug":args.debug,"hardware_acceptance":"pending actual normal-App FastRPC and full-model test"}
    args.output.with_suffix(".provenance.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":main()
